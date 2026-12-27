# SPDX-License-Identifier: Apache-2.0
"""Process-local packed classifiers, training and restart boundaries."""
import pytest
import torch
from torch import nn

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedGlobalAvgPool2d, PackedIFCell, PackedSpikes,
)
from snngrow.training import CIFARData, Trainer, create_model, list_models, register_model
from snngrow.training import registry


class TinyNet(nn.Module):
    def __init__(self, *, num_classes, backend):
        super().__init__()
        self.block = PackedConvBNNeuron(
            PackedConv2d(3, 8, 3, stride=2, padding=1, bias=False, backend=backend),
            nn.BatchNorm2d(8), PackedIFCell(backend=backend))
        self.pool = PackedGlobalAvgPool2d(keepdim=False, backend=backend)
        self.head = nn.Linear(8, num_classes)
        self.calls = 0
        self.ready = False

    def reset_sequence(self):
        self.ready = True

    def forward(self, spikes):
        assert self.ready and isinstance(spikes, PackedSpikes)
        self.calls += 1
        self.ready = False
        hidden, _ = self.block(spikes)
        assert isinstance(hidden, PackedSpikes)
        return self.head(self.pool(hidden).mean(0))


@pytest.fixture(autouse=True)
def local_registry(monkeypatch):
    monkeypatch.setattr(registry, "_FACTORIES", {})
    register_model("tiny_v1", TinyNet)


def test_names_and_factories():
    assert "tiny_v1" in list_models() and "sew_resnet18" in list_models()
    assert create_model("tiny_v1", dataset="cifar100").head.out_features == 100
    for name in ("tiny_v1", "spiking_resnet18", "../model", "module:factory", "", None):
        with pytest.raises(ValueError):
            register_model(name, TinyNet)
    with pytest.raises(TypeError, match="callable"):
        register_model("test", 5)

    @register_model("wrong")
    def wrong(**kw):
        return []

    assert callable(wrong)
    with pytest.raises(TypeError, match="nn.Module"):
        create_model("wrong")
    with pytest.raises(ValueError, match="ResNet"):
        create_model("tiny_v1", profile="tiny")
    with pytest.raises(ValueError, match="eager"):
        Trainer(model="tiny_v1", device="cpu", graph_policy="graph").fit()


@pytest.mark.parametrize("device,amp", [
    ("cpu", "off"), ("cuda", "off"), ("cuda", "bf16"), ("cuda", "fp16"),
])
def test_train_bound_resume_by_name_and_predict(device, amp, tmp_path):
    pytest.importorskip("torchvision")
    if device == "cuda":
        from snngrow.experimental._backend import cuda_extension
        if not torch.cuda.is_available() or cuda_extension() is None:
            pytest.skip("requires packed CUDA extension")
        if amp == "bf16" and not torch.cuda.is_bf16_supported():
            pytest.skip("requires BF16")
    model = create_model("tiny_v1", device=device)
    ref = create_model("tiny_v1", device=device)
    ref.load_state_dict(model.state_dict())
    data = CIFARData(fake=True, steps=2, val_size=5, batch_size=2, device=device)
    kw = dict(data=data, epochs=2, max_train_batches=2, amp=amp, deterministic_cudnn=True)
    run = Trainer(model=model, **kw)
    assert run.model is model
    model.block.eval()
    rng = torch.get_rng_state()
    history = []
    run.fit(output=tmp_path / "split", stop_after=1, on_epoch_end=history.append)
    assert not model.block.training and model.training
    assert model.calls == 5 and history[0]["train"]["optimizer_steps"] == 2
    assert torch.equal(torch.get_rng_state(), rng)
    assert not torch.equal(model.block.conv.weight, ref.block.conv.weight)
    assert all(p.grad is None for p in model.parameters())
    path = run.output / "last.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["config"]["model"] == "tiny_v1"
    assert all(isinstance(t, torch.Tensor) for t in saved["model"].values())
    assert not saved["calibration"]
    # Reconstruct by name only. Both recoveries must match an uninterrupted run.
    other = Trainer()
    other.fit(output=tmp_path / "reloaded", resume=path)
    run.fit(resume=path, on_epoch_end=history.append)
    assert [h["epoch"] for h in history] == [1, 2]
    Trainer(model=ref, **kw).fit(output=tmp_path / "full")
    rebuilt = other.load_model(other.output / "last.pt")
    for trained in (model, rebuilt):
        torch.testing.assert_close(trained.state_dict(), ref.state_dict(), atol=0, rtol=0)
    assert run.evaluate()["eval"]["loss"] == other.evaluate()["eval"]["loss"]
    images = next(iter(data.loader("validation")))[0]
    packed = data.encode(images, data.generator())
    torch.testing.assert_close(run.predict(packed), other.predict(images), atol=0, rtol=0)
    stream = run.predict_batches(data.loader("validation"), checkpoint=path)
    assert [tuple(y.shape) for y in stream] == [(2, 10), (2, 10), (1, 10)]


def test_state_validation_and_frozen_layer(tmp_path):
    @register_model("extra_state")
    class Unsupported(TinyNet):
        def get_extra_state(self):
            return {"arbitrary": object()}

    with pytest.raises(TypeError, match="tensor-only"):
        create_model("extra_state")

    @register_model("frozen")
    def frozen(**options):
        net = TinyNet(**options)
        net.block.conv.requires_grad_(False)
        return net

    pytest.importorskip("torchvision")
    data = CIFARData(fake=True, steps=2, batch_size=2, val_size=3)
    model = create_model("frozen")
    weight = model.block.conv.weight.detach().clone()
    run = Trainer(data=data, model=model, epochs=1, max_train_batches=1)
    run.fit(output=tmp_path / "frozen")
    restored = run.load_model(run.output / "last.pt")
    assert not restored.block.conv.weight.requires_grad
    assert torch.equal(restored.block.conv.weight, weight)
    model.block.conv.requires_grad_(True)
    with pytest.raises(ValueError, match="architecture"):
        run.fit(output=tmp_path / "changed")


def test_registration_required_for_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    data = CIFARData("cifar100", fake=True, steps=2, val_size=4, batch_size=2)
    run = Trainer(model="tiny_v1", data=data, epochs=2, max_train_batches=1)
    run.fit(output=tmp_path / "by_name", stop_after=1)
    path = run.output / "last.pt"
    model = run.load_model(path)
    assert model.head.out_features == 100
    assert run.predict(torch.zeros(1, 3, 32, 32)).shape == (1, 100)
    with monkeypatch.context() as clean:
        clean.setattr(registry, "_FACTORIES", {})
        with pytest.raises(ValueError, match="register_model"):
            Trainer().load_model(path)
    saved = torch.load(path, weights_only=True)
    saved["model_config"]["parameters"].reverse()
    torch.save(saved, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="parameter order"):
        Trainer().load_model(tmp_path / "bad.pt")
    saved["format"] = "snngrow-cifar-v1"
    torch.save(saved, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="format"):
        Trainer().load_model(tmp_path / "bad.pt")


def test_invalid_inputs_and_outputs():
    model = create_model("tiny_v1")
    with pytest.raises(ValueError, match="PackedSpikes"):
        Trainer(model=model).predict(PackedSpikes.from_bool(torch.ones(3, 2, dtype=torch.bool)))

    @register_model("bad_shape")
    class BadShape(TinyNet):
        def forward(self, spikes):
            return super().forward(spikes)[:, 0]

    with pytest.raises(ValueError, match="logits"):
        Trainer(model=create_model("bad_shape")).predict(torch.zeros(1, 3, 32, 32))
