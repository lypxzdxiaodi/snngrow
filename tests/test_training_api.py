# SPDX-License-Identifier: Apache-2.0
"""Python, CLI, and installed-package parity for packed training."""
import pytest
import torch

from snngrow.experimental import PackedSpikes
from snngrow.training import CIFARData, Trainer, create_model
from tools import train_cifar


@pytest.mark.parametrize("family", ["spiking", "sew"])
@pytest.mark.parametrize("depth", [18, 34])
def test_factory(family, depth):
    model = create_model(f"{family}_resnet{depth}", dataset="cifar100", profile="small",
                         neuron="plif", memory_efficient=True, cnf="OR")
    assert model.fc.out_features == 100
    assert len(model.layer3) == (2 if depth == 18 else 6)


@pytest.mark.parametrize("encoding", ["rate", "latency"])
def test_data(encoding):
    pytest.importorskip("torchvision")
    ds = CIFARData("cifar100", fake=True, val_size=8, batch_size=3, steps=2,
                   validation_seed=27, encoding=encoding)
    assert ds.num_classes == 100
    train, val, test = (ds.loader(k) for k in ("train", "validation", "test"))
    assert set(train.dataset.indices).isdisjoint(val.dataset.indices)
    assert [len(loader.dataset) for loader in (train, val, test)] == [56, 8, 32]
    images, _ = next(iter(val))
    args, _ = train_cifar._arguments(["--device", "cpu", "--validation-seed", "27",
                                      "--steps", "2", "--encoding", encoding])
    actual = ds.encode(images, ds.generator())
    expected = train_cifar._encode(args, images, train_cifar._eval_rng(args))
    assert isinstance(actual, PackedSpikes) and actual.shape == (2, 3, 3, 32, 32)
    assert actual.storage_nbytes == 2 * 3 * 3 * 32 * 32 // 8
    assert torch.equal(actual.payload, expected.payload)


def test_python_errors_are_catchable():
    with pytest.raises(ValueError):
        create_model("unknown")
    with pytest.raises(TypeError):
        Trainer(hepl=True)
    with pytest.raises(ValueError):
        Trainer(device="cpu", graph_policy="dynamic").fit()
    with pytest.raises(ValueError):
        CIFARData(val_size=0).loader("validation")
    with pytest.raises(TypeError):
        Trainer(data=CIFARData(), steps=1)
    with pytest.raises(ValueError):
        Trainer(device="cpu", epochs=0).fit()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_train_resume_cli_parity(device, tmp_path):
    pytest.importorskip("torchvision")
    if device == "cuda":
        from snngrow.experimental._backend import cuda_extension
        if not torch.cuda.is_available() or cuda_extension() is None:
            pytest.skip("requires packed CUDA extension")
    data = CIFARData(fake=True, val_size=8, steps=2, batch_size=2, device=device)
    trainer = Trainer(data=data, model="sew_resnet18", profile="tiny",
                      max_train_batches=2, max_eval_batches=1, epochs=2,
                      deterministic_cudnn=True)
    ref, run = tmp_path / "cli", tmp_path / "api"
    flags = ["--fake", "--val-size", "8", "--steps", "2", "--batch-size", "2",
             "--model", "sew_resnet18", "--profile", "tiny", "--device", device,
             "--max-train-batches", "2", "--max-eval-batches", "1", "--epochs", "2",
             "--deterministic-cudnn", "--output", str(ref)]
    train_cifar.main(flags)
    cpu_state = torch.get_rng_state()
    gpu_state = torch.cuda.get_rng_state() if device == "cuda" else None
    first = trainer.fit(output=run, stop_after=1)
    assert torch.equal(cpu_state, torch.get_rng_state())
    if gpu_state is not None:
        assert torch.equal(gpu_state, torch.cuda.get_rng_state())
    assert first["epoch"] == 1 and trainer.output == run
    checkpoint = run / "last.pt"
    with pytest.raises(ValueError, match="mismatch for --fake"):
        Trainer(fake=False).fit(resume=checkpoint)
    result = Trainer().fit(resume=checkpoint)
    assert result["epoch"] == 2
    actual, expected = [torch.load(p / "last.pt", map_location="cpu", weights_only=True)
                        for p in (run, ref)]
    assert actual["config"] == expected["config"]
    for key in ("optimizer", "model", "scheduler", "scaler"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    before = {p.name: p.stat().st_mtime_ns for p in run.iterdir()}
    score = trainer.evaluate(checkpoint)
    assert score["eval"]["loss"] == result["eval"]["loss"]
    assert trainer.evaluate(checkpoint, test=True)["eval_split"] == "test"
    model = trainer.load_model(checkpoint)
    assert not model.training
    with torch.no_grad():
        images, _ = next(iter(data.loader("validation")))
        assert model(data.encode(images, data.generator())).shape == (2, 10)
    assert before == {p.name: p.stat().st_mtime_ns for p in run.iterdir()}
