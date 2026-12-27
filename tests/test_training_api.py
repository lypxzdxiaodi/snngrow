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


def test_bound_model_rejects_misleading_checkpoints(tmp_path):
    from torch import nn
    with pytest.raises(TypeError, match="create_model"):
        Trainer(model=nn.Linear(3, 10))
    model = create_model("sew_resnet18", profile="tiny")
    with pytest.raises(ValueError, match="dataset"):
        Trainer(model=model, data=CIFARData("cifar100", fake=True, val_size=8))
    with pytest.raises(ValueError, match="profile"):
        Trainer(model=model, profile="small")
    trainer = Trainer(model=model, fake=True)
    model.fc.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="trainable"):
        trainer.fit(output=tmp_path / "bad")
    model.fc.weight.requires_grad_(True)
    model.fc = nn.Linear(8, 17)
    with pytest.raises(ValueError, match="architecture"):
        trainer.fit(output=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bound_model_train_resume_predict_and_callback(device, tmp_path):
    pytest.importorskip("torchvision")
    if device == "cuda":
        from snngrow.experimental._backend import cuda_extension
        if not torch.cuda.is_available() or cuda_extension() is None:
            pytest.skip("requires packed CUDA extension")
    data = CIFARData(fake=True, val_size=8, steps=2, batch_size=2, device=device)
    model = create_model("sew_resnet18", profile="tiny", bn_mode="torch", device=device)
    with torch.no_grad():
        model.fc.bias.fill_(.25)
    initial = {k: t.clone() for k, t in model.state_dict().items()}
    model.train()
    model.stem.eval()
    modes = [unit.training for unit in model.modules()]
    options = dict(data=data, max_train_batches=2, max_eval_batches=1, epochs=2,
                   deterministic_cudnn=True, graph_policy="graph" if device == "cuda" else "eager")
    trainer = Trainer(model=model, **options)
    events = []

    def end(metrics):
        assert (trainer.output / "last.pt").exists()
        events.append(metrics["epoch"])
        metrics["train"].clear()
        torch.rand(10)
        if device == "cuda":
            torch.rand(10, device=device)

    run = tmp_path / "split"
    result = trainer.fit(output=run, stop_after=1, on_epoch_end=end)
    assert result["train"]["optimizer_steps"] == 2 and events == [1]
    assert [unit.training for unit in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    assert not torch.equal(model.fc.bias, initial["fc.bias"])
    checkpoint = run / "last.pt"
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    assert saved["config"]["model"] == "sew_resnet18"
    torch.testing.assert_close(model.state_dict(), saved["model"], rtol=0, atol=0)
    # A resumed run restores checkpoint weights into the same parameter objects.
    bias = model.fc.bias
    with torch.no_grad():
        bias.zero_()
    trainer.fit(resume=checkpoint, on_epoch_end=end)
    assert bias is model.fc.bias and events == [1, 2]

    ref = create_model("sew_resnet18", profile="tiny", bn_mode="torch", device=device)
    ref.load_state_dict(initial)
    Trainer(model=ref, **options).fit(output=tmp_path / "full")
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)

    before = {p.name: p.stat().st_mtime_ns for p in run.iterdir()}
    images, _ = next(iter(data.loader("validation")))
    spikes = data.encode(images, data.generator())
    bias.grad = torch.ones_like(bias)
    active = model._active_schedule
    rng = torch.get_rng_state()
    score = trainer.evaluate()
    assert score["epoch"] == 2
    assert score["eval"]["loss"] == trainer.evaluate(checkpoint)["eval"]["loss"]
    assert trainer.evaluate(test=True)["eval_split"] == "test"
    logits = trainer.predict(images)
    assert logits.shape == (2, 10) and not logits.requires_grad
    torch.testing.assert_close(logits, trainer.predict(spikes), atol=0, rtol=0)
    torch.testing.assert_close(logits, trainer.predict(images, checkpoint=checkpoint), atol=0, rtol=0)
    assert before == {p.name: p.stat().st_mtime_ns for p in run.iterdir()}
    assert torch.equal(torch.get_rng_state(), rng)
    assert model._active_schedule == active
    assert [unit.training for unit in model.modules()] == modes
    assert torch.all(bias.grad == 1)
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)


def test_callback_failure_resume_and_streaming_predictions(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    from snngrow.training import cifar
    data = CIFARData(fake=True, val_size=5, batch_size=2, steps=2)
    trainer = Trainer(data=data, model="sew_resnet18", profile="tiny", epochs=2,
                      max_train_batches=1)

    def fail(metrics):
        assert metrics["epoch"] == 1
        raise RuntimeError("callback failed")

    run = tmp_path / "callback"
    with pytest.raises(RuntimeError, match="callback failed"):
        trainer.fit(output=run, on_epoch_end=fail)
    assert (run / "last.pt").exists()
    summary = Trainer(reprofile_execution=True).fit(resume=run / "last.pt")
    assert summary["epoch"] == 2
    assert trainer.evaluate()["eval"]["loss"] == summary["eval"]["loss"]
    model = trainer.load_model(run / "last.pt").train()
    stream = Trainer(model=model)
    assert stream.evaluate()["eval"]["loss"] == summary["eval"]["loss"]
    batches = list(data.loader("validation"))
    before = torch.get_rng_state()
    outputs = stream.predict_batches(batches)
    first = next(outputs)
    assert model.training and torch.is_grad_enabled()
    assert torch.equal(torch.get_rng_state(), before)
    expected = [first, *outputs]
    assert [x.shape for x in expected] == [(2, 10), (2, 10), (1, 10)]
    correct = sum(int(logits.topk(5, dim=1).indices[:, 0].eq(labels).sum())
                  for logits, (_, labels) in zip(expected, batches))
    assert summary["eval"]["top1"] == 100 * correct / 5
    gen = data.generator()
    packed = [data.encode(images, gen) for images, _ in batches]
    actual = list(stream.predict_batches(packed))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    calls = []
    build = cifar._build_model

    def tracked(*args):
        calls.append(1)
        return build(*args)

    monkeypatch.setattr(cifar, "_build_model", tracked)
    assert len(list(trainer.predict_batches(batches))) == 3 and len(calls) == 1
    with pytest.raises(TypeError, match="images"):
        stream.predict(torch.zeros(3, 32, 32))
    assert model.training
    with pytest.raises(TypeError, match="callable"):
        trainer.fit(on_epoch_end=False)
    with pytest.raises(ValueError, match="checkpoint"):
        Trainer().evaluate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA training graph required")
def test_final_validation_releases_graph_storage(tmp_path, monkeypatch):
    import weakref
    from snngrow.experimental._backend import cuda_extension
    from snngrow.training import cifar
    if cuda_extension() is None:
        pytest.skip("requires packed CUDA extension")
    data = CIFARData(fake=True, val_size=5, batch_size=2, steps=2, device="cuda")
    model = create_model(profile="tiny", device="cuda")
    trainer = Trainer(model=model, data=data, max_train_batches=1, max_eval_batches=1,
                      epochs=2, graph_policy="sgd", compact_pool=True)
    captured, validations = [], []
    build, epoch = cifar.PackedTrainingGraph, cifar._epoch

    def observe_graph(*args, **kwargs):
        graph = build(*args, **kwargs)
        captured.append(weakref.ref(graph))
        return graph

    def observe_epoch(*args, **kwargs):
        if kwargs.get("optimizer") is None:
            validations.append(captured[-1]() is not None)
            assert all(p.grad is None for p in model.parameters())
        return epoch(*args, **kwargs)

    monkeypatch.setattr(cifar, "PackedTrainingGraph", observe_graph)
    monkeypatch.setattr(cifar, "_epoch", observe_epoch)
    trainer.fit(output=tmp_path / "run")
    assert len(captured) == 1 and validations == [True, False]
