# SPDX-License-Identifier: Apache-2.0
"""No network or CIFAR files needed. The integration check uses only FakeData."""
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from snngrow.experimental import PackedSpikes
from tools import train_cifar as cli


@pytest.mark.parametrize("shape", [(1, 3, 32, 32), (1, 1, 3, 5), (1, 1, 1, 1)])
def test_rate_stream(shape):
    x = torch.linspace(0, 1, int(np.prod(shape))).view(shape)
    g1 = torch.Generator().manual_seed(37)
    g2 = torch.Generator().manual_seed(37)
    expected = torch.stack([torch.rand(shape, generator=g1) < x for _ in range(5)])
    with patch.object(torch, "rand", wraps=torch.rand) as rand:
        spikes = cli.encode_rate(x, 5, g2)
    assert all(call.args[0] == shape for call in rand.call_args_list)
    assert isinstance(spikes, PackedSpikes) and spikes.shape == (5, *shape)
    assert spikes.storage_nbytes == (expected.numel() + 7) // 8
    torch.testing.assert_close(spikes.payload, PackedSpikes.from_bool(expected).payload)
    torch.testing.assert_close(g1.get_state(), g2.get_state())


@pytest.mark.parametrize("dataset,classes", [("cifar10", 10), ("cifar100", 100)])
def test_local_cifar_transforms_and_download_opt_in(dataset, classes):
    tv = pytest.importorskip("torchvision")
    argv = ["--device", "cpu", "--dataset", dataset, "--model", "sew_resnet34", "--cnf", "IAND"]
    args, _ = cli._arguments(argv)
    cfg = cli._model_config(args)
    assert cfg["layers"] == (3, 4, 6, 3) and cfg["widths"] == (64, 128, 256, 512)
    assert cfg["num_classes"] == classes and cfg["small_stem"] and cfg["sew"] == "IAND"
    with patch.object(tv.datasets, dataset.upper(), return_value=[0]) as dataset_class:
        cli._loader(args, True, torch.Generator())
        kwargs = dataset_class.call_args.kwargs
        assert kwargs["train"] and not kwargs["download"]
        assert [type(t) for t in kwargs["transform"].transforms] == [
            tv.transforms.RandomCrop, tv.transforms.RandomHorizontalFlip, tv.transforms.ToTensor]
        cli._loader(args, False, torch.Generator())
        kwargs = dataset_class.call_args.kwargs
        assert not kwargs["train"] and not kwargs["download"]
        assert [type(t) for t in kwargs["transform"].transforms] == [tv.transforms.ToTensor]
        download, _ = cli._arguments([*argv, "--download"])
        cli._loader(download, False, torch.Generator())
        assert dataset_class.call_args.kwargs["download"]


def test_latency_cli_and_rng():
    args, _ = cli._arguments(["--device", "cpu", "--encoding", "latency", "--steps", "4"])
    rng = torch.Generator().manual_seed(405)
    initial = rng.get_state()
    x = torch.tensor([0., .25, .5, .75, 1.]).reshape(1, 1, 1, 5)
    z = cli._encode(args, x, rng)
    torch.testing.assert_close(z.unpack().reshape(4, 5).sum(0), torch.tensor([0, 1, 1, 1, 1]))
    assert torch.equal(initial, rng.get_state())


def test_validation_is_disjoint_and_reproducible():
    pytest.importorskip("torchvision")
    args, _ = cli._arguments(["--device", "cpu", "--fake", "--val-size", "12"])
    train, val, same = (cli._loader(args, split, torch.Generator()).dataset
                        for split in (True, False, False))
    assert len(train) == 52 and len(val) == 12 and same.indices == val.indices
    assert set(train.indices).isdisjoint(val.indices)
    args.test = True
    assert len(cli._loader(args, False, torch.Generator()).dataset) == 32


def test_budget_and_restored_plan():
    args, _ = cli._arguments(["--device", "cpu"])
    args.memory_budget_mib = 128
    sample = PackedSpikes.from_bool(torch.ones(1, 2, 3, 32, 32, dtype=torch.bool))
    model = Mock()
    report = dict(fits_budget=False, shape=list(sample.shape), budget_bytes=128 << 20,
                  numeric_policy="exact", version=2)
    model.calibrate_.return_value = report
    with pytest.warns(RuntimeWarning, match="lowest measured peak"):
        assert cli._schedule(args, model, sample, None) is report
    model.calibrate_.assert_called_once_with(sample, memory_budget_bytes=128 << 20, repeats=3,
                                            numeric_policy="exact")
    assert cli._schedule(args, model, sample, report) is report
    model.restore_schedule_.assert_called_once_with(report)
    assert model.calibrate_.call_count == 1
    model.restore_schedule_.side_effect = ValueError("different GPU")
    model.calibrate_.return_value = dict(report, fits_budget=True)
    assert cli._schedule(args, model, sample, report)["fits_budget"]
    assert model.calibrate_.call_count == 2

    # A matching budget and shape cannot authorize a change of arithmetic.
    model.reset_mock()
    model.restore_schedule_.side_effect = None
    legacy = dict(report, version=1)
    legacy.pop("numeric_policy")
    cli._schedule(args, model, sample, legacy)
    model.restore_schedule_.assert_not_called()
    args.numeric_policy = "guarded"
    assert cli._schedule(args, model, sample, legacy) is legacy
    model.restore_schedule_.assert_called_once_with(legacy)
    assert model.calibrate_.call_count == 1


def test_input_validation_and_non_destructive_output(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    marker = out / "last.pt"
    marker.write_bytes(b"unrelated file")
    a, _ = cli._arguments(["--device", "cpu", "--output", str(out)])
    with pytest.raises(FileExistsError, match="empty"):
        cli._output(a)
    assert marker.read_bytes() == b"unrelated file"
    for flags in (["--eval-only"], ["--fake", "--download"], ["--amp", "bf16"],
                  ["--max-train-batches", "0"], ["--steps", "0"], ["--memory-budget-mib", "4"]):
        with pytest.raises(SystemExit):
            cli._arguments(["--device", "cpu", *flags])


def test_fake_epoch_checkpoint_continuation_and_read_only_eval(tmp_path):
    pytest.importorskip("torchvision")
    args = ["--fake", "--dataset", "cifar100", "--device", "cpu", "--seed", "41",
            "--model", "sew_resnet18", "--neuron", "plif", "--profile", "tiny",
            "--steps", "2", "--batch-size", "2", "--epochs", "2",
            "--max-train-batches", "1", "--max-eval-batches", "1"]
    full, split = tmp_path / "full", tmp_path / "split"
    resume = ["--resume", str(split / "last.pt")]
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        cli.main([*args, "--output", str(full)])
        first = cli.main([*args, "--stop-after", "1", "--output", str(split)])
        assert first["epoch"] == 1 and first["fake"] and first["limited"]
        assert first["train"]["samples"] == 2 and first["eval"]["batches"] == 1
        assert first["train"]["optimizer_steps"] == 1 and first["train"]["skipped_steps"] == 0
        with pytest.raises(SystemExit):
            cli._arguments([*resume, "--dataset", "cifar10"])
        resumed = cli.main(resume)
        assert resumed["epoch"] == 2 and resumed["lr"] == pytest.approx(.05)
        before = {f.name: f.stat().st_mtime_ns for f in split.iterdir()}
        result = cli.main([*resume, "--eval-only"])
        assert before == {f.name: f.stat().st_mtime_ns for f in split.iterdir()}
        for key in ("samples", "loss", "top1", "top5"):
            assert result["eval"][key] == resumed["eval"][key]
    finally:
        torch.set_num_threads(previous)
    assert (split / "best.pt").is_file()
    rows = [json.loads(row) for row in (split / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2]
    expected = torch.load(full / "last.pt", map_location="cpu", weights_only=True)
    actual = torch.load(split / "last.pt", map_location="cpu", weights_only=True)
    assert actual["config"]["fake"] and actual["model_config"]["num_classes"] == 100
    assert actual["optimizer"]["state"] and actual["scheduler"]["last_epoch"] == 2
    assert actual["rng"].pop("numpy") == expected["rng"].pop("numpy")
    for key in ("model", "optimizer", "scheduler", "scaler", "rng"):
        torch.testing.assert_close(actual[key], expected[key], atol=0., rtol=0.)


def test_validation_indices_independent_of_model_seed():
    pytest.importorskip("torchvision")

    def indices(seed, *extra):
        a, _ = cli._arguments(["--device", "cpu", "--fake", "--val-size", "16",
                               "--seed", str(seed), *extra])
        return [cli._loader(a, train, torch.Generator()).dataset.indices for train in (True, False)]

    first = indices(27)
    assert indices(29) != first
    assert indices(29, "--validation-seed", "27") == first
    assert set(first[0]).isdisjoint(first[1])
    with pytest.raises(SystemExit):
        indices(27, "--validation-seed", "-1")

    args, _ = cli._arguments(["--device", "cpu", "--seed", "29", "--validation-seed", "27"])
    assert cli._eval_rng(args, loader=True).initial_seed() == 30
    assert cli._eval_rng(args).initial_seed() == 31


def test_legacy_seed_and_resume_protection(tmp_path):
    a, _ = cli._arguments(["--device", "cpu", "--seed", "119"])
    config = {key: getattr(a, key) for key in cli._CONFIG if key != "validation_seed"}
    config["data"] = str(tmp_path)
    path = tmp_path / "old.pt"
    torch.save(dict(format="snngrow-cifar-v1", config=config, epoch=2), path)
    flags = ["--resume", str(path)]
    legacy, _ = cli._arguments(flags)
    assert legacy.seed == legacy.validation_seed == 119
    with pytest.raises(SystemExit):
        cli._arguments([*flags, "--validation-seed", "120"])
