# SPDX-License-Identifier: Apache-2.0
"""CIFAR graph lifetime, eager tails and epoch-boundary resume."""
import json
from unittest.mock import patch

import pytest
import torch
from torch import nn

from snngrow.experimental import PackedTrainingGraph
from snngrow.experimental._backend import cuda_extension
from snngrow.training import cifar as cli


def test_training_graph_options_and_legacy_resume():
    old, _ = cli._arguments(["--device", "cpu", "--fake", "--epochs", "2"])
    assert not old.training_graph
    for flags in (["--device", "cpu"], ["--device", "cuda", "--amp", "fp16"]):
        with pytest.raises(SystemExit):
            cli._arguments([*flags, "--training-graph"])
    config = {k: getattr(old, k) for k in cli._CONFIG
              if k not in ("training_graph", "deterministic_cudnn", "graph_policy")}
    config.update(data="data", device="cuda")
    checkpoint = dict(format="snngrow-cifar-v1", config=config, epoch=1)
    resume = ["--resume", "example.pt"]
    with patch.object(torch, "load", return_value=checkpoint), \
            patch.object(torch.cuda, "is_available", return_value=True):
        assert not cli._arguments(resume)[0].training_graph
        assert cli._arguments([*resume, "--training-graph"])[0].training_graph
        config["training_graph"] = True
        assert cli._arguments(resume)[0].training_graph
        assert not cli._arguments([*resume, "--no-training-graph"])[0].training_graph
        assert not cli._arguments([*resume, "--eval-only", "--device", "cpu"])[0].training_graph


@pytest.mark.parametrize("amp,dtype", [("off", None), ("bf16", torch.bfloat16)])
def test_capture_after_calibration_reused_across_epochs(amp, dtype):
    # Exercise the host loop on CPU without pretending to capture CUDA work.
    calls = []

    class Classifier(nn.Linear):
        def forward(self, x):
            calls.append(("train" if self.training else "eval", x.shape[1]))
            return super().forward(x.unpack().float().mean(0).flatten(1))

    class Graph:
        def __init__(self, model, x, y, *, amp_dtype):
            calls.append(("capture", amp_dtype))
            assert model.training and x.shape[1] == len(y) == 2
            self.model = model

        def __call__(self, x, y):
            calls.append(("replay", len(y)))
            logits = self.model(x)
            loss = nn.functional.cross_entropy(logits, y)
            params = tuple(self.model.parameters())
            for p, g in zip(params, torch.autograd.grad(loss, params)):
                p.grad = g
            return loss.detach(), logits.detach()

    def calibrate(*_):
        calls.append(("calibration", None))
        return {"fits_budget": True}

    a, _ = cli._arguments(["--device", "cpu", "--fake", "--steps", "2", "--batch-size", "2"])
    model = Classifier(4, 5)
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    gen = torch.Generator().manual_seed(72)
    loader = [(torch.ones(n, 1, 2, 2), torch.arange(n)) for n in (2, 2, 1)]
    graph = cli._GraphRunner(model, amp)
    with patch.object(cli, "PackedTrainingGraph", Graph), patch.object(cli, "_schedule", calibrate):
        for epoch in range(2):
            metrics, report = cli._epoch(a, model, loader, gen, optimizer=opt, scaler=scaler,
                                         training_graph=graph, calibrate=epoch == 0)
            assert metrics["graph_batches"] == 2 and metrics["eager_batches"] == 1
            assert metrics["samples"] == 5 and bool(report) == (epoch == 0)
            val, _ = cli._epoch(a, model, loader, gen, training_graph=graph)
            assert val["graph_batches"] == 0 and val["eager_batches"] == 3
    assert calls[:2] == [("calibration", None), ("capture", dtype)]
    assert calls.count(("capture", dtype)) == 1
    assert calls.count(("replay", 2)) == 4 and ("replay", 1) not in calls
    assert calls.count(("train", 1)) == 2


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                    reason="packed CUDA backend unavailable")
@pytest.mark.parametrize("amp", ["off", "bf16"])
def test_fake_tiny_training_graph_resume_and_tail(tmp_path, amp):
    pytest.importorskip("torchvision")
    if amp == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    # Five of 64 synthetic images train in batches of two, two and one.
    flags = ["--fake", "--device", "cuda", "--amp", amp, "--profile", "tiny",
             "--training-graph", "--deterministic-cudnn", "--memory-efficient", "true", "--steps", "2",
             "--val-size", "59", "--batch-size", "2", "--epochs", "2",
             "--max-eval-batches", "1", "--seed", "411"]
    full, split = tmp_path / "full", tmp_path / "split"
    resume = ["--resume", str(split / "last.pt")]
    with patch.object(cli, "PackedTrainingGraph", wraps=PackedTrainingGraph) as capture:
        cli.main([*flags, "--output", str(full)])
        assert capture.call_count == 1
        cli.main([*flags, "--stop-after", "1", "--output", str(split)])
        assert capture.call_count == 2
        cli.main(resume)
        assert capture.call_count == 3
        result = cli.main([*resume, "--eval-only"])
        assert capture.call_count == 3 and not result["eval"]["graph_batches"]
    for path in (full, split):
        rows = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
        assert [r["epoch"] for r in rows] == [1, 2]
        for row in rows:
            train = row["train"]
            assert train["samples"] == 5 and train["optimizer_steps"] == 3
            assert train["graph_batches"] == 2 and train["eager_batches"] == 1
            assert train["skipped_steps"] == 0
            assert row["eval"]["graph_batches"] == 0 and row["eval"]["eager_batches"] == 1
    a, b = (torch.load(path / "last.pt", map_location="cpu", weights_only=True)
            for path in (full, split))
    assert a["config"]["training_graph"] is b["config"]["training_graph"] is True
    assert a["config"]["deterministic_cudnn"] is b["config"]["deterministic_cudnn"] is True
    assert a["model"]["stem.bn.num_batches_tracked"].item() == 6
    assert a["rng"].pop("numpy") == b["rng"].pop("numpy")
    for key in ("model", "optimizer", "scheduler", "scaler", "rng"):
        torch.testing.assert_close(a[key], b[key], rtol=1e-5, atol=1e-6)
