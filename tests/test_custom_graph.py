# SPDX-License-Identifier: Apache-2.0
"""Opt-in custom classifier graph capture, execution selection and resume."""
import random

import numpy as np
import pytest
import torch
from torch import nn

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedGlobalAvgPool2d, PackedIFCell, PackedSpikes,
)
from snngrow.experimental._backend import cuda_extension
from snngrow.training import CIFARData, Trainer, create_model, register_model, registry
from snngrow.training.api import _options


class Classifier(nn.Module):
    def __init__(self, *, num_classes, backend):
        super().__init__()
        self.block = PackedConvBNNeuron(
            PackedConv2d(3, 8, 3, stride=2, padding=1, bias=False, backend=backend),
            nn.BatchNorm2d(8), PackedIFCell(backend=backend))
        self.pool = PackedGlobalAvgPool2d(keepdim=False, backend=backend)
        self.head = nn.Linear(8, num_classes)

    def forward(self, spikes):
        assert isinstance(spikes, PackedSpikes)
        hidden, _ = self.block(spikes)
        assert isinstance(hidden, PackedSpikes)
        return self.head(self.pool(hidden).mean(0))


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setattr(registry, "_FACTORIES", {})
    register_model("ready_v1", Classifier, graph_safe=True)
    register_model("plain_v1", Classifier)


def test_failed_probe_restores_host_rng():
    before = registry._host_rng()
    with pytest.raises(ValueError, match="rejected"):
        with registry._fork_host_rng():
            random.random()
            np.random.random()
            assert registry._host_rng() != before
            raise ValueError("rejected")
    assert registry._host_rng() == before


def test_registration_must_explicitly_allow_graphs():
    with pytest.raises(TypeError, match="graph_safe"):
        register_model("bad", Classifier, graph_safe=1)
    with pytest.raises(ValueError, match="graph_safe"):
        _options(model="plain_v1", graph_policy="graph")
    with pytest.raises(ValueError, match="cuda"):
        _options(model="ready_v1", device="cpu", graph_policy="sgd")
    with pytest.raises(ValueError, match="bf16"):
        _options(model="ready_v1", graph_policy="auto", amp="fp16")
    with pytest.raises(ValueError, match="auto or dynamic"):
        _options(model="ready_v1", calibrate=True, graph_policy="sgd")
    with pytest.raises(ValueError, match="compact_pool"):
        _options(model="ready_v1", compact_pool=True)
    assert not _options(model="ready_v1", device="cpu")[0].training_graph


gpu = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                         reason="packed CUDA extension required")


@gpu
@pytest.mark.parametrize("policy,amp", [("graph", "off"), ("sgd", "bf16"), ("auto", "off"),
                                         ("dynamic", "bf16")])
def test_graph_steps_and_resume_match_eager(policy, amp, tmp_path):
    pytest.importorskip("torchvision")
    if amp == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    data = CIFARData(fake=True, val_size=7, batch_size=16, steps=2, device="cuda")
    # 57 train examples -> three graph-sized updates + one eager tail.
    model = create_model("ready_v1", device="cuda")
    ref = create_model("ready_v1", device="cuda")
    ref.load_state_dict(model.state_dict())
    before = model.head.weight.detach().clone()
    kw = dict(data=data, epochs=2, amp=amp, deterministic_cudnn=True)
    budget = 128 if policy == "dynamic" else None
    trainer = Trainer(model=model, graph_policy=policy, compact_pool=True,
                      memory_budget_mib=budget, reprofile_execution=policy == "auto", **kw)
    logs = []
    trainer.fit(output=tmp_path / "first", stop_after=1, on_epoch_end=logs.append)
    assert not torch.equal(before, model.head.weight)
    assert all(p.grad is None for p in model.parameters())
    if policy in ("auto", "dynamic"):
        info = logs[0]["execution_calibration"]
        assert {r["policy"] for r in info["candidates"]} == {"graph", "sgd", "eager"}
        assert not info["reused"]
        assert info["selection_us"] >= info["calibration_us"] > 0
        assert "total_break_even_steps" in info
    else:
        assert logs[0]["train"]["graph_batches"] == 3
        assert logs[0]["train"]["captured_optimizer_steps"] == (3 if policy == "sgd" else 0)
    # Reconstruct both graph and model on new storage.
    resumed = Trainer()
    resumed.fit(output=tmp_path / "second", resume=trainer.output / "last.pt",
                on_epoch_end=logs.append)
    if policy in ("auto", "dynamic"):
        assert logs[1]["execution_calibration"]["reused"]
    for row in logs:
        assert row["train"]["optimizer_steps"] == 4
        assert row["train"]["eager_batches"] >= 1
    control = Trainer(model=ref, **kw)
    control.fit(output=tmp_path / "control")

    def state(run):
        return torch.load(run.output / "last.pt", map_location="cpu", weights_only=True)

    got, wanted = state(resumed), state(control)
    for key in ("model", "optimizer"):
        torch.testing.assert_close(got[key], wanted[key], rtol=0, atol=0)
    for key in ("python", "numpy"):
        assert got["rng"][key] == wanted["rng"][key]
    for key in ("cpu", "cuda", "encoder", "shuffle"):
        assert torch.equal(got["rng"][key], wanted["rng"][key])
    assert got["config"]["graph_policy"] == policy
    assert resumed.evaluate()["eval"]["loss"] == control.evaluate()["eval"]["loss"]


@gpu
def test_short_custom_job_skips_preflight_and_probes(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    data = CIFARData(fake=True, val_size=7, batch_size=16, steps=2, device="cuda")
    logs = []

    def unsupported(*args, **kwargs):
        pytest.fail("no copied classifier or graph should be needed")

    monkeypatch.setattr(registry._RegisteredClassifier, "check_capture", unsupported)
    job = Trainer(model="ready_v1", data=data, graph_policy="dynamic", epochs=2)
    job.fit(output=tmp_path / "short", stop_after=1, on_epoch_end=logs.append)
    job.fit(resume=job.output / "last.pt", on_epoch_end=logs.append)
    for record in logs:
        report = record["execution_calibration"]
        assert report["skipped"] == "short_horizon" and not report["reused"]
        assert report["expected_steps"] == 3
        assert report["calibration_us"] == report["live_capture_us"] == 0
        assert record["train"]["eager_batches"] == record["train"]["optimizer_steps"] == 4


@gpu
def test_explicit_calibration_and_guardrails(tmp_path):
    pytest.importorskip("torchvision")
    a, _ = _options(model="ready_v1", device="cuda", calibrate=True)
    assert a.graph_policy == "auto" and a.training_graph and a.force_profile
    data = CIFARData(fake=True, val_size=3, batch_size=2, steps=2, device="cuda")

    @register_model("stateful", graph_safe=True)
    class Stateful(Classifier):
        def reset_sequence(self):
            self.calls = 0

    @register_model("counter", graph_safe=True)
    class Counter(Classifier):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    @register_model("randomized", graph_safe=True)
    class Randomized(Classifier):
        def forward(self, x):
            return super().forward(x) + torch.rand((), device=x.device)

    @register_model("host_random", graph_safe=True)
    class HostRandom(Classifier):
        def forward(self, x):
            return super().forward(x) + random.random()

    @register_model("mutated", graph_safe=True)
    class Mutated(Classifier):
        def forward(self, x):
            with torch.no_grad():
                self.head.weight.mul_(2)
            return super().forward(x)

    @register_model("post_hook", graph_safe=True)
    class PostHook(Classifier):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.head.weight.register_post_accumulate_grad_hook(lambda p: p.grad.zero_())

    for key in ("stateful", "counter", "randomized", "host_random", "mutated", "post_hook"):
        net = create_model(key, device="cuda")
        before = {k: t.clone() for k, t in net.state_dict().items()}
        job = Trainer(model=net, data=data, graph_policy="graph", epochs=1, max_train_batches=1)
        with pytest.raises(ValueError, match="graph_safe"):
            job.fit(output=tmp_path / key)
        torch.testing.assert_close(net.state_dict(), before, rtol=0, atol=0)
        assert not getattr(net, "calls", 0)
