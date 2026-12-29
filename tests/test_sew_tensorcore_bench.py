# SPDX-License-Identifier: Apache-2.0
from argparse import Namespace

import pytest
import torch

from tools import benchmark_sew_tensorcore as bench, probe_tc_threshold as probe_tc


@pytest.mark.parametrize("flags", [
    ["--compare-policies", "--compare-channels"],
    ["--steps", "0"], ["--windows", "65"], ["--chunk", "9", "--steps", "8"],
    ["--duty", "nan"], ["--lr", "inf"], ["--start-temp", "56"],
    ["--device-index", "-1"], ["--dtype", "fp32"], ["--output", "invalid.txt"],
])
def test_reject_invalid_before_nvml(flags):
    with pytest.raises(SystemExit):
        bench.main(["--resume", "best.pt", "--data", ".", "--output", "new.json",
                    "--dtype", "bf16", *flags])


def test_dispatch_audit_freezes_first_counts():
    audit = {}
    counts = dict(forward=13, dinput=13, dweight=13, cublas=3)
    bench._audit_calls(audit, counts)
    counts["forward"] = 0
    assert audit["calls_per_update"]["forward"] == 13
    with pytest.raises(RuntimeError):
        bench._audit_calls(audit, counts)
    with pytest.raises(RuntimeError):
        bench._audit_calls(audit, dict(forward=12, dinput=12, dweight=12, cublas=3))


@pytest.mark.parametrize("key", ["forward", "dinput", "dweight", "cublas"])
def test_dispatch_rejects_missing_kernel(key):
    counts = dict(forward=13, dinput=13, dweight=13, cublas=3)
    del counts[key]
    with pytest.raises(RuntimeError):
        bench._audit_calls({}, counts)
    counts[key] = 0
    with pytest.raises(RuntimeError):
        bench._audit_calls({}, counts)


def test_deltas_have_explicit_reference():
    def probe(v):
        return (torch.tensor([[1., 2.]]), 1., {"grad": torch.tensor([v])},
                {"mean": torch.tensor([1.])})

    out = bench._comparisons(dict(torch=probe(1.), gate=probe(2.), tensorcore=probe(3.)))
    assert out["tensorcore_vs_gate"]["gradients"]["relative_l2"] == pytest.approx(.5)
    assert out["tensorcore_vs_torch"]["gradients"]["relative_l2"] == pytest.approx(2.)
    assert out["gate_vs_torch"]["gradients"]["relative_l2"] == pytest.approx(1.)

    out = bench._comparisons(dict(torch=probe(1.), matched=probe(2.), channel=probe(3.)))
    assert set(out) == {"channel_vs_torch", "matched_vs_torch", "channel_vs_matched"}
    assert out["channel_vs_torch"]["gradients"]["relative_l2"] == pytest.approx(2.)
    assert out["matched_vs_torch"]["gradients"]["relative_l2"] == pytest.approx(1.)
    assert out["channel_vs_matched"]["gradients"]["relative_l2"] == pytest.approx(.5)


def test_mode_selection_preserves_existing_comparisons():
    default = ("torch", "gate", "tensorcore")
    assert bench._modes(Namespace()) == default
    assert bench._modes(Namespace(compare_policies=True)) == (*default, "reuse", "matched")
    assert bench._modes(Namespace(compare_channels=True)) == ("torch", "matched", "channel")


@pytest.mark.parametrize("key", ["layout_reuses", "channel_forwards", "channel_dweights", "counted_dweights"])
def test_channel_audit_requires_all_six_hidden_edges(key):
    calls = dict(forward=13, dinput=13, dweight=13, cublas=3, layout_reuses=3,
                 channel_forwards=6, channel_dweights=6, counted_dweights=3)
    audit = {}
    bench._audit_calls(audit, calls, "channel")
    assert audit["calls_per_update"] == calls
    assert probe_tc._forward_counts("channel", calls) == dict(mma_forwards=13, channel_forwards=6)
    with pytest.raises(RuntimeError):
        bench._audit_calls({}, calls, "matched")
    with pytest.raises(RuntimeError):
        probe_tc._forward_counts("match_amp", calls)
    calls[key] -= 1
    with pytest.raises(RuntimeError):
        bench._audit_calls({}, calls, "channel")
    if not key.endswith("_dweights"):
        with pytest.raises(RuntimeError):
            probe_tc._forward_counts("channel", calls)
    del calls[key]
    with pytest.raises(RuntimeError):
        bench._audit_calls({}, calls, "channel")
