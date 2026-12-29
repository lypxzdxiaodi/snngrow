# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tools import benchmark_sew_tensorcore as bench


@pytest.mark.parametrize("flags", [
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
