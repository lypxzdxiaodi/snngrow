# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedConv2d
from tools.probe_sew_threshold import _near, _repack, _replay, _summarize, main


def test_screen_includes_equality_and_reset_without_updating_running_stats():
    bn = torch.nn.BatchNorm2d(1)
    unit = SimpleNamespace(bn=bn, cell=SimpleNamespace(v_threshold=1.))
    # Batch-normalized charge is exactly 0.5 each step. At step two
    # equality fires and resets the potential, so step three is outside.
    x = torch.ones((6, 1, 1, 1), requires_grad=True)
    with torch.no_grad():
        bn.weight.zero_()
        bn.bias.fill_(.5)
    saved = {k: v.clone() for k, v in bn.named_buffers()}
    assert _near(x, unit, 3, 1e-7) == 2
    assert _near(x, unit, 1, 1e-7) == 0
    for k, v in bn.named_buffers():
        assert torch.equal(saved[k], v)


def test_unary_repack_preserves_multiplicity_and_one_gradient_edge():
    x = torch.tensor([0., 1., 2., 3.], requires_grad=True)
    planes = _repack(x, 3)
    assert torch.equal(sum(p.unpack().float() for p in planes), x)
    assert planes[0]._carrier is x
    assert all(p._carrier is None for p in planes[1:])


def test_discrepancy_summary_respects_native_execution_order():
    stats = {"b": [2, 1], "a": [0, 1], "c": [0, 0]}
    row = _summarize(("a", "b", "c"), stats)
    assert row["first"] == "a" and row["total"] == 4
    assert row["by_cell"] == {"a": [0, 1], "b": [2, 1]}
    assert _summarize(("c",), {"c": [0]})["first"] is None
    with pytest.raises(ValueError):
        _summarize(("a",), {})


@pytest.mark.parametrize("flags", [
    ["--margin", "0"], ["--margin", "nan"], ["--margin", ".1", ".1"],
    ["--batches", "0"], ["--device-index", "-1"],
])
def test_invalid_settings_rejected_before_nvml(flags):
    with pytest.raises(SystemExit):
        main(["--resume", "best.pt", "--data", "data", "--device-index", "0",
              "--output", "diagnosis.json", *flags])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("streams", [1, 3])
def test_packed_replay_gradient_for_numeric_input_counts(streams):
    pytest.importorskip("snngrow_backend")
    conv = PackedConv2d(32, 16, 3, padding=1, bias=False, backend="cuda", device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(928)
    x = torch.randint(streams + 1, (4, 32, 8, 8), device="cuda", generator=gen).float()
    x.requires_grad_()
    # Unit weights and cotangents keep the exact gradient representable.
    with torch.no_grad():
        conv.weight.fill_(1)
    y = _replay(x, conv, streams)
    ref = torch.nn.functional.conv2d(x, conv.weight, padding=1)
    assert torch.equal(y, ref)
    for a, b in zip(torch.autograd.grad(y.sum(), (x, conv.weight)),
                    torch.autograd.grad(ref.sum(), (x, conv.weight))):
        assert torch.equal(a, b)
