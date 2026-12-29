# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import PackedSpikes
from tools.check_triple_gradients import _compare, _conv, _error, _vjp, check_case


def test_error_distinguishes_signed_zero_and_rejects_nonfinite():
    pos = torch.zeros(2)
    err = _error(pos, -pos)
    assert err == {"bitwise": False, "max_abs": 0., "relative_l2": None}
    assert _error(torch.ones(2), pos)["relative_l2"] == 1
    with pytest.raises(FloatingPointError):
        _error(pos, pos + float("nan"))


def test_report_detects_threshold_flips_with_close_currents():
    x = torch.ones(1)
    base = dict(current=x, dx=x, dw=x)
    ticks = dict(bits=torch.zeros(2, 1, 4, dtype=torch.bool), dx=x, dw=x)
    ref = dict(base, eval=ticks, train=ticks)
    got = dict(base, eval=dict(ticks, bits=~ticks["bits"], dw=x + .25), train=ticks)
    result = _compare(ref, got, exact=False)
    assert result["eval"]["by_step"] == [4, 4]
    assert result["eval"]["dw"]["relative_l2"] == .25
    assert result["train"]["flips"] == 0
    with pytest.raises(AssertionError):
        _compare(ref, got, exact=True)
    with pytest.raises(AssertionError, match="standalone"):
        _compare(ref, dict(got, dx=x * .5), exact=False)


def test_dense_control_exposes_all_three_edges():
    shape = (2, 1, 4, 4)
    bits = PackedSpikes.from_bool(torch.ones(shape, dtype=torch.bool)).payload
    case = dict(shape=shape, packed=[bits] * 3, weight=torch.ones(1, 1, 3, 3))
    current, params = _conv(case, "cudnn")
    assert current[0].tolist() == [[[12., 18.], [18., 27.]]]
    dx, dw = _vjp(current, params, torch.ones_like(current))
    assert dx.sum() == 50 and dw.sum() == 150
    assert len({id(t) for t in params[:3]}) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cached_vjp_and_immutable_running_stats():
    pytest.importorskip("snngrow_backend")
    gen = torch.Generator(device="cuda").manual_seed(325)
    shape = (64, 32, 32, 32)
    data = tuple(PackedSpikes.from_bool(
        torch.rand(shape, device="cuda", generator=gen) < p).payload for p in (.16, .04, .02))
    ones = torch.ones(128, device="cuda")
    bn = dict(weight=ones, bias=ones * 0., running_mean=ones * 0., running_var=ones, eps=1e-5)
    case = dict(shape=shape, steps=4, packed=data, cell={}, bn=bn,
                weight=torch.randn(128, 32, 3, 3, device="cuda", generator=gen) / 17.)
    result = check_case(case)
    assert result.keys() == {"fused", "counted", "cudnn"}
    for mode in result:
        for tag in ("train", "eval"):
            row = result[mode][tag]
            assert row["sites"] == 64 * 128 * 16 * 16
            assert len(row["by_step"]) == 4
    assert result["fused"]["train"]["flips"] == 0
    assert result["counted"]["dw"]["bitwise"]
    assert torch.equal(bn["running_mean"], ones * 0.)
    assert torch.equal(bn["running_var"], torch.ones_like(ones))
