# SPDX-License-Identifier: Apache-2.0
"""Native low-precision IF rounding, ballot packing and first-order VJP."""
import pytest
import torch

from snngrow.experimental import (PackedConv2d, PackedConvBNNeuron, PackedIFCell,
                                   PackedPLIFCell, PackedSpikes)
from snngrow.experimental import _tc_if
from snngrow.experimental.tensorcore import packed_tensor_cores
from tools.resnet_reference import Threshold


def _block():
    return PackedConvBNNeuron(PackedConv2d(1, 2, 3, padding=1, bias=False),
                              torch.nn.BatchNorm2d(2), PackedIFCell(), bn_mode="torch")


@pytest.mark.parametrize("option", ["state", "identity", "cache", "plif", "stats", "fused",
                                    "replay", "reset", "detach_reset", "alpha", "threshold"])
def test_unsupported_if_policy(option):
    unit = _block()
    if option == "plif":
        unit.cell = PackedPLIFCell()
    if option == "stats":
        unit.bn_mode = "stats"
    unit.memory_efficient = option == "replay"
    unit.fused_if_bn_backward = option == "fused"
    unit.cell.detach_reset = option == "detach_reset"
    unit.cell.v_reset = None if option == "reset" else 0.
    unit.cell.v_threshold = .9 if option == "threshold" else 1.
    unit.cell.alpha = 3. if option == "alpha" else 4.
    with pytest.raises(ValueError, match="default IF"):
        _tc_if.check(unit, 0 if option == "state" else None,
                     0 if option == "identity" else None, option == "cache")


def test_cpu_stays_fp32_with_amp_match_requested():
    unit = _block()
    x = PackedSpikes.from_bool(torch.ones(4, 2, 1, 4, 4, dtype=torch.bool))
    with packed_tensor_cores(match_amp=True):
        out, final = unit(x)
    assert final.dtype == torch.float32 and out.requires_grad
    assert unit.bn.num_batches_tracked.item() == 1


@pytest.fixture(params=[torch.float16, torch.bfloat16])
def dtype(request):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+")
    return request.param


@pytest.mark.parametrize("shape", [(4, 1, 1, 8, 8), (4, 1, 1, 3, 11), (5, 1, 1, 1, 1)])
@pytest.mark.parametrize("grad", ["both", "spikes", "final"])
def test_amp_if_and_reset_vjp(dtype, shape, grad):
    torch.manual_seed(932)
    x = torch.randn(shape, device="cuda", dtype=dtype).transpose(-2, -1)
    # Strictly below one in FP32, rounded to exactly one in AMP.
    eps = torch.finfo(dtype).eps
    x[0, 0, 0, 0, 0] = .5
    x[1, 0, 0, 0, 0] = .5 - eps / 4
    x.requires_grad_()
    bits, final = _tc_if.apply(x)
    v = torch.zeros_like(x[0])
    events = []
    for z in x.unbind():
        u = v + z
        spike = Threshold.apply(u - 1.)
        v = u * (1 - spike)
        events.append(spike)
    dense = torch.stack(events)
    assert dense[1, 0, 0, 0, 0] == 1
    assert bits.storage_nbytes == (x.numel() + 7) // 8
    assert torch.equal(bits.payload, PackedSpikes.from_bool(dense.bool()).payload)
    torch.testing.assert_close(final, v, rtol=0, atol=0)
    assert bits._carrier.dtype == torch.float32 and bits._carrier.stride() == (0,) * 5
    ds, dv = torch.randn_like(dense), torch.randn_like(v)
    packed, ref, grads = [], [], []
    if grad != "final":
        packed.append(bits._carrier)
        ref.append(dense)
        grads.append(ds)
    if grad != "spikes":
        packed.append(final)
        ref.append(v)
        grads.append(dv)
    actual, = torch.autograd.grad(packed, x, grads)
    expected, = torch.autograd.grad(ref, x, grads)
    torch.testing.assert_close(actual, expected, rtol=2 * eps, atol=2 * eps)
    with torch.no_grad():
        out, state = _tc_if.apply(x)
    assert not out.requires_grad and torch.equal(out.payload, bits.payload)
    torch.testing.assert_close(state, v, rtol=0, atol=0)


def test_torch_bn_amp_policy(dtype):
    unit = _block().cuda().train()
    x = PackedSpikes.from_bool(torch.rand(4, 2, 1, 8, 8, device="cuda") > .5)
    seen = []
    with unit.bn.register_forward_pre_hook(lambda m, a: seen.append(a[0].dtype)):
        with packed_tensor_cores(match_amp=True), torch.autocast("cuda", dtype):
            out, final = unit(x)
            with pytest.raises(ValueError, match="default IF"):
                unit(x, final)
    assert seen == [dtype] and unit.bn.num_batches_tracked.item() == 1
    assert final.dtype == dtype
    out._carrier.backward(torch.ones_like(out._carrier))
    assert all(torch.isfinite(p.grad).all() for p in unit.parameters())
