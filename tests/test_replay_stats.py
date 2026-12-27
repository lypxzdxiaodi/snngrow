# SPDX-License-Identifier: Apache-2.0
"""Training BN statistics reuse, packed rounding selectors and reset decisions."""
import copy

import pytest
import torch
from torch import nn

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell, PackedSpikes, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "replay_stats_cuda"),
    reason="requires native CUDA BN statistics replay")


def test_stats_cpu_fallback():
    torch.manual_seed(103)
    layer = PackedConvBNNeuron(PackedConv2d(2, 3, 1), nn.BatchNorm2d(3), PackedIFCell(),
                               bn_mode="stats", memory_efficient=True)
    ref = copy.deepcopy(layer)
    ref.bn_mode = "torch"
    x = PackedSpikes.from_bool(torch.rand(3, 2, 2, 3, 5) < .4)
    for model in (ref, layer):
        y, last = model(x)
        ((y * 1.).sum() + last.sum()).backward()
    torch.testing.assert_close(layer.state_dict(), ref.state_dict())
    for a, b in zip(layer.parameters(), ref.parameters()):
        torch.testing.assert_close(a.grad, b.grad)


@gpu
@pytest.mark.parametrize("plif", [False, True])
@pytest.mark.parametrize("steps,batch,c,h,skip", [
    (4, 16, 8, 16, False), (7, 1, 3, 5, True), (19, 1, 5, 3, False),
])
def test_stats_preserve_forward_and_vjp(monkeypatch, plif, steps, batch, c, h, skip):
    torch.manual_seed(808)
    cell = (PackedPLIFCell(init_tau=2.5, v_threshold=.625, v_reset=None)
            if plif else PackedIFCell(v_threshold=.625))
    saved = PackedConvBNNeuron(PackedConv2d(c, c, 1, bias=False), nn.BatchNorm2d(c),
                               cell, bn_mode="torch").cuda()
    with torch.no_grad():
        saved.bn.weight.normal_()
        saved.bn.bias.normal_()
        saved.bn.weight[0] = 0.
        saved.bn.bias[0] = .625
    replay = copy.deepcopy(saved)
    replay.memory_efficient = True
    stats = copy.deepcopy(replay)
    stats.bn_mode = "stats"
    x = torch.randn(steps, batch, c, h, h, device="cuda", requires_grad=True)
    state = torch.randn_like(x[0])
    state[:, 0] = 0.
    state.requires_grad_()
    ds, dv = torch.randn_like(x), torch.randn_like(state)

    def run(model):
        spikes = packed_sigmoid(x)
        observed = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: observed.append(t) or t, lambda t: t):
            if skip:
                out, last = model._torch_bn(spikes, state, identity=spikes)
            else:
                out, last = model(spikes, state)
        if model is stats:
            assert any(t.data_ptr() == out._data.data_ptr() for t in observed)
            assert not any(t.is_floating_point() and t.shape == x.shape for t in observed)

            def forbidden(*args, **kwargs):
                pytest.fail("unexpected second training BN reduction")

            monkeypatch.setattr(torch.ops.aten, "_batch_norm_impl_index", forbidden)
        grad = torch.autograd.grad((out * 1., last), (x, state, *model.parameters()), (ds, dv))
        assert model.bn.num_batches_tracked.item() == 1
        return (out.payload, last, tuple(model.bn.buffers())), grad

    expected, expected_grad = run(saved)
    for model in (replay, stats):
        actual, actual_grad = run(model)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-4, atol=3e-4)


@gpu
def test_rounding_bits_order_tail_and_recipe_validation():
    ext = cuda_extension()
    x = torch.arange(35, device="cuda", dtype=torch.float32).reshape(1, 1, 1, 5, 7)
    zero, one = x.new_zeros(1), x.new_ones(1)
    norm = x.clone()
    norm.flatten()[1::3] += 1
    args = (x, norm, zero, one, one, zero)
    flags = ext.bn_rounding_cuda(*args)
    assert flags.shape == (5,) and flags.dtype == torch.uint8
    torch.testing.assert_close(flags, ext.pack_cuda(norm == x), atol=0, rtol=0)
    with pytest.raises(RuntimeError):
        ext.bn_rounding_cuda(x.transpose(-1, -2), *args[1:])
    with pytest.raises(RuntimeError):
        ext.bn_rounding_cuda(*args[:-1], zero.expand(2))
    params = (x, None, None, None, None, False, 1., 0., 4., False, None)
    recipe = [zero, one, one, zero, flags, flags]
    for bad in (recipe[:-1], recipe[:-1] + [flags[:-1]], recipe[:4] + [flags.float(), flags],
                [zero.double()] + recipe[1:]):
        with pytest.raises(RuntimeError):
            ext.replay_stats_cuda(*params, bad)


@gpu
def test_reset_derivative_uses_original_firing_bits():
    # A rounding change could swap either threshold decision. Force both
    # cases with a known one-step hard-reset derivative and no spike loss.
    ext = cuda_extension()
    x = torch.tensor([1. - 2.**-24, 1., 1. + 2.**-23], device="cuda").view(1, 1, 1, 1, 3)
    zero, one = x.new_zeros(1), x.new_ones(1)
    flags = ext.pack_cuda(torch.ones_like(x, dtype=torch.bool))
    fired = torch.tensor([True, False, True], device="cuda").view_as(x)
    state = torch.zeros_like(x[0])
    recipe = [zero, one, one, zero, flags, ext.pack_cuda(fired)]
    dz, di, _ = ext.replay_stats_cuda(x, state, None, None, torch.ones_like(state),
                                      False, 1., 0., 4., True, None, recipe)
    torch.testing.assert_close(dz, (~fired).float(), rtol=0., atol=0.)
    torch.testing.assert_close(di, dz[0], rtol=0., atol=0.)
