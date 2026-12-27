# SPDX-License-Identifier: Apache-2.0
"""Frozen arithmetic order and training-buffer updates in the fused replay path."""
import copy

import pytest
import torch
from torch import nn

from snngrow.experimental import PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.block import _coefficients


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "packed_bn_coefficients_cuda"),
    reason="training fusion CUDA extension unavailable")


@pytest.mark.parametrize("channels,momentum,affine", [
    (3, None, False), (32, None, True), (64, .1, True), (128, .5, True),
    (256, .9, False), (512, .1, True), (513, 0., True),
])
@torch.no_grad()
def test_one_pass_coefficients(channels, momentum, affine):
    rng = torch.Generator(device="cuda").manual_seed(741)
    bn = nn.BatchNorm2d(channels, momentum=momentum, affine=affine, device="cuda")
    if affine:
        bn.weight.normal_(generator=rng)
        bn.weight[0] = 0.
        bn.bias.normal_(generator=rng)
    bn.running_mean.normal_(generator=rng)
    bn.running_var.uniform_(.2, 1.3, generator=rng)
    ref = copy.deepcopy(bn)
    for batch in range(1, 4):
        x = torch.randn(4, 2, channels, 7, 5, device="cuda", generator=rng)
        x[:, :, 0] = 2.
        versions = [b._version for b in bn.buffers()]
        got = _coefficients(x, bn, replay=True)
        expected = _coefficients(x, ref)
        assert len({v.untyped_storage().data_ptr() for v in got[1:]}) == 1
        torch.testing.assert_close(got, expected, rtol=0., atol=0.)
        torch.testing.assert_close(tuple(bn.buffers()), tuple(ref.buffers()), rtol=0., atol=0.)
        assert bn.num_batches_tracked.item() == batch
        assert all(b._version > before for b, before in zip(bn.buffers(), versions))


@pytest.mark.parametrize("steps,spatial,batch", [(4, 16, 2), (8, 8, 4), (4, 4, 8)])
@pytest.mark.parametrize("kind,skip", [("if", False), ("if", True), ("plif", True), ("soft", False)])
def test_short_replay_preserves_reduction_order(steps, spatial, batch, kind, skip):
    # One extra time step with zero incoming derivative contributes exactly
    # zero to the VJP and selects the original general CUDA replay path.
    ext = cuda_extension()
    rng = torch.Generator(device="cuda").manual_seed(65)

    def normal(*size):
        return torch.randn(size, device="cuda", generator=rng)

    x = normal(steps, batch, 8, spatial, spatial)
    state = normal(*x.shape[1:])
    ds = normal(*x.shape)
    a, b = normal(2, x.size(2))
    w = None if kind == "if" else x.new_tensor(-.37)
    reset = None if kind == "soft" else -.125
    identity = normal(*x.shape) >= .4

    def run(extra):
        def extend(t):
            return torch.cat((t, torch.zeros_like(t[:1]))) if extra else t

        args = (extend(x), state, w, a, b, extend(ds), None, kind == "plif",
                .61, reset, 3., False)
        if skip:
            return ext.replay_skip_backward_cuda(*args, ext.pack_cuda(extend(identity)))
        return ext.replay_backward_cuda(*args)

    actual, expected = run(False), run(True)
    torch.testing.assert_close(actual[0], expected[0][:steps], rtol=0., atol=0.)
    torch.testing.assert_close(actual[1:], expected[1:], rtol=0., atol=0.)


@pytest.mark.parametrize("cell", [PackedIFCell, PackedPLIFCell])
def test_training_fusion_surrogate_gradients_and_nondefault_stream(cell):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rng = torch.Generator(device="cuda").manual_seed(916)
        layer = PackedConvBNNeuron(
            PackedConv2d(4, 8, 3, padding=1, bias=False, backend="cuda"),
            nn.BatchNorm2d(8), cell(backend="cuda"), memory_efficient=True).cuda()
        ref = copy.deepcopy(layer)
        ref.memory_efficient = False
        bits = torch.rand(4, 2, 4, 8, 8, device="cuda", generator=rng) > .57
        dy = torch.randn(4, 2, 8, 8, 8, device="cuda", generator=rng)
        dv = torch.randn(2, 8, 8, 8, device="cuda", generator=rng)

        def step(module):
            out, v = module(bits)
            grad = torch.autograd.grad((out * 1., v), tuple(module.parameters()), (dy, dv))
            return out.payload, v, grad

        a, b = step(layer), step(ref)
    stream.synchronize()
    torch.testing.assert_close(a[:2], b[:2], rtol=0., atol=0.)
    torch.testing.assert_close(a[2], b[2], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(tuple(layer.bn.buffers()), tuple(ref.bn.buffers()))
    assert layer.bn.num_batches_tracked.item() == 1


def test_reject_invalid_or_aliased_buffers_before_mutation():
    ext = cuda_extension()
    mean = torch.zeros(8, device="cuda")
    var, rm, rv = torch.ones_like(mean), torch.zeros_like(mean), torch.ones_like(mean)
    batches = torch.tensor(0, device="cuda", dtype=torch.long)
    for dst, count in ((rm, 1), (mean, 64), (rv, 64), (rm[::2], 64)):
        with pytest.raises(RuntimeError):
            ext.packed_bn_coefficients_cuda(mean, var, None, None, dst, rv,
                                            batches, count, 1e-5, .1)
    assert batches.item() == 0
