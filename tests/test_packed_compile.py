# SPDX-License-Identifier: Apache-2.0
"""Full-graph training must preserve both spike bytes and surrogate gradients."""
import copy

import pytest
import torch
from torch import nn
from snngrow.experimental import (
    PackedConvBNNeuron, PackedConv2d, PackedDropout, PackedIFCell, PackedLinear,
    PackedPLIFCell, PackedResidual, PackedSpikes, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None or not hasattr(torch, "compile"),
    reason="requires CUDA extension and torch.compile")


class Network(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.block = PackedConvBNNeuron(PackedConv2d(4, 4, k, padding=k // 2, bias=False),
                                        nn.BatchNorm2d(4), PackedPLIFCell(v_threshold=.71))
        self.dropout = PackedDropout(.25, step_mode="m", locked=True)
        self.residual = PackedResidual("OR")
        self.head = PackedLinear(4 * 7 * 5, 8)

    def forward(self, x, mask, initial):
        inp = packed_sigmoid(x)
        spikes, v = self.block(inp, initial)
        gated = self.dropout(spikes, mask=PackedSpikes.from_bool(mask))
        y = self.residual(gated, inp)
        return self.head(y.flatten(2)), v, y.payload


@pytest.mark.parametrize("dtype,k", [(None, 3), (torch.float16, 1), (torch.bfloat16, 3)])
def test_inductor_gradients_and_bn_state(dtype, k):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bfloat16 requires compatible GPU")
    torch.manual_seed(33)
    model = Network(k).cuda()
    other = copy.deepcopy(model)
    compiled = torch.compile(other, backend="inductor", fullgraph=True, dynamic=False)
    for _ in range(2):
        x = torch.randn(3, 2, 4, 7, 5, device="cuda", requires_grad=True)
        mask = torch.rand_like(x[0]) < .75
        v = torch.randn_like(x[0], requires_grad=True)
        dy = torch.randn(3, 2, 8, device="cuda")
        dv = torch.randn_like(v)

        def step(net):
            with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype):
                out, state, bits = net(x, mask, v)
            grads = torch.autograd.grad((out, state), (x, v, *net.parameters()), (dy, dv))
            return out, state, bits, grads

        eager = step(model)
        result = step(compiled)
        torch.testing.assert_close(result[:3], eager[:3], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(result[3], eager[3], rtol=3e-4, atol=2e-4)
        assert all(g.abs().max() > 0 for g in result[3])
        torch.testing.assert_close(tuple(other.buffers()), tuple(model.buffers()))


def test_inductor_dropout_rng_and_backward():
    drop = PackedDropout(.5)
    x = torch.ones(2049, device="cuda", requires_grad=True)

    def f(value):
        return drop(packed_sigmoid(value)) * 1.

    run = torch.compile(f, fullgraph=True)
    first, second = run(x), run(x)
    assert not torch.equal(first, second)
    for y in (first, second):
        s = (4 * x).sigmoid()
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], y * (1 - s) * s * 4)


@torch.no_grad()
def test_inductor_direct_eval():
    net = PackedConvBNNeuron(PackedConv2d(4, 6, 3, padding=1, groups=2), nn.BatchNorm2d(6),
                             PackedIFCell()).cuda().eval()

    def f(x):
        spikes, v = net.direct_eval(PackedSpikes.from_bool(x))
        return spikes.payload, v

    x = torch.rand(3, 1, 4, 5, 8, device="cuda") < .2
    torch.testing.assert_close(torch.compile(f, fullgraph=True)(x), f(x))
