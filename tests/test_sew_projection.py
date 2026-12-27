# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch
import copy

import pytest
import torch

from snngrow.experimental import PackedSpikes, packed_sigmoid
from snngrow.experimental.resnet import PackedBasicBlock
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.terms import _ProjectionGradient, _projection_terms


def test_hook_sees_plain_tuple():
    block = PackedBasicBlock(2, 4, stride=2, sew="ADD")
    streams = (PackedSpikes.from_bool(torch.rand(1, 2, 2, 4, 4) < .6),) * 2
    seen = []

    def inspect(module, args):
        seen.append(type(args[0]))
        return (type(args[0])(args[0]),)

    with block.first.register_forward_pre_hook(inspect), patch(
            "snngrow.experimental.resnet._projection_terms", side_effect=AssertionError):
        block(streams)
    assert seen == [tuple]


def test_projection_repeated_edges():
    a, b = [torch.randn(3, 5, requires_grad=True) for _ in range(2)]
    edge = _ProjectionGradient.apply(a, b, a)
    assert edge.data_ptr() == a.data_ptr()
    dx, dy = torch.randn_like(a), torch.randn_like(a)
    ga, gb = torch.autograd.grad((edge, edge), (a, b), (dx, dy))
    assert torch.equal(gb, dx + dy) and torch.equal(ga, 2 * gb)


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                    reason="requires CUDA extension")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("replay", [True, False])
@pytest.mark.parametrize("different", [True, False])
def test_projection_pair(dtype, replay, different):
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    model = PackedBasicBlock(8, 16, stride=2, sew="ADD", neuron="plif", device="cuda",
                             backend="cuda", add_backend="ordered", memory_efficient=replay)
    model.first.bn_mode = model.second.bn_mode = model.downsample.bn_mode = "torch"
    prior = copy.deepcopy(model)
    data = torch.randn(3, 2, 2, 8, 9, 7, device="cuda")

    def run(block):
        x = data.detach().requires_grad_()
        a, b, c = [packed_sigmoid(t) for t in x.unbind()]
        streams = (a, b, c.detach() if different else a)
        pair = _projection_terms(streams)
        assert all(m is n for m, n in zip(streams, pair))
        if different:
            assert pair.gradient.data_ptr() == a._carrier.data_ptr()
        else:
            assert pair is streams
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            y, z = block(streams)
        gy, gz = (s._carrier for s in (y, z))
        torch.autograd.backward((gy, gz), (torch.ones_like(gy), -torch.ones_like(gz)))
        return [y.payload, z.payload, x.grad] + [p.grad for p in block.parameters()]

    with torch.backends.cudnn.flags(deterministic=True), patch.object(
            PackedSpikes, "unpack", side_effect=AssertionError("dense spikes")):
        with patch("snngrow.experimental.resnet._projection_terms", side_effect=lambda x: x):
            old = run(prior)
        new = run(model)
    for a, b in zip(old, new):
        assert a is not None and torch.equal(a, b)
