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


def test_chain_excludes_observable_stages():
    from snngrow.experimental.resnet import PackedResNet, _can_chain
    net = PackedResNet(layers=(2,), widths=(4,), sew="ADD", small_stem=True)
    stages = [net.layer1]
    assert _can_chain(stages)
    for module in (net.layer1, net.layer1[0], net.layer1[1].first):
        with module.register_forward_pre_hook(lambda *args: None):
            assert not _can_chain(stages)
    net.layer1[1].first.add_backend = "separate"
    assert not _can_chain(stages)


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                    reason="requires CUDA extension")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bn,replay", [("torch", False), ("stats", True), ("fused", True)])
@pytest.mark.parametrize("depth,size", [(2, 8), (4, 9)])
def test_nested_add_full_backward(dtype, bn, replay, depth, size):
    from snngrow.experimental.resnet import PackedResNet, _extend_projection
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    torch.manual_seed(923)
    net = PackedResNet(layers=(depth, 2), widths=(8, 16), in_channels=4,
                       num_classes=7, small_stem=True, sew="ADD", neuron="plif",
                       backend="cuda", device="cuda", memory_efficient=replay,
                       add_backend="ordered", bn_mode=bn)
    prior = copy.deepcopy(net)
    data = torch.randn(3, 2, 4, size, size, device="cuda")

    def run(model):
        x = data.detach().requires_grad_()
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            y = model(packed_sigmoid(x), return_sequence=True)
        y.float().square().sum().backward()
        return [y, x.grad, *[p.grad for p in model.parameters()], *model.buffers()]

    with torch.backends.cudnn.flags(deterministic=True), patch.object(
            PackedSpikes, "unpack", side_effect=AssertionError("dense spikes")):
        with patch("snngrow.experimental.resnet._can_chain", return_value=False):
            expected = run(prior)
        with patch("snngrow.experimental.resnet._extend_projection", wraps=_extend_projection) as join:
            actual = run(net)
            assert join.call_count == depth + 2
    for a, b in zip(actual, expected):
        assert a is not None and torch.equal(a, b)
