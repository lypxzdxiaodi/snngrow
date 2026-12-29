# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import torch
from torch import nn

from snngrow.experimental import (PackedConvBNNeuron, PackedIFCell, PackedPLIFCell,
                                   PackedResNet, PackedSpikes, packed_temporal)
from snngrow.experimental import _if_bn
from snngrow.experimental.schedule import _signature

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def model(device="cpu"):
    return PackedResNet(layers=(1, 1), widths=(8, 16), num_classes=5,
                        small_stem=True, sew="ADD", bn_mode="torch", memory_efficient=False,
                        device=device)


def test_policy_is_opt_in_and_invalidates_calibration():
    m = model()
    keys = tuple(m.state_dict())
    original = _signature(m)
    blocks = [b for b in m.modules() if isinstance(b, PackedConvBNNeuron)]
    assert blocks and not any(b.fused_if_bn_backward for b in blocks)
    m._plans["old"] = {}
    with pytest.raises(TypeError):
        m.fuse_if_bn_backward_(1)
    assert m.fuse_if_bn_backward_() is m
    assert all(b.fused_if_bn_backward for b in blocks)
    assert not m._plans and _signature(m) != original
    assert tuple(m.state_dict()) == keys
    m.fuse_if_bn_backward_(False)
    assert not any(b.fused_if_bn_backward for b in blocks)
    assert _signature(m) == original


def test_cpu_fallback():
    a = model()
    b = copy.deepcopy(a).fuse_if_bn_backward_()
    x = PackedSpikes.from_bool(torch.rand(4, 2, 3, 16, 16) < .2)
    y, z = a(x), b(x)
    assert torch.equal(y, z)
    y.sum().backward()
    z.sum().backward()
    for u, v in zip(a.parameters(), b.parameters()):
        assert torch.equal(u.grad, v.grad)


@cuda
@pytest.mark.parametrize("size,n,reset,detach", [
    (16, 1, None, True), (16, 3, .25, False), (32, 9, None, False), (32, 32, 0., True)])
@pytest.mark.parametrize("loss", ["spikes", "state", "both", "broadcast"])
def test_if_bn_vjp(size, n, reset, detach, loss):
    pytest.importorskip("snngrow_backend")
    gen = torch.Generator(device="cuda").manual_seed(929)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    a = nn.BatchNorm2d(4, device="cuda")
    with torch.no_grad():
        a.weight.copy_(rand(4))
        a.bias.copy_(rand(4))
    b = copy.deepcopy(a)
    cell = PackedIFCell(v_reset=reset, detach_reset=detach, backend="cuda")
    x = rand(4, n, 4, size, size).requires_grad_()
    assert _if_bn.eligible(x, b, cell)
    sp, v = packed_temporal(a(x.flatten(0, 1)).view_as(x), cell)
    sq, w = _if_bn.apply_if_bn(x, b, cell)
    assert torch.equal(sp._data, sq._data) and torch.equal(v, w)
    assert sq._data.numel() == x.numel() // 8
    for l, r in zip(a.buffers(), b.buffers()):
        assert torch.equal(l, r)
    ds = rand(*x.shape) if loss != "broadcast" else x.new_ones(()).expand_as(x)
    dv = rand(*v.shape)

    def grads(bn, spikes, final):
        items = [(spikes._carrier, ds), (final, dv)]
        if loss != "both":
            items = [items[int(loss == "state")]]
        outputs, grad = zip(*items)
        return torch.autograd.grad(outputs, (x, bn.weight, bn.bias), grad)

    for ref, actual in zip(grads(a, sp, v), grads(b, sq, w)):
        if loss == "spikes":
            torch.testing.assert_close(actual, ref, rtol=1e-4, atol=5e-4)
        else:
            assert torch.equal(actual, ref)


@cuda
def test_fusion_selection_hooks_and_plif():
    pytest.importorskip("snngrow_backend")
    m = model("cuda").fuse_if_bn_backward_()
    x = PackedSpikes.from_bool(torch.rand(4, 2, 3, 16, 16, device="cuda") < .2)
    assert type(m.stem(x)[0]._carrier.grad_fn).__name__ == "_FusedIFBNBackward"
    seen = []
    m.stem.bn.register_forward_hook(lambda *args: seen.append(True))
    assert type(m.stem(x)[0]._carrier.grad_fn).__name__ != "_FusedIFBNBackward"
    assert seen == [True]
    u = torch.randn(4, 1, 8, 16, 16, device="cuda", requires_grad=True)
    bn = nn.BatchNorm2d(8, device="cuda")
    assert not _if_bn.eligible(u, bn, PackedPLIFCell())
    assert not _if_bn.eligible(u[:3], bn, PackedIFCell())
    assert not _if_bn.eligible(u, bn.eval(), PackedIFCell())


@cuda
def test_if_bn_native_guards():
    ext = pytest.importorskip("snngrow_backend")
    x = torch.randn(4, 1, 8, 16, 16, device="cuda")
    bits = torch.zeros(x.numel() // 8 + 1, dtype=torch.uint8, device="cuda")
    vec = x.new_ones(8)
    for current, data, scale in [(x[:2], bits[:-1], vec), (x, bits, vec),
                                 (x, bits[1:], vec), (x, bits[:-1], vec.half())]:
        with pytest.raises(RuntimeError):
            ext.if_bn_backward_cuda(current, x, data, x, vec, vec, scale, 1., 0., 4., False)
