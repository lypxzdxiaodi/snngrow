# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (PackedSpikes, packed_sigmoid, PackedResidual,
                                  PackedDropout, packed_residual)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                          reason="requires native CUDA")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["ADD", "AND", "IAND", "OR"])
@pytest.mark.parametrize("shape", [(), (3, 0, 4), (15, 37)])
def test_residual(device, mode, shape, monkeypatch):
    torch.manual_seed(25)
    x, y = (torch.randn(shape, device=device, requires_grad=True) for _ in range(2))
    a, b = packed_sigmoid(x), packed_sigmoid(y)
    p, q = Sigmoid()(x), Sigmoid()(y)
    monkeypatch.setattr(PackedSpikes, "unpack", lambda *_: pytest.fail("dense spike temporary"))
    h = PackedResidual(mode)(a, b)
    if mode != "ADD":
        assert h.storage_nbytes == (x.numel() + 7) // 8
        h = h * 1.0
    ref = {"ADD": p + q, "AND": p * q, "IAND": p * (1-q), "OR": p + q - p*q}[mode]
    torch.testing.assert_close(h, ref)
    g = torch.randn_like(h)
    torch.testing.assert_close(torch.autograd.grad(h, (x, y), g), torch.autograd.grad(ref, (x, y), g))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("p", [0., .25, 1.])
@pytest.mark.parametrize("inverted", [False, True])
def test_dropout_temporal(device, p, inverted):
    x = torch.ones((13, 513), requires_grad=True, device=device)
    s = packed_sigmoid(x)
    layer = PackedDropout(p, locked=True, inverted=inverted)
    data = lambda a: a if inverted else a * 1.
    torch.manual_seed(443)
    first, same = data(layer(s)), data(layer(s))
    torch.testing.assert_close(first, same)
    if 0 < p < 1:
        assert abs(float((first != 0).float().mean()) - (1-p)) < .04
    mask = first != 0
    scale = (1/(1-p) if p < 1 else 0.) if inverted else 1.
    expected = Sigmoid()(x) * mask * scale
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(torch.autograd.grad(first.sum(), x),
                               torch.autograd.grad(expected.sum(), x))
    layer.reset()
    changed = data(layer(s))
    if 0 < p < 1:
        assert not torch.equal(first, changed)
    layer.reset()
    torch.manual_seed(443)
    torch.testing.assert_close(first, data(layer(s)))
    layer.eval()
    torch.testing.assert_close(data(layer(s)), torch.ones_like(x))


@pytest.mark.parametrize("device", devices)
def test_edges_validation_and_two_spikes(device):
    a = PackedSpikes.from_bool(torch.ones(9, dtype=torch.bool, device=device))
    b = PackedSpikes.from_bool(torch.ones(10, dtype=torch.bool, device=device))
    assert (packed_residual(a, a) == 2).all()
    for mode in ("ADD", "AND"):
        with pytest.raises(ValueError):
            packed_residual(a, b, mode)
    with pytest.raises(ValueError):
        packed_residual(a, a, "xor")
    with pytest.raises(ValueError):
        PackedDropout(1.1)
    with pytest.raises(ValueError):
        PackedDropout()(a, mask=b)
    with pytest.raises(TypeError):
        PackedDropout()(a, mask=packed_sigmoid(torch.ones(9, device=device, requires_grad=True)))
    c = PackedSpikes.from_bool(torch.zeros(0, dtype=torch.bool, device=device))
    assert PackedDropout()(c).numel == 0


@cuda
def test_rng_graph_tail_and_advance():
    ext = cuda_extension()
    with torch.cuda.stream(torch.cuda.Stream()):
        p = PackedSpikes.from_bool(torch.ones(32771, device="cuda", dtype=torch.bool))
        layer = PackedDropout(.3)
        layer(p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = layer(p)
            z = packed_residual(y, p)
        graph.replay()
        first = y.payload
        graph.replay()
        assert not torch.equal(first, y.payload)
        assert not (int(y.payload[-1]) & ~7)
        torch.testing.assert_close(z, y.unpack().float() + 1.)
        for n in (-1, 1):
            with pytest.raises(RuntimeError):
                ext.dropout_mask_cuda(p.payload, n, .25)
        with pytest.raises(RuntimeError):
            ext.dropout_mask_cuda(p.payload, p.numel, -1.)
        with pytest.raises(RuntimeError):
            ext.residual_add_cuda(p.payload.float(), p.payload, p.numel)
