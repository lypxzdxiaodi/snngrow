# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (
    PackedMaxPool2d, PackedSigmoid, PackedSpikes, packed_linear, packed_max_pool2d,
)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape,kernel,stride,padding,pattern", [
    ((3, 5, 7), 2, None, 0, "mixed"),
    ((2, 3, 5, 7), (2, 3), (1, 2), (1, 1), "zeros"),
    ((1, 2, 3, 7, 5), 3, 1, 1, "ones"),
    ((3, 2, 1, 5, 7), (3, 2), (2, 1), (1, 0), "mixed"),
    ((3, 1, 4, 11), (1, 2), (2, 4), (0, 1), "mixed"),
    ((1, 1, 1, 1), 2, 1, 1, "zeros"),
    ((0, 2, 3, 5), 2, 1, 0, "mixed"),
    ((3, 3, 21, 23), 3, 1, 1, "mixed"),
])
def test_pool_values_tail_and_first_max(device, shape, kernel, stride, padding, pattern):
    backend = "cuda" if device == "cuda" else "reference"
    rng = torch.Generator(device=device).manual_seed(64)
    v = torch.randint(-2, 2, (*shape, 2), generator=rng, device=device).float()[..., 0]
    if pattern != "mixed":
        v.fill_(-1 if pattern == "zeros" else 0)
    v.requires_grad_()
    spikes = PackedSigmoid(backend=backend)(v)
    layer = PackedMaxPool2d(kernel, stride, padding, backend=backend)
    pooled = layer(spikes)
    ref = Sigmoid(spike_out=False)(v).reshape(math.prod(shape[:-3]), *shape[-3:])
    expected = F.max_pool2d(ref, kernel, stride, padding)
    expected = expected.reshape(*shape[:-2], *expected.shape[-2:])
    assert pooled.shape == tuple(expected.shape)
    assert pooled.storage_nbytes == (expected.numel() + 7) // 8
    # CPU packing checks the canonical tail independently of CUDA unpack.
    torch.testing.assert_close(pooled.payload.cpu(), PackedSpikes.from_bool(expected.cpu().bool()).payload)
    dy = torch.randint(-3, 4, (*expected.shape, 2), generator=rng, device=device).float()[..., 0]
    torch.testing.assert_close(torch.autograd.grad(pooled._carrier, v, dy),
                               torch.autograd.grad(expected, v, dy))


@pytest.mark.parametrize("device", devices)
def test_pool_training_without_unpack(device, monkeypatch):
    backend = "cuda" if device == "cuda" else "reference"
    v = torch.linspace(-1., 1., 70, device=device).reshape(2, 1, 5, 7).requires_grad_()
    w = torch.ones(3, 6, device=device, requires_grad=True)
    spikes = PackedSigmoid(backend=backend)(v)
    monkeypatch.setattr(PackedSpikes, "unpack", lambda self: pytest.fail("unexpected unpack"))
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        pooled = packed_max_pool2d(spikes, 2, backend=backend)
    assert len(saved) == 1 and saved[0].dtype == torch.uint8
    assert saved[0].numel() == spikes.storage_nbytes
    actual = packed_linear(pooled.flatten(1), w, backend=backend)
    expected = F.linear(F.max_pool2d(Sigmoid()(v), 2).flatten(1), w)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (v, w)),
                               torch.autograd.grad(expected.sum(), (v, w)))
    assert not packed_max_pool2d(spikes.detach(), 2).requires_grad
    with torch.no_grad():
        assert not packed_max_pool2d(spikes, 2).requires_grad


def test_pool_rejects_unsupported_options():
    x = torch.ones(1, 2, 3, dtype=torch.bool)
    for option in [dict(dilation=2), dict(ceil_mode=True), dict(return_indices=True)]:
        with pytest.raises(NotImplementedError):
            PackedMaxPool2d(2, **option)
        with pytest.raises(NotImplementedError):
            packed_max_pool2d(x, 2, **option)
    for option in [dict(stride=0), dict(padding=2), dict(padding=-1), dict(backend="other")]:
        with pytest.raises(ValueError):
            packed_max_pool2d(x, 2, **option)
    with pytest.raises(ValueError):
        packed_max_pool2d(x, 4)
    with pytest.raises(ValueError):
        packed_max_pool2d(x[0], 1)
    with pytest.raises(TypeError):
        packed_max_pool2d(x.float(), 1)
    with pytest.raises(RuntimeError):
        packed_max_pool2d(x, 1, backend="cuda")


@cuda
def test_pool_cuda_stream_and_validation():
    ext = cuda_extension()
    params = (1, 1, 2, 4), (2, 2), (2, 2), (0, 0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        data = torch.zeros(1, dtype=torch.uint8, device="cuda")
        grad = torch.ones(1, 1, 1, 2, dtype=torch.float64, device="cuda")

        def run():
            return (ext.packed_max_pool2d_cuda(data, *params),
                    ext.packed_max_pool2d_dx_cuda(data, grad, *params))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output, dx = run()
        data.fill_(0b10000000)
        graph.replay()
        torch.testing.assert_close(output, torch.ones_like(data) * 2)
        # Window one is all zeros. The second has its only one at the end.
        expected = torch.zeros_like(dx)
        expected[0, 0, 0, 0] = expected[0, 0, 1, 3] = 1.
        torch.testing.assert_close(dx, expected)
        for invalid in (data.cpu(), data.float(), data[:0]):
            with pytest.raises(RuntimeError):
                ext.packed_max_pool2d_cuda(invalid, *params)
        with pytest.raises(RuntimeError):
            ext.packed_max_pool2d_dx_cuda(data, grad[..., :1], *params)
