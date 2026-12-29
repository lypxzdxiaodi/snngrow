# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (
    PackedGlobalAvgPool2d, PackedGlobalSumPool2d, PackedMaxPool2d,
    PackedSigmoid, PackedSpikes, packed_global_avg_pool2d, packed_global_sum_pool2d,
)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape", [
    (11, 1, 1), (3, 2, 3, 5, 7), (0, 3, 1, 7), (1, 9, 1, 31),
    (3, 8, 4), (2, 3, 11), (5, 8, 16), (13, 3, 43), (2, 9, 33, 65),
])
def test_spatial_counts_and_fractions(device, shape, monkeypatch):
    backend = "cuda" if device == "cuda" else "reference"
    rng = torch.Generator(device=device).manual_seed(17)
    x = torch.rand((*shape, 2), device=device, generator=rng)[..., 1] < 0.35
    monkeypatch.setattr(PackedSpikes, "unpack", lambda self: pytest.fail("unexpected unpack"))
    counts = packed_global_sum_pool2d(x, backend=backend)
    rates = packed_global_avg_pool2d(PackedSpikes.from_bool(x), keepdim=False, backend=backend)
    torch.testing.assert_close(counts, x.float().sum((-2, -1), keepdim=True))
    torch.testing.assert_close(rates, x.float().mean((-2, -1)))
    assert counts.dtype == rates.dtype == torch.float32
    assert not counts.requires_grad and not rates.requires_grad


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("pool", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_spatial_surrogate_derivatives(device, pool, dtype):
    backend = "cuda" if device == "cuda" else "reference"
    shape = (2, 3, 2, 7, 11)
    v = torch.linspace(-1., 1., math.prod(shape), device=device,
                       dtype=dtype).reshape(shape).requires_grad_()
    spikes = PackedSigmoid()(v)
    expected = Sigmoid()(v)
    if pool:
        spikes = PackedMaxPool2d(2, backend=backend)(spikes)
        expected = F.max_pool2d(expected.flatten(0, 1), 2).reshape(spikes.shape)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        count = PackedGlobalSumPool2d(backend=backend)(spikes)
        rate = PackedGlobalAvgPool2d(False, backend=backend)(spikes)
    assert not saved
    for actual, ref in [(count, expected.sum((-2, -1), keepdim=True)),
                        (rate, expected.mean((-2, -1)))]:
        torch.testing.assert_close(actual, ref)
        grad = torch.arange(actual.numel(), dtype=dtype, device=device).reshape(actual.shape)
        torch.testing.assert_close(torch.autograd.grad(actual, v, grad, retain_graph=True),
                                   torch.autograd.grad(ref, v, grad, retain_graph=True))


def test_spatial_validation():
    x = torch.ones(1, 2, 3, dtype=torch.bool)
    for invalid in (x[0], x[:, :0], x[:, :, :0]):
        with pytest.raises(ValueError):
            packed_global_sum_pool2d(invalid)
    with pytest.raises(TypeError):
        packed_global_avg_pool2d(x.float())
    with pytest.raises(TypeError):
        packed_global_sum_pool2d(x, keepdim=1)
    with pytest.raises(ValueError):
        packed_global_sum_pool2d(x, backend="other")
    with pytest.raises(RuntimeError):
        packed_global_avg_pool2d(x, backend="cuda")


@cuda
def test_cuda_raw_counts_stream_and_boundaries():
    count = cuda_extension().packed_spatial_count_cuda
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        n, pixels = 7, 129
        # A one-byte offset, partial last word and nonzero unused tail bits.
        data = torch.zeros(1 + (n * pixels + 7) // 8, device="cuda", dtype=torch.uint8)[1:]
        count(data, n, pixels)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = count(data, n, pixels)
        data.fill_(255)
        graph.replay()
        torch.testing.assert_close(result, torch.full((n,), pixels, device="cuda", dtype=torch.int64))
        for invalid in (data.cpu(), data.float(), data[:-1], data[None]):
            with pytest.raises(RuntimeError):
                count(invalid, n, pixels)
        for bad in ((-1, pixels), (n, 0), (2**62, pixels)):
            with pytest.raises(RuntimeError):
                count(data, *bad)
