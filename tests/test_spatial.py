# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (
    PackedAdaptiveAvgPool2d, PackedAdaptiveMaxPool2d, PackedResidualMany, PackedSpikes,
    packed_adaptive_avg_pool2d, packed_adaptive_max_pool2d, packed_residual_many, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "packed_logic_cuda"),
    reason="requires spatial CUDA extension")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("maximum", [False, True])
@pytest.mark.parametrize("shape,size,pattern,dtype", [
    ((3, 2, 5, 7, 9), (4, 5), "mixed", torch.float32),
    ((3, 5, 7), (8, 3), "zero", torch.float64),
    ((3, 1, 3, 4, 5), (7, 9), "one", torch.float32),
    ((1, 2, 33, 65), 1, "last", torch.float64),
    ((2, 5, 7, 19), (None, 4), "mixed", torch.float64),
    ((2, 3, 4, 35), (5, None), "mixed", torch.float32),
    ((0, 2, 7, 5), 3, "mixed", torch.float32),
])
def test_adaptive(device, maximum, shape, size, pattern, dtype):
    backend = "cuda" if device == "cuda" else "reference"
    rng = torch.Generator(device=device).manual_seed(327)
    x = torch.randn(*shape, 2, device=device, generator=rng, dtype=dtype)[..., 0]
    if pattern != "mixed":
        x.fill_(0 if pattern == "one" else -1)
        if pattern == "last":
            x[..., -1, -1] = 1
    x.requires_grad_()
    # The FP64 surrogate is reference-only. Force the spatial kernel below.
    spikes = packed_sigmoid(x, backend=backend if dtype == torch.float32 else "reference")
    dense = Sigmoid()(x).reshape(math.prod(shape[:-3]), *shape[-3:])
    reference = F.adaptive_max_pool2d if maximum else F.adaptive_avg_pool2d
    ref = reference(dense, size)
    ref = ref.reshape(*shape[:-2], *ref.shape[-2:])
    layer = (PackedAdaptiveMaxPool2d if maximum else PackedAdaptiveAvgPool2d)(size, backend=backend)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        result = layer(spikes)
    if maximum:
        assert len(saved) == 1 and saved[0].dtype == torch.uint8
        assert saved[0].numel() == spikes.storage_nbytes and result.shape == tuple(ref.shape)
        torch.testing.assert_close(result.payload.cpu(), PackedSpikes.from_bool(ref.cpu().bool()).payload)
        result = result._carrier
    else:
        assert not saved
        torch.testing.assert_close(result, ref)
    g = torch.randn(*ref.shape, 2, device=device, generator=rng, dtype=dtype)[..., 1]
    torch.testing.assert_close(torch.autograd.grad(result, x, g), torch.autograd.grad(ref, x, g))
    with torch.no_grad():
        assert not layer(spikes).requires_grad


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["AND", "OR", "XOR"])
@pytest.mark.parametrize("count", [2, 3, 8, 9, 17])
def test_many_vjp(device, mode, count):
    # The first 256 positions enumerate all binary patterns of eight inputs.
    pos = torch.arange(259, device=device)
    xs = [(((pos >> (i % 8)) & 1).double() - .5).requires_grad_(i % 3 != 1)
          for i in range(count)]
    backend = "cuda" if device == "cuda" else "reference"
    terms = [packed_sigmoid(x, backend="reference") for x in xs]
    out = PackedResidualMany(mode, backend=backend)(terms)
    ref = torch.stack([Sigmoid()(x) for x in xs])
    if mode == "AND":
        ref = ref.prod(0)
    elif mode == "OR":
        ref = 1. - (1. - ref).prod(0)
    else:
        ref = (1. - (1. - 2. * ref).prod(0)) / 2.
    torch.testing.assert_close(out.payload.cpu(), PackedSpikes.from_bool(ref.cpu().bool()).payload)
    dy = torch.arange(518, device=device, dtype=torch.float64)[::2] / 512
    params = [x for x in xs if x.requires_grad]
    torch.testing.assert_close(torch.autograd.grad(out._carrier, params, dy),
                               torch.autograd.grad(ref, params, dy))


@pytest.mark.parametrize("device", devices)
def test_aliased_branch_and_no_unpack(device, monkeypatch):
    monkeypatch.setattr(PackedSpikes, "unpack", lambda *_: pytest.fail("unexpected unpack"))
    x = torch.linspace(-1., 1., 105, device=device).view(3, 5, 7).requires_grad_()
    a = packed_sigmoid(x)
    b = packed_residual_many([a, a.detach(), a], "XOR")
    assert not packed_residual_many([a.detach()] * 3).requires_grad
    # XOR of three copies is the original spike. The two attached branches
    # each have derivative +1 and must both reach their common ancestor.
    torch.testing.assert_close(b.payload, a.payload)
    dense = Sigmoid()(x)
    torch.testing.assert_close(torch.autograd.grad(b._carrier.sum(), x),
                               torch.autograd.grad(2 * dense.sum(), x))


def test_spatial_validation():
    x = PackedSpikes.from_bool(torch.ones(1, 2, 3, dtype=torch.bool))
    for invalid in (None, (0, 1), (-1, 3), (1,), (1, 2, 3)):
        with pytest.raises(ValueError):
            packed_adaptive_avg_pool2d(x, invalid)
    with pytest.raises(NotImplementedError):
        packed_adaptive_max_pool2d(x, 1, True)
    with pytest.raises(ValueError):
        packed_residual_many([x])
    with pytest.raises(ValueError):
        packed_residual_many([x, x], "ADD")
    with pytest.raises(ValueError):
        packed_residual_many([x, x.flatten()])
    with pytest.raises(RuntimeError):
        packed_adaptive_avg_pool2d(x, 1, backend="cuda")
    with pytest.raises(RuntimeError):
        packed_residual_many([x, x], backend="cuda")


@cuda
def test_raw_stream_tail_and_validation():
    ext = cuda_extension()
    with torch.cuda.stream(torch.cuda.Stream()):
        # Deliberately dirty high bits, a one-byte storage offset, and a
        # noncontiguous payload. Valid input bits at positions 0 and 14.
        data = torch.tensor([0, 1, 192], device="cuda", dtype=torch.uint8)[1:]
        other = torch.stack((data, data), 1)[:, 0]
        shape, size = (1, 3, 5), (1, 1)
        avg = ext.packed_adaptive_pool2d_cuda(data, shape, size, False, False)
        torch.testing.assert_close(avg, torch.full_like(avg, 2 / 15))
        bits = ext.packed_logic_cuda([data, other], 15, 0)
        torch.testing.assert_close(bits, torch.tensor([1, 64], device="cuda", dtype=torch.uint8))
        grad = torch.ones(15, device="cuda")
        for invalid in (data.float(), data.cpu(), data[:1]):
            with pytest.raises(RuntimeError):
                ext.packed_adaptive_pool2d_cuda(invalid, shape, size, True, False)
            with pytest.raises(RuntimeError):
                ext.packed_logic_cuda([data, invalid], 15, 1)
        for needed in ((-1,), (2,), (0, 0)):
            with pytest.raises(RuntimeError):
                ext.packed_logic_dx_cuda([data, data], grad, 1, needed)
        with pytest.raises(RuntimeError):
            ext.packed_adaptive_pool2d_dx_cuda(None, grad, shape, size)


@cuda
@pytest.mark.skipif(not hasattr(torch, "compile"), reason="requires torch.compile")
def test_compiled_spatial_gradients():
    def model(x, y):
        a, b = packed_sigmoid(x), packed_sigmoid(y)
        z = packed_residual_many([a, b, a], "XOR")
        z = packed_adaptive_max_pool2d(z, (3, 4))
        return packed_adaptive_avg_pool2d(z, (4, 2))

    x = torch.randn(2, 1, 3, 5, 7, device="cuda", requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    ref = model(x, y)
    out = torch.compile(model, backend="aot_eager", fullgraph=True)(x, y)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), (x, y)),
                               torch.autograd.grad(ref.sum(), (x, y)))
