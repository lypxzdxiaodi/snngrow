# SPDX-License-Identifier: Apache-2.0
"""Density boundaries, graph replay and legacy numeric compatibility."""
import pytest
import torch
from snngrow.base import SpikeTensor
from snngrow.experimental import PackedSpikes, packed_linear, packed_sigmoid
from snngrow.experimental._backend import cuda_extension

CUDA = torch.cuda.is_available() and cuda_extension() is not None
native = pytest.mark.skipif(not CUDA, reason="requires CUDA extension")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
@pytest.mark.parametrize("kind", ["scalar", "integer", "tensor", "double", "half", "spike"])
def test_legacy_scale(device, kind, monkeypatch):
    v = torch.tensor([[-1., 1., -2.], [2., -2., 1.]], device=device, requires_grad=True)
    s = SpikeTensor.from_dense(v)
    f = (v >= 0).float().requires_grad_()
    if kind in ("scalar", "integer", "tensor", "spike"):
        def reject(*args, **kwargs):
            pytest.fail("legacy FP32 scale should not materialize the spike tensor")
        monkeypatch.setattr(SpikeTensor, "to_dense", reject)
    if kind in ("scalar", "integer"):
        z = ref = -2 if kind == "integer" else 1.5
    elif kind == "spike":
        z = SpikeTensor.from_dense(-v.detach())
        ref = (-v >= 0).float()
    else:
        dtype = {"tensor": torch.float32, "double": torch.float64, "half": torch.float16}[kind]
        z = torch.tensor([1., -3., .5], dtype=dtype, device=device, requires_grad=True)
        ref = z.detach().clone().requires_grad_()
    y, expected = s * z + z * s, f * ref + ref * f
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(v.grad, f.grad)
    if isinstance(ref, torch.Tensor) and ref.requires_grad:
        torch.testing.assert_close(z.grad, ref.grad)


@native
@pytest.mark.parametrize("k", [256, 288, 512, 1024, 1056, 2048, 3072])
def test_auto_input_major_boundaries(k):
    # Same first row in both groups, neighbours cross the decision by one bit.
    gen = torch.Generator().manual_seed(k)
    x = torch.zeros(8, k, dtype=torch.bool)
    perm = torch.randperm(k, generator=gen)
    x[:2, perm[:k // 8]] = True
    x[4:6] = x[:2]
    x[7, 0] = True
    w = torch.randn(k, 96, generator=gen) / 16
    y = packed_linear(PackedSpikes.from_bool(x.cuda()), w.cuda().t(), backend="cuda")
    torch.testing.assert_close(y[0], y[4], rtol=0, atol=0)
    torch.testing.assert_close(y.cpu(), (x.double() @ w.double()).float(), atol=2e-5, rtol=2e-5)


@native
def test_vector_threshold_and_mixed_tiles():
    # 8 rows x 2048, cross 12.5% without changing row 0.
    gen = torch.Generator().manual_seed(101)
    x = torch.zeros(128, 2048, dtype=torch.bool)
    x[:8].view(-1)[torch.randperm(8 * 2048, generator=gen)[:2048]] = True
    x[8:16] = x[:8]
    x[15, (~x[15]).nonzero()[0]] = True
    x[16:24] = True
    w = torch.randn(2048, 1024, generator=gen) / 32
    y = packed_linear(PackedSpikes.from_bool(x.cuda()), w.cuda().t(), backend="cuda")
    torch.testing.assert_close(y[:7], y[8:15], rtol=0, atol=0)
    torch.testing.assert_close(y.cpu(), (x.double() @ w.double()).float(), atol=3e-5, rtol=2e-5)


@native
@pytest.mark.parametrize("input_major", [False, True])
def test_adaptive_graph(input_major):
    ext = cuda_extension()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        w = torch.randint(-4, 5, (128, 2048), device="cuda").float() / 32
        if input_major:
            w = w.t().contiguous().t()
        x = torch.zeros(32, 2048, device="cuda", dtype=torch.bool)
        b = ext.pack_cuda(x)
        ext.packed_linear_cuda(b, w, 32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = ext.packed_linear_cuda(b, w, 32)
        for words in (0, 1, 16, 17, 32, 3):
            x.zero_()
            x[:, :32*words] = True
            x[4:8, 1024::64] = True
            x[8:12] = True
            b.copy_(ext.pack_cuda(x))
            graph.replay()
            torch.testing.assert_close(result, x.float() @ w.t(), rtol=0, atol=0)


@native
@pytest.mark.parametrize("input_major", [False, True])
@pytest.mark.parametrize("rate", [0., .001, .01, .03125, .1, .5, 1.])
def test_auto_backward(rate, input_major):
    torch.manual_seed(103)
    v = (rate - torch.rand(2, 16, 1024, device="cuda")).requires_grad_()
    w = torch.randint(-4, 5, (128, 1024), device="cuda").float() / 32
    if input_major:
        w = w.t().contiguous().t()
    w.requires_grad_()
    y = packed_linear(packed_sigmoid(v), w, backend="cuda")
    grad = torch.randint_like(y, -5, 6) / 32
    dv, dw = torch.autograd.grad(y, (v, w), grad)
    x = (v >= 0).float()
    torch.testing.assert_close(y, x @ w.t())
    torch.testing.assert_close(dw, grad.flatten(0, 1).t() @ x.flatten(0, 1))
    prob = (4 * v).sigmoid()
    torch.testing.assert_close(dv, (grad @ w) * (4 * prob * (1 - prob)),
                               atol=2e-6, rtol=2e-5)


@native
def test_adaptive_probe():
    """Reach both decisions of each kernel with Compute Sanitizer."""
    ext = cuda_extension()
    for m, k, n in [(16, 1024, 64), (128, 256, 1024)]:
        x = torch.zeros(m, k, dtype=torch.bool, device="cuda")
        x[::16, 32::256] = True
        x[8:16] = True
        w = torch.ones(n, k, device="cuda")
        b = ext.pack_cuda(x)
        for matrix in (w, w.t().contiguous().t()):
            y = ext.packed_linear_cuda(b, matrix, m)
            torch.testing.assert_close(y.cpu(), x.cpu().float() @ w.cpu().t())
    for width in (32, 64):
        shape = (1, 33, 16, width)
        x = torch.zeros(shape, dtype=torch.bool, device="cuda")
        x[..., ::3, ::31] = True
        w = torch.ones(128, 33, 3, 3, device="cuda")
        args = (shape, (1, 1), (1, 1), (1, 1), 1)
        b = ext.pack_cuda(x)
        y = ext.packed_conv2d_cuda(b, w, *args)
        # Use the CPU oracle to keep cuDNN out of the sanitizer process.
        xf = x.cpu().float()
        torch.testing.assert_close(y.cpu(), torch.nn.functional.conv2d(xf, w.cpu(), padding=1))
        dw = ext.packed_conv2d_dw_cuda(b, y, shape, (3, 3), *args[1:])
        expected = torch.nn.grad.conv2d_weight(xf, w.shape, y.cpu(), padding=1)
        torch.testing.assert_close(dw.cpu(), expected)
        p = PackedSpikes.from_bool(x)
        torch.testing.assert_close(p * 0.75, x * 0.75)
        dense = torch.randn_like(x, dtype=torch.float32)
        torch.testing.assert_close(p * dense, x * dense)
        scale = torch.tensor(1., device="cuda", requires_grad=True)
        (scale * p).sum().backward()
        torch.testing.assert_close(scale.grad, x.float().sum())
        for size in [(1, 33, 1, 1), (16, 1), (33, 1, width)]:
            factor = torch.randn(*size, device="cuda")
            torch.testing.assert_close(p * factor, x * factor)
