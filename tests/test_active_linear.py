# SPDX-License-Identifier: Apache-2.0
"""Layout-sensitive packed forward, cuBLAS dX and integrated training."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import PackedConv2d, PackedLinear, packed_sigmoid
from snngrow.experimental._backend import cuda_extension

CUDA = torch.cuda.is_available() and cuda_extension() is not None
cuda = pytest.mark.skipif(not CUDA, reason="requires built CUDA extension")


@cuda
@pytest.mark.parametrize("m,n,k", [
    (3, 32, 32), (127, 64, 512), (256, 512, 1024), (257, 32, 1056),
    (1, 64, 96), (8, 35, 128), (23, 96, 17), (32, 128, 64),
])
@pytest.mark.parametrize("rate", [0., .01, .1, .5, 1.])
def test_input_major(m, n, k, rate):
    ext = cuda_extension()
    rng = torch.Generator().manual_seed(210)
    x = torch.rand(m, k, generator=rng) < rate
    w = torch.randn(k, n, generator=rng) / 16
    data = ext.pack_cuda(x.cuda())
    actual = ext.packed_linear_cuda(data, w.cuda().t(), m)
    expected = x.double() @ w.double()
    torch.testing.assert_close(actual.cpu(), expected.float(), atol=3e-5, rtol=5e-5)


@cuda
@pytest.mark.parametrize("offset", ["weight", "bits", "neg"])
def test_input_major_alignment(offset):
    ext = cuda_extension()
    m, n, k = 1024, 128, 64
    x = torch.rand(m, k, device="cuda") < .2
    w = torch.randint(-4, 5, (k, n), device="cuda").float().t()
    data = ext.pack_cuda(x)
    if offset == "bits":
        data = torch.cat((data.new_zeros(1), data))[1:]
    if offset == "weight":
        w = torch.cat((w.new_zeros(1), w.t().flatten()))[1:].reshape(k, n).t()
    if offset == "neg":
        w = torch._neg_view(w)
    torch.testing.assert_close(ext.packed_linear_cuda(data, w, m),
                               F.linear(x.float(), w.resolve_neg()), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("wview", ["row", "transposed", "sliced", "expanded"])
@pytest.mark.parametrize("gview", ["row", "transposed", "sliced", "expanded"])
def test_cublas_views(wview, gview):
    def matrix(m, n, kind):
        x = torch.randint(-5, 6, (m + 2, n * 2), device="cuda").float()
        if kind == "row":
            return x[:m, :n]
        if kind == "transposed":
            return x.t().contiguous()[:n, :m].t()
        if kind == "expanded":
            return x[:1, :n].expand(m, n)
        return x[:m, ::2]
    g, w = matrix(11, 13, gview), matrix(13, 17, wview)
    y = cuda_extension().packed_linear_dx_cuda(g, w)
    torch.testing.assert_close(y, g @ w, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("shape", [(0, 5, 4, 4), (7, 3, 5, 11), (8, 32, 16, 16),
                                   (2, 3, 4, 5, 7)])
def test_pointwise_grad(shape):
    x = torch.randn(shape, device="cuda", requires_grad=True)
    conv = PackedConv2d(shape[-3], 11, 1, device="cuda", backend="cuda")
    with torch.no_grad():
        conv.weight.copy_(torch.randint_like(conv.weight, -8, 9) / 64)
    y = conv(packed_sigmoid(x))
    flat = Sigmoid()(x).reshape(-1, *shape[-3:])
    ref = F.conv2d(flat, conv.weight, conv.bias).reshape_as(y)
    torch.testing.assert_close(y, ref)
    grad = torch.randint_like(y.transpose(-1, -2), -8, 9).transpose(-1, -2) / 64
    inputs = (x, *conv.parameters())
    torch.testing.assert_close(torch.autograd.grad(y, inputs, grad),
                               torch.autograd.grad(ref, inputs, grad), rtol=2e-5, atol=2e-5)


@cuda
def test_cublas_pointwise_validation_and_graph():
    ext = cuda_extension()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        grad = torch.zeros(2, 7, 5, 3, device="cuda")
        w = torch.ones(7, 4, 1, 1, device="cuda")
        for a, b in [(grad.half(), w), (grad.cpu(), w), (grad, w[1:]),
                     (grad, w.expand(7, 4, 2, 2)), (grad, w[0])]:
            with pytest.raises(RuntimeError):
                ext.pointwise_dx_cuda(a, b)
        data = torch.zeros(32 * 4, device="cuda", dtype=torch.uint8)
        wt = torch.ones(32, 64, device="cuda").t()
        ext.pointwise_dx_cuda(grad, w)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dx = ext.pointwise_dx_cuda(grad, w)
            y = ext.packed_linear_cuda(data, wt, 32)
        grad.fill_(2)
        data.fill_(0x55)
        graph.replay()
        torch.testing.assert_close(dx, torch.full_like(dx, 14))
        torch.testing.assert_close(y, torch.full_like(y, 16))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_optimizer_updates_the_only_weight_copy(device):
    layer = PackedLinear(64, 32, device=device, input_major=True)
    dense = torch.nn.Linear(64, 32, device=device)
    layer.load_state_dict(dense.state_dict())
    assert layer.weight.stride() == (1, 32)
    assert set(layer.state_dict()) == {"weight", "bias"}
    opt = torch.optim.SGD([*layer.parameters(), *dense.parameters()], lr=.01)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        v = torch.randn(16, 64, device=device, requires_grad=True)
        y, expected = layer(packed_sigmoid(v)), dense(Sigmoid()(v.detach()))
        torch.testing.assert_close(y, expected)
        (y.square().mean() + expected.square().mean()).backward()
        for packed, ref in zip(layer.parameters(), dense.parameters()):
            torch.testing.assert_close(packed.grad, ref.grad)
        opt.step()
        torch.testing.assert_close(layer.weight, dense.weight)
