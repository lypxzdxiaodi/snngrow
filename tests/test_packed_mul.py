# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import PackedSpikes, packed_mul, packed_sigmoid
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape,factor_shape", [
    ((), ()), ((), (2, 3)), ((0, 5), ()), ((3, 0, 1), (1, 0, 7)),
    ((5, 7), (5, 7)), ((3, 5, 17), ()), ((2, 7, 5), (1, 1, 1)),
    ((2, 1, 3, 5), (4, 1, 5)), ((1, 3, 11, 13), (23, 3, 1, 1)),
])
def test_broadcast_gradients(device, dtype, shape, factor_shape):
    rng = torch.Generator(device=device).manual_seed(2026)

    def param(size):
        # Strided multiplier and upstream gradients. Integer values keep
        # gradient reductions independent of the floating-point sum order.
        data = torch.randint(-3, 4, (*size, 2), generator=rng, device=device, dtype=dtype)
        return data[..., 1].requires_grad_()

    v, scale = param(shape), param(factor_shape)
    spikes = packed_sigmoid(v)
    backend = "cuda" if device == "cuda" else "reference"
    actual = packed_mul(spikes, scale, backend=backend)
    expected = Sigmoid()(v) * scale
    torch.testing.assert_close(actual, expected)
    grad = param(actual.shape).detach()
    torch.testing.assert_close(torch.autograd.grad(actual, (v, scale), grad),
                               torch.autograd.grad(expected, (v, scale), grad))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("value", [-1.5, 0, 7])
def test_numeric_operators_without_unpack(device, value, monkeypatch):
    v = torch.arange(-17., 18., device=device, requires_grad=True)
    spikes = packed_sigmoid(v)
    scale = torch.tensor(float(value), device=device, requires_grad=True)
    edge = Sigmoid()(v)
    monkeypatch.setattr(PackedSpikes, "unpack", lambda self: pytest.fail("unexpected unpack"))
    actual = spikes * value + value * spikes + spikes * scale + scale * spikes
    expected = edge * value + value * edge + edge * scale + scale * edge
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (v, scale)),
                               torch.autograd.grad(expected.sum(), (v, scale)))


@pytest.mark.parametrize("device", devices)
def test_trainable_factor_saves_only_spike_payload(device):
    x = (torch.arange(257, device=device) % 3 == 2)
    p = PackedSpikes.from_bool(x)
    scale = torch.linspace(-1., 1., 257, device=device).requires_grad_()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        actual = scale * p
    assert len(saved) == 1 and saved[0].dtype == torch.uint8 and saved[0].numel() == 33
    torch.testing.assert_close(actual, x * scale)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), scale)[0], x.float())


def test_multiplier_validation_and_version():
    v = torch.ones(2, 3, requires_grad=True)
    p = packed_sigmoid(v)
    for invalid in (True, 1j, p, v.half(), v.bool(), v.long()):
        with pytest.raises(TypeError):
            packed_mul(p, invalid)
    with pytest.raises(RuntimeError):
        packed_mul(p, torch.ones(2, 4))
    with pytest.raises(RuntimeError):
        packed_mul(p, 3., backend="cuda")
    with pytest.raises(ValueError):
        packed_mul(p, 3., backend="other")
    factor = torch.ones(3)
    output = p * factor
    factor.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        output.sum().backward()


@cuda
@pytest.mark.parametrize("offset", [0, 1, 4])
def test_mul_four_lanes(offset):
    x = torch.rand((8, 32, 32, 32), device="cuda") < .5
    spikes = PackedSpikes.from_bool(x)
    w = torch.randn(x.numel() + offset, device="cuda")[offset:].view_as(x)
    for factor in [2.5, w, w.mean(), w[0, :, 0, 0].contiguous().view(32, 1, 1)]:
        torch.testing.assert_close(spikes * factor, x * factor, atol=0., rtol=0.)


@cuda
@pytest.mark.parametrize("shape,multiplier", [
    ((4, 8, 16, 16), (8, 1, 1)), ((3, 7, 5, 17), (1, 7, 1, 1)),
    ((3, 7, 5, 17), (7, 1, 17)), ((4, 5, 7, 9), (5, 7, 1)),
    ((8, 3, 13, 14), (1, 1, 3, 1, 1)), ((8, 3, 13, 14), (14,)),
])
def test_compact_broadcast(shape, multiplier):
    x = torch.rand(*shape, device="cuda") < .25
    p = PackedSpikes.from_bool(x)
    w = torch.randn(*multiplier, device="cuda", requires_grad=True)
    y = p * w
    torch.testing.assert_close(y, x * w)
    y.sum().backward()
    torch.testing.assert_close(w.grad, torch.autograd.grad((x * w).sum(), w)[0])


@cuda
def test_cuda_mul_stream_and_raw_validation():
    ext = cuda_extension()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = torch.zeros(2, dtype=torch.uint8, device="cuda")
        scale = torch.ones(3, 5, device="cuda")

        def run():
            return (ext.packed_scale_cuda(data, -1., (3, 5), False),
                    ext.packed_mul_cuda(data, scale, (3, 5), False),
                    ext.packed_mul_cuda(data, scale, (3, 5), True))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            a, b, total = run()
        data.fill_(255)  # One unused high bit must not affect the sum.
        scale.fill_(2)
        graph.replay()
        torch.testing.assert_close(a, torch.full_like(scale, -1))
        torch.testing.assert_close(b, scale)
        torch.testing.assert_close(total, scale.sum())
        for invalid in (data.float(), data[:1], data.cpu()):
            with pytest.raises(RuntimeError):
                ext.packed_mul_cuda(invalid, scale, (3, 5), False)
        with pytest.raises(RuntimeError):
            ext.packed_mul_cuda(data, scale[0], (3, 5), True)
        with pytest.raises(ValueError):
            packed_mul(PackedSpikes.from_bool(scale > 0), scale.cpu())
