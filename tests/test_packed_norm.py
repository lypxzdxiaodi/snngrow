# SPDX-License-Identifier: Apache-2.0
"""Packed BatchNorm2d versus PyTorch with independent dense inputs."""
import pytest
import torch

from snngrow.experimental import PackedSpikes, packed_sigmoid
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.norm import PackedBatchNorm2d, packed_batch_norm2d


CUDA = torch.cuda.is_available() and hasattr(cuda_extension(), "packed_batch_norm2d_cuda")
cuda = pytest.mark.skipif(not CUDA, reason="requires packed batch norm CUDA kernels")
devices = ["cpu"] + (["cuda"] if CUDA else [])


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape", [(2, 4, 3, 7), (2, 3, 4, 8, 8), (3, 4, 1, 1),
                                   (2, 4, 16, 32), (4, 4, 16, 32), (4, 4, 32, 32),
                                   (8, 4, 32, 32), (16, 4, 32, 32)])
@pytest.mark.parametrize("affine,track,momentum", [
    (True, True, 0.1), (True, True, None), (False, True, 0.5),
    (True, False, 0.1), (False, False, 0.1),
])
def test_train_eval(device, shape, affine, track, momentum):
    options = dict(affine=affine, track_running_stats=track, momentum=momentum, device=device)
    reference = torch.nn.BatchNorm2d(4, **options)
    layer = PackedBatchNorm2d(4, **options, backend="cuda" if device == "cuda" else "reference")
    if affine:
        with torch.no_grad():
            reference.weight.copy_(torch.tensor([1., -.5, .75, .25]))
            reference.bias.copy_(torch.tensor([.125, -.25, .5, 1.]))
    layer.load_state_dict(reference.state_dict())
    assert layer.state_dict().keys() == reference.state_dict().keys()
    rng = torch.Generator().manual_seed(153)
    for training in (True, True, False):
        layer.train(training)
        reference.train(training)
        layer.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        voltage = torch.randn(shape, generator=rng).to(device)
        voltage[..., 0, :, :] = -1
        voltage[..., 1, :, :] = 1
        voltage.requires_grad_()
        dense = (voltage.detach() >= 0).float().requires_grad_()
        actual = layer(packed_sigmoid(voltage))
        expected = reference(dense.reshape(-1, *shape[-3:])).reshape(shape)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
        grad = torch.randn((*shape[:-2], shape[-1], shape[-2]), generator=rng).to(device)
        grad = grad.transpose(-2, -1)
        actual.backward(grad)
        expected.backward(grad)
        s = (voltage.detach() * 4).sigmoid()
        torch.testing.assert_close(voltage.grad, dense.grad * 4 * s * (1 - s),
                                   atol=2e-4, rtol=5e-5)
        if affine:
            torch.testing.assert_close(layer.weight.grad, reference.weight.grad,
                                       atol=5e-5, rtol=5e-5)
            torch.testing.assert_close(layer.bias.grad, reference.bias.grad,
                                       atol=5e-5, rtol=5e-5)
        if track:
            torch.testing.assert_close(layer.running_mean, reference.running_mean)
            torch.testing.assert_close(layer.running_var, reference.running_var)
            assert layer.num_batches_tracked.item() == reference.num_batches_tracked.item()


@pytest.mark.parametrize("device", devices)
def test_running_initialization_and_eval_snapshot(device, monkeypatch):
    layer = PackedBatchNorm2d(2, momentum=None, device=device)
    bits = torch.tensor([[[[True, False]], [[True, True]]]], device=device)
    spikes = PackedSpikes.from_bool(bits)

    def forbidden(*args):
        raise AssertionError("unpack called")

    monkeypatch.setattr(PackedSpikes, "unpack", forbidden)
    layer(spikes)
    torch.testing.assert_close(layer.running_mean, torch.tensor([.5, 1.], device=device))
    torch.testing.assert_close(layer.running_var, torch.tensor([.5, 0.], device=device))
    layer.eval()
    saved = layer(spikes)
    layer.train()
    layer(~spikes)
    saved.sum().backward()
    torch.testing.assert_close(layer.weight.grad, torch.zeros_like(layer.weight))
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 2))
    torch.testing.assert_close(layer.running_mean, torch.tensor([.5, .5], device=device))


@pytest.mark.parametrize("device", devices)
def test_empty_and_singleton(device):
    layer = PackedBatchNorm2d(3, device=device)
    v = torch.empty((0, 3, 5, 7), device=device, requires_grad=True)
    y = layer(packed_sigmoid(v))
    assert y.shape == v.shape
    y.sum().backward()
    assert v.grad.shape == v.shape
    torch.testing.assert_close(layer.weight.grad, torch.zeros_like(layer.weight))
    torch.testing.assert_close(layer.running_var, torch.ones_like(layer.running_var))
    singleton = torch.ones(1, 3, 1, 1, device=device, dtype=torch.bool)
    with pytest.raises(ValueError, match="more than one"):
        layer(singleton)
    layer.eval()
    torch.testing.assert_close(layer(singleton), singleton.float() / (1 + layer.eps) ** .5)


def test_reference_gradcheck_and_optional_affine():
    x = torch.rand(2, 3, 3, 5) < .45
    w = torch.randn(3, dtype=torch.double, requires_grad=True)
    b = torch.randn(3, dtype=torch.double, requires_grad=True)

    def apply(weight, bias):
        return packed_batch_norm2d(x, weight=weight, bias=bias, training=True,
                                   backend="reference")

    assert torch.autograd.gradcheck(apply, (w, b))
    for weight, bias in ((w, None), (None, b)):
        expected = torch.nn.functional.batch_norm(x.double(), None, None, weight, bias, True)
        torch.testing.assert_close(apply(weight, bias), expected)


def test_reject_invalid_arguments():
    layer = PackedBatchNorm2d(3)
    x = torch.ones(2, 3, 4, 5, dtype=torch.bool)
    with pytest.raises(TypeError):
        layer(x.float())
    for bad in (x[0], x[:, :2]):
        with pytest.raises(ValueError):
            layer(bad)
    with pytest.raises(ValueError, match="running"):
        packed_batch_norm2d(x)
    with pytest.raises(ValueError, match="eps"):
        packed_batch_norm2d(x, training=True, eps=-1)
    with pytest.raises(ValueError, match="backend"):
        packed_batch_norm2d(x, training=True, backend="unknown")
    with pytest.raises(RuntimeError, match="cuda"):
        packed_batch_norm2d(x, training=True, backend="cuda")
    with pytest.raises(ValueError, match="gradients"):
        packed_batch_norm2d(x, torch.ones(3, requires_grad=True), torch.ones(3))


@cuda
def test_cuda_tail_and_guards():
    ext = cuda_extension()
    shape = (2, 3, 3, 5)
    # Deliberately unaligned payload and nonzero high padding bits.
    data = torch.full((13,), 255, dtype=torch.uint8, device="cuda")[1:]
    op = ext.packed_batch_norm2d_cuda
    out, mean, inv, var = op(data, shape, None, None, None, None, True, 0.)
    torch.testing.assert_close(mean, torch.ones_like(mean))
    for t in (out, inv, var):
        torch.testing.assert_close(t, torch.zeros_like(t))
    for bad in (data[:-1], data.cpu(), data.int(), data[None]):
        with pytest.raises(RuntimeError):
            op(bad, shape, None, None, None, None, True, 1e-5)
    with pytest.raises(RuntimeError):
        op(data, shape, None, None, torch.ones(3), None, True, 1e-5)


@cuda
def test_cuda_graph_and_device():
    device = 1 if torch.cuda.device_count() > 1 else 0
    current = torch.cuda.current_device()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        ext = cuda_extension()
        shape = (4, 3, 8, 8)
        data = torch.zeros(96, dtype=torch.uint8, device=stream.device)
        grad = torch.ones(shape, device=stream.device)

        def run():
            out, mean, inv, var = ext.packed_batch_norm2d_cuda(
                data, shape, None, None, None, None, True, 1e-5)
            dx, dw, db = ext.packed_batch_norm2d_backward_cuda(
                data, grad, mean, inv, None, True, True)
            return out, mean, dx, dw, db

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, mean, dx, dw, db = run()
        data.fill_(85)
        graph.replay()
        torch.testing.assert_close(mean, torch.full_like(mean, .5))
        torch.testing.assert_close(y[..., ::2], torch.full_like(y[..., ::2], .5 / .25001 ** .5))
        torch.testing.assert_close(dx, torch.zeros_like(dx))
        torch.testing.assert_close(dw, torch.zeros_like(dw))
        torch.testing.assert_close(db, torch.full_like(db, 256))
    stream.synchronize()
    result, *_ = run()
    torch.testing.assert_close(result, y)
    assert torch.cuda.current_device() == current
