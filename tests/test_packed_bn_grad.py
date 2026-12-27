# SPDX-License-Identifier: Apache-2.0
"""Native temporal BN gradient epilogue, including private-buffer safety."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


def inputs(shape, layout="contiguous", device="cuda"):
    generator = torch.Generator(device=device).manual_seed(321)

    def sample(dims):
        if layout == "offset":
            return torch.randn((*dims[:-1], dims[-1] + 1), device=device,
                               generator=generator).flatten()[1:1 + dims.numel()].view(dims)
        if layout == "transpose":
            return torch.randn((*dims[:-2], dims[-1], dims[-2]), device=device,
                               generator=generator).transpose(-1, -2)
        x = torch.randn(dims, device=device, generator=generator)
        return torch._neg_view(x) if layout == "negative" else x

    current = sample(torch.Size(shape))
    dy = sample(torch.Size(shape))
    if layout == "broadcast":
        dy = dy[:1, :1, :, :1, :1].expand_as(current)
    return dy, current


def arguments(dy, current, training):
    axes = (0, 1, 3, 4)
    channels = current.size(2)
    gamma = torch.linspace(-1., 1., channels, device=dy.device)
    if training:
        variance, mean = torch.var_mean(current, dim=axes, unbiased=False)
    else:
        mean = torch.linspace(.3, -.7, channels, device=dy.device)
        variance = torch.linspace(.1, 2., channels, device=dy.device)
    invstd = (variance + 1e-5).rsqrt()
    args = (dy, current, gamma * invstd, mean, invstd,
            (dy * current).sum(axes), dy.sum(axes), training)
    return args, gamma, variance


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("shape,layout", [
    ((4, 2, 16, 16, 16), "contiguous"),
    ((3, 2, 7, 5, 7), "contiguous"),
    ((2, 3, 5, 7, 8), "offset"),
    ((2, 2, 4, 5, 9), "transpose"),
    ((3, 1, 2, 1, 1), "broadcast"),
    ((2, 2, 5, 3, 4), "negative"),
])
def test_matches_batch_norm(ext, training, shape, layout):
    dy, current = inputs(shape, layout)
    args, gamma, variance = arguments(dy, current, training)
    before = dy.clone()
    dx, dgamma = ext.packed_bn_grad_cuda(*args)
    assert dx.data_ptr() != dy.data_ptr()
    torch.testing.assert_close(dy, before, rtol=0, atol=0)
    x = current.double().requires_grad_()
    w = gamma.double().requires_grad_()
    ref = F.batch_norm(x.flatten(0, 1), None if training else args[3].double(),
                       None if training else variance.double(), w, None, training)
    ref_dx, ref_dw = torch.autograd.grad(ref, (x, w), dy.double().flatten(0, 1))
    torch.testing.assert_close(dx, ref_dx.float(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(dgamma, ref_dw.float(), atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("size", [(4, 4), (3, 7)])
@torch.no_grad()
def test_private_buffer(ext, size, training):
    dy, current = inputs((2, 3, 5, *size))
    args, _, _ = arguments(dy, current, training)
    expected = ext.packed_bn_grad_cuda(*args)
    version = dy._version
    dx, dgamma = ext.packed_bn_grad_inplace_cuda(*args)
    assert dx.data_ptr() == dy.data_ptr()
    assert dy._version == version + 1
    torch.testing.assert_close(dx, expected[0], rtol=0, atol=0)
    torch.testing.assert_close(dgamma, expected[1], rtol=0, atol=0)


def test_reject_mutable_aliases(ext):
    dy, x = inputs((2, 2, 3, 4, 4))
    before = dy.clone()
    args = list(arguments(dy, x, True)[0])
    fn = ext.packed_bn_grad_inplace_cuda
    with torch.enable_grad(), pytest.raises(RuntimeError):
        fn(*args)
    with torch.no_grad():
        for unsafe in (dy.view_as(dy), dy.transpose(-1, -2), dy.detach(),
                       dy.clone().requires_grad_(), dy[:1].expand_as(dy)):
            with pytest.raises(RuntimeError):
                fn(unsafe, *args[1:])
        with pytest.raises(RuntimeError):
            fn(dy, dy, *args[2:])
        with pytest.raises(RuntimeError):
            fn(dy, x, dy.flatten()[:3], *args[3:])
        # A second StorageImpl may refer to the same memory.
        foreign = torch.utils.dlpack.from_dlpack(dy)
        with pytest.raises(RuntimeError):
            fn(dy, foreign, *args[2:])
        shared = dy.detach()
        with pytest.raises(RuntimeError):
            fn(*args)
        torch.testing.assert_close(shared, before)
    torch.testing.assert_close(dy, before)


def test_reject_invalid_shapes_types_devices(ext):
    dy, x = inputs((2, 2, 3, 4, 4))
    args = list(arguments(dy, x, True)[0])
    for pos, value in [(0, dy[0]), (1, x[:1]), (1, x.double()), (2, args[2].cpu()),
                       (3, args[3][:2]), (4, args[4].half()), (5, args[5][None]),
                       (6, args[6][:0])]:
        bad = args.copy()
        bad[pos] = value
        with pytest.raises(RuntimeError):
            ext.packed_bn_grad_cuda(*bad)


def test_empty_batch(ext):
    dy, x = inputs((2, 0, 3, 4, 4))
    zero = torch.zeros(3, device="cuda")
    dx, dgamma = ext.packed_bn_grad_cuda(dy, x, zero, zero, zero, zero, zero, True)
    assert dx.shape == dy.shape
    torch.testing.assert_close(dgamma, zero)


def test_cuda_graph_and_strided_statistics(ext):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        dy, x = inputs((2, 3, 5, 8, 8))
        args = list(arguments(dy, x, True)[0])
        for index in range(2, 7):
            args[index] = args[index].repeat_interleave(2)[::2]
        fn = ext.packed_bn_grad_cuda
        fn(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = fn(*args)
        dy.neg_()
        args[5].neg_()
        args[6].neg_()
        graph.replay()
        torch.testing.assert_close(captured, fn(*args), rtol=0, atol=0)


def test_device_guard(ext):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible GPUs")
    with torch.cuda.device(0):
        dy, x = inputs((2, 2, 3, 4, 4), device="cuda:1")
        args = arguments(dy, x, True)[0]
        dx, dw = ext.packed_bn_grad_cuda(*args)
        assert torch.cuda.current_device() == 0 and dx.device == dw.device == dy.device
        with pytest.raises(RuntimeError):
            ext.packed_bn_grad_cuda(dy, x.to("cuda:0"), *args[2:])
