# SPDX-License-Identifier: Apache-2.0
"""Test the raw CUDA kernels independently of the packing and layer APIs."""
from math import prod

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def kernels():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    backend = pytest.importorskip("snngrow_backend")
    return backend.packed_conv2d_cuda, backend.packed_conv2d_dw_cuda


@pytest.mark.parametrize("shape,channels,kernel,stride,padding,dilation,groups", [
    ((3, 3, 7, 9), 5, (3, 3), (1, 1), (1, 1), (1, 1), 1),
    ((2, 6, 9, 7), 14, (2, 3), (2, 1), (0, 2), (2, 2), 2),
    ((3, 5, 9, 7), 5, (3, 3), (1, 2), (2, 0), (2, 1), 5),
    ((131, 3, 1, 1), 6, (1, 1), (1, 1), (0, 0), (1, 1), 3),
    ((3, 16, 13, 15), 31, (3, 3), (1, 1), (1, 1), (1, 1), 1),
])
def test_raw_conv(kernels, shape, channels, kernel, stride, padding, dilation, groups):
    fwd, dw = kernels
    rng = torch.Generator(device="cuda").manual_seed(43)
    # Independent bit decoding. Unused high bits can have arbitrary values.
    raw = torch.randint(256, ((prod(shape) + 7) // 8, 2), generator=rng,
                        dtype=torch.uint8, device="cuda")[:, 0]
    bits = (raw[:, None] >> torch.arange(8, device="cuda")) & 1
    spikes = bits.reshape(-1)[:prod(shape)].view(shape).float()

    def values(size):
        # Exact integer sums eliminate precision differences in the reference.
        return torch.randint(-3, 4, (*size, 2), generator=rng, device="cuda").float()[..., 0]

    weight = values((channels, shape[1] // groups, *kernel))
    ref_weight = weight.detach().requires_grad_()
    params = stride, padding, dilation, groups
    ref = F.conv2d(spikes, ref_weight, None, *params)
    grad = values(ref.shape)
    ref_dw, = torch.autograd.grad(ref, ref_weight, grad)
    torch.testing.assert_close(fwd(raw, weight, shape, *params), ref, rtol=0, atol=0)
    torch.testing.assert_close(dw(raw, grad, shape, kernel, *params), ref_dw, rtol=0, atol=0)


def test_empty_batch(kernels):
    fwd, dw = kernels
    raw = torch.empty(0, dtype=torch.uint8, device="cuda")
    weight = torch.ones(6, 2, 3, 3, device="cuda")
    shape, params = (0, 4, 5, 7), ((2, 1), (1, 0), (1, 1), 2)
    out = fwd(raw, weight, shape, *params)
    assert out.shape == (0, 6, 3, 5)
    torch.testing.assert_close(dw(raw, out, shape, (3, 3), *params), torch.zeros_like(weight))


def test_lazy_negative_views(kernels):
    fwd, dw = kernels
    raw = torch.tensor([0b10000101, 1], dtype=torch.uint8, device="cuda")
    weight = torch._neg_view(torch.ones(1, 1, 1, 1, device="cuda"))
    grad = torch._neg_view(torch.ones(1, 1, 3, 3, device="cuda"))
    params = (1, 1), (0, 0), (1, 1), 1
    out = fwd(raw, weight, grad.shape, *params)
    expected = torch.tensor([-1., 0., -1., 0., 0., 0., 0., -1., -1.], device="cuda")
    torch.testing.assert_close(out.flatten(), expected)
    torch.testing.assert_close(dw(raw, grad, grad.shape, (1, 1), *params), weight * 4)


def test_reject_invalid_inputs(kernels):
    fwd, dw = kernels
    raw = torch.zeros(2, dtype=torch.uint8, device="cuda")
    weight = torch.ones(4, 2, 1, 1, device="cuda")
    shape = (1, 2, 2, 4)
    one, zero = (1, 1), (0, 0)
    args = [raw, weight, shape, one, zero, one, 1]
    for index, invalid in [
        (0, raw.cpu()), (0, raw.float()), (0, raw[:1]), (0, raw[:, None]),
        (1, weight.half()), (1, weight[0]), (1, weight[:, :1]),
        (2, shape[1:]), (2, (-1, 2, 2, 4)), (2, (1, 2, 2**62, 4)),
        (3, (1, 0)), (4, (-1, 1)), (5, (1,)), (5, (0, 1)), (6, 0), (6, 3),
    ]:
        bad = args.copy()
        bad[index] = invalid
        with pytest.raises(RuntimeError):
            fwd(*bad)
    grad = torch.ones(1, 4, 2, 4, device="cuda")
    for operand, kernel in [(grad.half(), one), (grad[:, :, :, :3], one),
                            (grad, (0, 1)), (grad, (3, 5)), (grad, (1,))]:
        with pytest.raises(RuntimeError):
            dw(raw, operand, shape, kernel, one, zero, one, 1)


def test_capture_on_current_stream(kernels):
    fwd, dw = kernels
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        raw = torch.zeros(1, dtype=torch.uint8, device="cuda")
        weight = torch.ones(1, 1, 1, 1, device="cuda")
        grad = torch.ones(1, 1, 2, 4, device="cuda")
        params = (1, 1), (0, 0), (1, 1), 1

        def run():
            return (fwd(raw, weight, grad.shape, *params),
                    dw(raw, grad, grad.shape, (1, 1), *params))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, grad_weight = run()
        raw.fill_(255)
        graph.replay()
        torch.testing.assert_close(out, grad)
        torch.testing.assert_close(grad_weight, 8 * weight)


def test_device_guard(kernels):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    fwd, dw = kernels
    with torch.cuda.device(0):
        raw = torch.tensor([255], dtype=torch.uint8, device="cuda:1")
        weight = torch.ones(1, 1, 1, 1, device="cuda:1")
        shape, params = (1, 1, 2, 4), ((1, 1), (0, 0), (1, 1), 1)
        out = fwd(raw, weight, shape, *params)
        assert torch.cuda.current_device() == 0
        grad_weight = dw(raw, out, shape, (1, 1), *params)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(grad_weight, 8 * weight)
        with pytest.raises(RuntimeError, match="same CUDA device"):
            fwd(raw, weight.to("cuda:0"), shape, *params)
