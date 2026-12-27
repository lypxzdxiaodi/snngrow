# SPDX-License-Identifier: Apache-2.0
"""3x3 packed convolution: shared strips, channel tails and empty windows."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def backend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


PARAMS = (1, 1), (1, 1), (1, 1), 1


@pytest.mark.parametrize("shape,outputs,offset", [
    ((8, 32, 32, 32), 64, 0),
    ((1, 129, 32, 32), 64, 0),
    ((1, 3, 64, 64), 16, 0),
    ((1, 33, 64, 64), 16, 0),
    ((2, 65, 16, 64), 32, 0),
    ((1, 96, 24, 64), 44, 0),
    # Misaligned payloads, output channel tails and partial strips.
    ((1, 32, 64, 64), 16, 4),
    ((1, 32, 64, 64), 17, 0),
    ((1, 4, 63, 64), 16, 0),
])
def test_large_conv(backend, shape, outputs, offset):
    n, ci, h, w = shape
    rng = torch.Generator(device="cuda").manual_seed(521)
    raw = torch.randint(256, (n * ci * h * w // 8 + offset,),
                        generator=rng, device="cuda", dtype=torch.uint8)[offset:]
    spikes = ((raw[:, None] >> torch.arange(8, device="cuda")) & 1).reshape(shape)
    weight = torch.randint(-5, 6, (ci, outputs, 3, 3), generator=rng, device="cuda")
    weight = weight.float().div_(16).transpose(0, 1)
    actual = backend.packed_conv2d_cuda(raw, weight, shape, *PARAMS)
    grad = torch.randint(-5, 6, actual.shape, generator=rng, device="cuda").float().div_(8)
    dw = backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *PARAMS)
    ref_weight = weight.double().requires_grad_()
    expected = F.conv2d(spikes.double(), ref_weight, padding=1)
    ref_dw, = torch.autograd.grad(expected, ref_weight, grad.double())
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw.float(), rtol=0, atol=0)


@pytest.mark.parametrize("offset", [0, 1, 4])
def test_gradient_vector_alignment(backend, offset):
    shape = (3, 5, 8, 64)
    spikes = torch.ones(shape, device="cuda", dtype=torch.bool)
    raw = backend.pack_cuda(spikes)
    # Offset 1 must fall back. Offset 4 is aligned for float4, not float8.
    grad = torch.ones(3 * 13 * 8 * 64 + offset, device="cuda")[offset:].view(3, 13, 8, 64)
    dw = backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *PARAMS)
    height = torch.tensor([7., 8., 7.], device="cuda")
    width = torch.tensor([63., 64., 63.], device="cuda")
    expected = 3 * torch.outer(height, width)
    torch.testing.assert_close(dw, expected.expand(13, 5, 3, 3), rtol=0, atol=0)


@pytest.mark.parametrize("width,outputs", [(32, 32), (64, 16)])
def test_empty_warps_and_halo_replay(backend, width, outputs):
    shape = (1, 33, 64, width)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        events = torch.zeros(shape, dtype=torch.bool, device="cuda")
        raw = backend.pack_cuda(events)
        weight = torch.arange(outputs * 33 * 9, device="cuda").view(outputs, 33, 3, 3)
        weight = (weight % 23 + 1).float()
        grad = torch.ones(1, outputs, 64, width, device="cuda")
        empty = backend.packed_conv2d_cuda(raw, weight, shape, *PARAMS)
        backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *PARAMS)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = backend.packed_conv2d_cuda(raw, weight, shape, *PARAMS)
            dw = backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *PARAMS)
        # Hit both sides of a strip, the final channel chunk and row endpoints.
        for c, y in [(0, 0), (31, 7), (32, 8), (31, 15), (32, 16), (32, 63)]:
            events[0, c, y, (0, 1, width // 2 - 1, width // 2, width - 1)] = True
        raw.copy_(backend.pack_cuda(events))
        graph.replay()
        ref_weight = weight.double().requires_grad_()
        expected = F.conv2d(events.double(), ref_weight, padding=1)
        ref_dw, = torch.autograd.grad(expected, ref_weight, grad.double())
        torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)
        torch.testing.assert_close(dw, ref_dw.float(), rtol=0, atol=0)
        raw.zero_()
        graph.replay()
        torch.testing.assert_close(empty, torch.zeros_like(empty))
        torch.testing.assert_close(actual, empty)
        torch.testing.assert_close(dw, torch.zeros_like(dw))
