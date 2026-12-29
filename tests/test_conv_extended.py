# SPDX-License-Identifier: Apache-2.0
"""Packed 3x3 grouped, depthwise and irregular NCHW convolutions."""
from math import prod

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def backend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("shape,outputs,groups", [
    ((1, 8, 128, 128), 12, 1),
    ((3, 7, 31, 37), 9, 1),
    ((1, 33, 63, 65), 7, 1),
    ((2, 16, 32, 32), 32, 4),
    ((2, 12, 64, 64), 20, 4),
    ((2, 12, 31, 37), 12, 4),
    ((1, 20, 63, 65), 28, 4),
    ((1, 8, 128, 128), 8, 8),
    ((3, 5, 31, 37), 5, 5),
    ((2, 7, 63, 65), 21, 7),
    ((1, 1, 4, 8), 3, 1),
    ((1, 2, 4, 9), 1, 1),
    ((1, 3, 5, 10), 2, 1),
    ((1, 2, 7, 11), 3, 1),
])
def test_extended_conv(backend, shape, outputs, groups):
    rng = torch.Generator(device="cuda").manual_seed(73)
    # An odd byte offset also tests unaligned uint8 addresses. Leave the high
    # bits of the last byte arbitrary; the logical shape defines the end.
    payload = torch.randint(256, ((prod(shape) + 7) // 8 + 1,), device="cuda",
                            dtype=torch.uint8, generator=rng)[1:]
    bits = (payload[:, None] >> torch.arange(8, device="cuda")) & 1
    spikes = bits.flatten()[:prod(shape)].reshape(shape).double()
    weight = torch.randint(-5, 6, (shape[1] // groups, outputs, 3, 3),
                           generator=rng, device="cuda").float().div_(8).transpose(0, 1)
    params = (1, 1), (1, 1), (1, 1), groups
    out = backend.packed_conv2d_cuda(payload, weight, shape, *params)
    grad = torch.randint(-3, 4, out.shape, generator=rng, device="cuda").float().div_(8)
    dw = backend.packed_conv2d_dw_cuda(payload, grad, shape, (3, 3), *params)
    ref_weight = weight.double().requires_grad_()
    expected = F.conv2d(spikes, ref_weight, padding=1, groups=groups)
    ref_dw, = torch.autograd.grad(expected, ref_weight, grad.double())
    torch.testing.assert_close(out, expected.float(), rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw.float(), rtol=0, atol=0)
    # A fixed reduction order should also give repeatable results.
    again = backend.packed_conv2d_dw_cuda(payload, grad, shape, (3, 3), *params)
    torch.testing.assert_close(again, dw, rtol=0, atol=0)


@pytest.mark.parametrize("shape,outputs,groups", [
    ((2, 16, 128, 128), 32, 1),
    ((1, 33, 8, 128), 7, 1),
    ((2, 12, 4, 128), 20, 4),
    ((1, 8, 7, 128), 8, 4),
])
def test_aligned_strips_and_word_seams(backend, shape, outputs, groups):
    bits = torch.zeros(shape, dtype=torch.bool, device="cuda")
    bits[:, ::2, :, (0, 31, 32, 63, 64, 95, 96, 127)] = True
    bits[:, 1::2, ::4, (1, 30, 33, 62, 65, 94, 97, 126)] = True
    weight = torch.arange(outputs * (shape[1] // groups) * 9, device="cuda")
    weight = (weight % 17 - 8).float().view(outputs, shape[1] // groups, 3, 3)
    params = (1, 1), (1, 1), (1, 1), groups
    raw = backend.pack_cuda(bits)
    out = backend.packed_conv2d_cuda(raw, weight, shape, *params)
    ref = F.conv2d(bits.double(), weight.double(), padding=1, groups=groups)
    torch.testing.assert_close(out, ref.float(), rtol=0, atol=0)


@pytest.mark.parametrize("width,groups", [(37, 4), (65, 8), (128, 4)])
def test_group_boundaries_on_replay(backend, width, groups):
    shape = (2, 8, 9, width)
    params = (1, 1), (1, 1), (1, 1), groups
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros(shape, dtype=torch.bool, device="cuda")
        raw = backend.pack_cuda(x)
        weight = torch.ones(16, 8 // groups, 3, 3, device="cuda")
        # Keep the gradient contiguous but force a misaligned first float.
        grad = torch.ones(2 * 16 * 9 * width + 1, device="cuda")[1:].view(2, 16, 9, width)

        def run():
            return (backend.packed_conv2d_cuda(raw, weight, shape, *params),
                    backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *params))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual, dw = run()
        # A spike at a row's last bit must not leak into the next row, group
        # or sample, even where the logical rows share a byte.
        x[0, 1, -1, -1] = True
        x[1, 2, 0, 0] = True
        x[1, 7, 4, (0, 7, 8, width - 1)] = True
        raw.copy_(backend.pack_cuda(x))
        graph.replay()
        ref_weight = weight.double().requires_grad_()
        ref = F.conv2d(x.double(), ref_weight, padding=1, groups=groups)
        ref_dw, = torch.autograd.grad(ref, ref_weight, grad.double())
        torch.testing.assert_close(actual, ref.float(), rtol=0, atol=0)
        torch.testing.assert_close(dw, ref_dw.float(), rtol=0, atol=0)
