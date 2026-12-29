# SPDX-License-Identifier: Apache-2.0
"""Spatial and channel boundaries of the word-wide Conv2d kernels."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def backend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("shape,channels,k,groups,offset", [
    ((8, 16, 16, 16), 32, 3, 1, None),
    ((8, 32, 32, 32), 64, 3, 1, None),
    # Channel-tile dispatch, including its minimum block count and tails.
    ((1, 7, 16, 16), 64, 3, 1, None),
    ((1, 64, 32, 16), 32, 3, 1, None),
    ((1, 7, 16, 16), 60, 3, 1, None),
    ((1, 7, 16, 16), 65, 3, 1, None),
    ((1, 7, 32, 32), 64, 3, 1, None),
    ((1, 64, 16, 32), 128, 3, 1, None),
    ((1, 7, 16, 32), 4, 3, 1, None),
    ((2, 7, 32, 32), 33, 3, 1, None),
    ((2, 65, 32, 32), 32, 3, 1, None),
    ((3, 5, 32, 16), 7, 3, 1, None),
    ((1, 128, 16, 32), 5, 3, 1, None),
    ((3, 7, 16, 16), 9, 1, 1, None),
    ((5, 9, 32, 32), 3, 1, 1, None),
    # The remaining cases must still use safe addressing on the generic path.
    ((2, 4, 16, 16), 8, 3, 1, "data"),
    ((2, 4, 16, 32), 8, 3, 1, "grad"),
    ((2, 4, 17, 16), 10, 3, 1, None),
    ((2, 8, 16, 32), 10, 3, 2, None),
    ((1, 129, 16, 16), 2, 3, 1, None),
])
def test_word_conv(backend, shape, channels, k, groups, offset):
    n, ci, h, w = shape
    rng = torch.Generator(device="cuda").manual_seed(822)
    first = int(offset == "data")
    raw = torch.randint(256, (n * ci * h * w // 8 + first,),
                        generator=rng, device="cuda", dtype=torch.uint8)[first:]
    bits = ((raw[:, None] >> torch.arange(8, device="cuda")) & 1).reshape(shape)
    weight = torch.randint(-3, 4, (channels, ci // groups, k, k),
                           generator=rng, device="cuda").float() / 8
    first = int(offset == "grad")
    grad = torch.randint(-3, 4, (n * channels * h * w + first,),
                         generator=rng, device="cuda").float().div_(8)[first:]
    grad = grad.view(n, channels, h, w)
    args = (1, 1), (k // 2, k // 2), (1, 1), groups
    out = backend.packed_conv2d_cuda(raw, weight, shape, *args)
    dw = backend.packed_conv2d_dw_cuda(raw, grad, shape, (k, k), *args)

    # Binary fractions make the sums exact, independent of reduction order.
    ref_weight = weight.double().requires_grad_()
    ref = F.conv2d(bits.double(), ref_weight, None, *args)
    ref_dw, = torch.autograd.grad(ref, ref_weight, grad.double())
    torch.testing.assert_close(out, ref.float(), atol=0, rtol=0)
    torch.testing.assert_close(dw, ref_dw.float(), atol=0, rtol=0)


@pytest.mark.parametrize("width,channels", [(16, 1), (32, 1), (16, 32), (32, 64)])
def test_word_edges_and_graph_replay(backend, width, channels):
    # Set the first and last bit of each row, including bit 31 of uint32.
    shape = (1, 1, 32, width)
    params = (1, 1), (1, 1), (1, 1), 1
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        raw = torch.zeros(32 * width // 8, device="cuda", dtype=torch.uint8)
        weight = torch.ones(channels, 1, 3, 3, device="cuda")
        grad = torch.ones(1, channels, 32, width, device="cuda")

        def run():
            out = backend.packed_conv2d_cuda(raw, weight, shape, *params)
            dw = backend.packed_conv2d_dw_cuda(raw, grad, shape, (3, 3), *params)
            return out, dw

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, dw = run()
        raw.view(32, -1)[:, 0] = 1
        raw.view(32, -1)[:, -1] = 128
        graph.replay()
        expected = torch.zeros_like(out)
        expected[..., :2] = 3
        expected[..., -2:] = 3
        expected[:, :, (0, -1)] *= 2 / 3
        expected_dw = torch.tensor([[31., 62., 31.], [32., 64., 32.], [31., 62., 31.]],
                                   device="cuda")
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(dw, expected_dw.expand_as(weight))
