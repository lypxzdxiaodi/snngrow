# SPDX-License-Identifier: Apache-2.0
"""Packed ADD dWeight must preserve both count planes on each graph replay."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stride", [1, 2])
def test_pair_windows_keep_the_spatial_reduction(stride):
    ext = pytest.importorskip("snngrow_backend")
    rng = torch.Generator(device="cuda").manual_seed(922)
    shape = (33, 34, 32, 32)
    first = torch.rand(shape, generator=rng, device="cuda") < .8
    second = torch.rand(shape, generator=rng, device="cuda") < .8
    side = 32 // stride
    dy = torch.randn((33, 36, side, side), device="cuda", generator=rng).transpose(-2, -1)
    a, b = ext.pack_cuda(first), ext.pack_cuda(second)
    silent = torch.zeros_like(a)

    def dw(*inputs):
        return ext.packed_terms_dw_cuda(
            list(inputs), dy, shape, (3, 3), (stride, stride), (1, 1), (1, 1), 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dw(a, b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = dw(a, b)

        # Change which plane can be skipped without recapturing. Use the
        # four-input spatial kernel with two silent streams as a bitwise
        # oracle for every filter, including all four halo boundaries.
        edge = torch.zeros_like(first)
        edge[..., 0, 31] = True
        edge[..., 31, 0] = True
        for u, v in ((first, second), (first, first), (first, ~first),
                     (edge, edge), (edge, edge.flip(-1)), (~edge, edge)):
            a.copy_(ext.pack_cuda(u))
            b.copy_(ext.pack_cuda(v))
            dy.neg_()
            graph.replay()
            expected = dw(a, b, silent, silent)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stride", [1, 2])
def test_three_stream_count_planes_on_replay(stride):
    ext = pytest.importorskip("snngrow_backend")
    rng = torch.Generator(device="cuda").manual_seed(923)
    shape = (33, 34, 32, 32)
    x, y, z = [torch.rand(shape, generator=rng, device="cuda") < .8 for _ in range(3)]
    edge = torch.zeros_like(x)
    edge[..., (0, 31), (31, 0)] = True
    side = 32 // stride
    dy = torch.randn((33, 36, side, side), device="cuda", generator=rng) / (33 * side * side)**.5
    packed = [ext.pack_cuda(t) for t in (x, y, z)]
    silent = torch.zeros_like(packed[0])

    def dw(inputs):
        return ext.packed_terms_dw_cuda(
            inputs, dy, shape, (3, 3), (stride, stride), (1, 1), (1, 1), 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.backends.cudnn.flags(allow_tf32=False):
        dw(packed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = dw(packed)
        for a, b, c in ((x, y, z), (edge, edge, edge), (~x, x, x), (edge, ~edge, edge)):
            for storage, mask in zip(packed, (a, b, c)):
                storage.copy_(ext.pack_cuda(mask))
            dy.neg_()
            graph.replay()

            # Re-encode the same integer counts as parity + carry + carry.
            # Moving spikes between sources must not reorder any FP32 adds.
            counts = a.float() + b + c
            parity = ext.pack_cuda(a ^ b ^ c)
            carry = ext.pack_cuda(counts >= 2)
            expected = dw([parity, carry, carry, silent])
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            dense = torch.nn.grad.conv2d_weight(counts, actual.shape, dy, stride=stride, padding=1)
            torch.testing.assert_close(actual, dense, rtol=2e-4, atol=2e-4)
