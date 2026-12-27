# SPDX-License-Identifier: Apache-2.0
"""Two-stream dWeight must preserve both count planes on each graph replay."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pair_windows_keep_the_three_stream_reduction():
    ext = pytest.importorskip("snngrow_backend")
    rng = torch.Generator(device="cuda").manual_seed(922)
    shape = (33, 34, 32, 32)
    first = torch.rand(shape, generator=rng, device="cuda") < .8
    second = torch.rand(shape, generator=rng, device="cuda") < .8
    dy = torch.randn((33, 36, 32, 32), device="cuda", generator=rng).transpose(-2, -1)
    a, b = ext.pack_cuda(first), ext.pack_cuda(second)
    silent = torch.zeros_like(a)

    def dw(*inputs):
        return ext.packed_terms_dw_cuda(
            list(inputs), dy, shape, (3, 3), (1, 1), (1, 1), (1, 1), 1)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dw(a, b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = dw(a, b)

        # Change which plane can be skipped without recapturing. Use the
        # unmodified three-input kernel with one silent stream as a bitwise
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
            expected = dw(a, b, silent)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
