# SPDX-License-Identifier: Apache-2.0
"""Geometry selection, per-warp occupancy, and changing inputs under replay."""
import pytest
import torch

from snngrow.experimental import PackedConv2d, PackedSpikes
from snngrow.experimental.terms import _auto_ordered, sum_current
from tools.benchmark_real_triple import stripe_stats


@pytest.mark.parametrize("n,c,h,o,k,s,terms,selected", [
    (64, 32, 32, 128, 3, 2, 3, True),
    (128, 64, 32, 128, 3, 2, 3, True),
    (64, 32, 32, 128, 3, 2, 2, False),
    (63, 32, 32, 128, 3, 2, 3, False),
    (16, 32, 32, 512, 3, 2, 3, False),
    (128, 48, 32, 128, 3, 2, 3, False),
    (128, 64, 32, 120, 3, 2, 3, False),
    (128, 64, 32, 128, 1, 2, 3, False),
    (128, 64, 32, 128, 3, 1, 3, False),
    (128, 64, 16, 128, 3, 2, 3, False),
])
def test_auto_ordered_geometry(n, c, h, o, k, s, terms, selected):
    weight = torch.empty((o, c, k, k), device="meta")
    params = ((s, s), (k // 2,) * 2, (1, 1), 1)
    geometry = ((n, c, h, h), params, (h // s,) * 2)
    assert _auto_ordered(weight, geometry, terms) == selected


def test_warp_histograms_include_halos_and_channel_chunks():
    counts = torch.zeros(1, 32, 32, 32)
    counts[0, 0, 7, 0] = 3
    counts[0, 15, 7, 31] = 2
    counts[0, 16:, 31, 0] = 1
    stats = stripe_stats(counts)
    assert stats["live"] == [5, 0, 2] + [0] * 13 + [1]
    assert stats["overlap"] == [6, 0, 2] + [0] * 14
    assert stats["triples"] == [6, 2] + [0] * 15
    with pytest.raises(ValueError):
        stripe_stats(counts[:, :17])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_auto_graph_reclassifies_each_replay():
    ext = pytest.importorskip("snngrow_backend")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        shape = (64, 32, 32, 32)
        conv = PackedConv2d(32, 128, 3, stride=2, padding=1, bias=False,
                            device="cuda", backend="cuda")
        codes = torch.zeros(shape, device="cuda", dtype=torch.uint8)
        data = [ext.pack_cuda(codes.bool()) for _ in range(3)]
        terms = [PackedSpikes(x, shape) for x in data]
        for _ in range(3):
            _, route = sum_current(terms, conv, "auto")
            assert route == "ordered"
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, _ = sum_current(terms, conv, "auto")
        for state in ("empty", "single", "mixed", "tied", "independent"):
            if state == "single":
                codes[:, :15, 7::8] = 4
            elif state == "mixed":
                codes[:, 15:17, 7::8, 0] = 7
                codes[:, 17, 31, 31] = 3
            elif state == "tied":
                codes.fill_(7)
            elif state == "independent":
                codes.random_(0, 8)
            for i, term in enumerate(terms):
                term._data.copy_(ext.pack_cuda((codes & (1 << i)) != 0))
            graph.replay()
            ref, _ = sum_current(terms, conv, "fused")
            assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
    torch.cuda.current_stream().wait_stream(stream)
