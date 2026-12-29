# SPDX-License-Identifier: Apache-2.0
"""Compare a packed SEW readout before and after pooling fusion using CUDA events."""
import argparse
import json
from statistics import median

import torch

from snngrow.experimental import PackedGlobalAvgPool2d, PackedSpikes
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.reduce import _readout


def measure(width, channels, streams, rounds):
    # Independent source adjoints stop at the surrogate edges. Use a
    # one-element placeholder per output exactly as in the temporal kernel.
    shape = (4, 64, channels, width, width)
    pool = PackedGlobalAvgPool2d(keepdim=False, backend="cuda")
    edges = tuple(torch.empty((), device="cuda", requires_grad=True).expand(shape)
                  for _ in range(streams))
    terms = tuple(PackedSpikes._owned(PackedSpikes.from_bool(
        torch.rand(shape, device="cuda") < .8)._data, shape, edge) for edge in edges)

    def step(fused):
        if fused:
            y = _readout(terms, pool)
        else:
            y = pool(terms[0])
            for t in terms[1:]:
                y = y + pool(t)
        return (y, *torch.autograd.grad(y, edges, grad))

    grad = torch.randn(shape[:-2], device="cuda")
    graphs = []
    saved = []
    for fused in (False, True):
        for _ in range(5):
            step(fused)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = step(fused)
        graph.replay()
        graphs.append(graph)
        saved.append(out)
    for x, y in zip(*saved):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert len({g.data_ptr() for g in saved[1][1:]}) == 1
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = [[], []]
    for i in range(rounds):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            events[0].record()
            for _ in range(100):
                graphs[j].replay()
            events[1].record()
            events[1].synchronize()
            samples[j].append(10 * events[0].elapsed_time(events[1]))
    return dict(shape=shape, terms=streams, split_us=median(samples[0]),
                fused_us=median(samples[1]), trials_us=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("use an even number of rounds >= 2")
    if not hasattr(cuda_extension(), "packed_add_pool_cuda"):
        parser.error("rebuild with CUDA")
    torch.manual_seed(920)
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps([measure(w, c, t, args.rounds)
                          for w, c, t in ((4, 512, 3), (8, 256, 3), (16, 128, 2), (32, 64, 2))]))
