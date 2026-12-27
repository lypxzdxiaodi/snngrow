# SPDX-License-Identifier: Apache-2.0
"""Compare SEW projection dInput with individual vs shared ADD gradient edges."""
import json
import statistics
import time

import torch

from snngrow.experimental import PackedConv2d, PackedSpikes
from snngrow.experimental.terms import _projection_terms, sum_current


def measure(c, size, *, rounds=12, repeats=12):
    shape = (4, 64, c, size, size)
    streams, edges = [], []
    for _ in range(3):
        x = PackedSpikes.from_bool(torch.rand(shape, device="cuda") < .8)
        edge = torch.empty((), device="cuda", requires_grad=True).expand(shape)
        edges.append(edge)
        streams.append(PackedSpikes._owned(x._data, x.shape, edge))
    streams = tuple(streams)
    filters = [PackedConv2d(c, 2*c, k, stride=2, padding=k//2, bias=False,
                            device="cuda").requires_grad_(False) for k in (3, 1)]
    grads = [torch.randn(4, 64, 2*c, size//2, size//2, device="cuda") for _ in filters]
    graphs, outputs, storage, peaks = [], [], [], []
    for inputs in (streams, _projection_terms(streams)):
        currents = tuple(sum_current(inputs, m, "ordered")[0] for m in filters)

        def backward():
            return torch.autograd.grad(currents, edges, grads, retain_graph=True)

        for _ in range(3):
            backward()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        sample = backward()
        peaks.append((torch.cuda.max_memory_allocated() - base) / 2**20)
        # Count each aliased dInput allocation once.
        seen = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in sample}
        storage.append(sum(seen.values()) / 2**20)
        del sample
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = backward()
        graphs.append(graph)
        outputs.append(out)
        graph.replay()
    if not all(torch.equal(a, b) for a, b in zip(*outputs)):
        raise AssertionError("projection input gradients differ")
    times = [[], []]
    for i in range(rounds):
        for j in ([1, 0] if i % 2 else [0, 1]):
            t, u = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            t.record()
            for _ in range(repeats):
                graphs[j].replay()
            u.record()
            u.synchronize()
            dt = t.elapsed_time(u)
            times[j].append(1000 * dt / repeats)
            time.sleep(dt * .002)
    return dict(shape=shape, rounds=rounds, repeats=repeats, output_MiB=storage,
                peak_MiB=peaks, median_us=list(map(statistics.median, times)), times_us=times)


def main():
    torch.manual_seed(2026)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        print(json.dumps([measure(c, size) for c, size in [(64, 32), (128, 16), (256, 8)]]))


if __name__ == "__main__":
    main()
