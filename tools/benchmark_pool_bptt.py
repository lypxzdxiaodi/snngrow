# SPDX-License-Identifier: Apache-2.0
"""Pool-to-IF/PLIF backward. Compare spatial broadcast and explicit materialization."""
import argparse
import json
from statistics import median

import torch
from snngrow.experimental import PackedIFSequence, PackedPLIFSequence


def measure(cell_cls, size, channels, rounds):
    shape = (4, 64, channels, size, size)
    cell = cell_cls(backend="cuda").cuda()
    x = torch.randn(shape, device="cuda", requires_grad=True)
    inputs = (x, *cell.parameters())
    spikes = cell(x)[0]
    grad = torch.randn(shape[:3], device="cuda") / size**2
    view = grad[..., None, None].expand(shape)

    def step(compact):
        ds = view if compact else view.contiguous()
        return torch.autograd.grad(spikes._carrier, inputs, ds, retain_graph=True)

    graphs, values, peaks = [], [], []
    for compact in (False, True):
        for _ in range(5):
            step(compact)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        tmp = step(compact)
        peaks.append((torch.cuda.max_memory_allocated() - base) / 2**20)
        del tmp
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = step(compact)
        graph.replay()
        graphs.append(graph)
        values.append(result)
    for a, b in zip(*values):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    times = [[], []]
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(rounds):
        for k in (i % 2, 1 - i % 2):
            begin.record()
            for _ in range(20):
                graphs[k].replay()
            end.record()
            end.synchronize()
            times[k].append(50 * begin.elapsed_time(end))
    return dict(shape=shape, cell=cell_cls.__name__, explicit_us=median(times[0]),
                compact_us=median(times[1]), explicit_mib=peaks[0], compact_mib=peaks[1],
                trials_us=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=16)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("use an even number of rounds >= 2")
    torch.manual_seed(921)
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps([measure(cell, s, c, args.rounds)
                          for cell in (PackedIFSequence, PackedPLIFSequence)
                          for s, c in ((4, 512), (8, 256), (16, 128), (32, 64))]))
