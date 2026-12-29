# SPDX-License-Identifier: Apache-2.0
"""Check the reduction order and time single-stream CIFAR filter gradients.

Use one idle GPU and a trusted, ABI-compatible previous extension. This
compares prepared inputs, without charging packing or memory allocation.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
import time

import torch


def measure(before, after, n, side, stride, rate, rounds, kernel=3):
    channels = 2048 // side
    shape = (n, channels, side, side)
    bits = after.pack_cuda(torch.rand(shape, device="cuda") < rate)
    grad = torch.randn(n, channels * stride, side // stride, side // stride, device="cuda")

    def run(module):
        return module.packed_conv2d_dw_cuda(
            bits, grad, shape, (kernel, kernel), (stride, stride), (kernel // 2,) * 2, (1, 1), 1)

    def check(a, b):
        torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), rtol=0, atol=0)

    check(run(before), run(after))
    graphs, outputs = [], []
    for module in (before, after):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs.append(run(module))
        graphs.append(graph)
        graph.replay()
    check(*outputs)
    elapsed = [[], []]
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(rounds):
        for j in (1, 0) if i % 2 else (0, 1):
            start.record()
            for _ in range(3):
                graphs[j].replay()
            stop.record()
            stop.synchronize()
            ms = start.elapsed_time(stop)
            elapsed[j].append(ms * 1000 / 3)
            time.sleep(ms * .002)
    return dict(shape=shape, kernel=kernel, stride=stride, rate=rate,
                baseline_us=median(elapsed[0]), current_us=median(elapsed[1]),
                paired_us=list(zip(*elapsed)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--kernel", type=int, choices=(1, 3), default=3,
                        help="1 selects stride-two projection shortcuts, 3 selects residual filters")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--rates", type=float, nargs="+", default=[.1, .8])
    args = parser.parse_args(argv)
    if (args.rounds < 2 or min(args.batches) < 16 or max(args.batches) > 65535
            or any(not 0 <= r <= 1 for r in args.rates)):
        parser.error("expected at least two rounds, batches in [16,65535] and rates in [0,1]")
    import snngrow_backend as current

    spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    torch.manual_seed(2026)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for batch in args.batches:
            for step in ((2,) if args.kernel == 1 else (1, 2)):
                for side in (32, 16, 8, 4):
                    if side == 4 and step == 2:
                        continue
                    for rate in args.rates:
                        row = measure(prior, current, batch, side, step, rate, args.rounds, args.kernel)
                        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
