# SPDX-License-Identifier: Apache-2.0
"""Measure isolated packed 3x3 AMP convolutions and profile the MMA launches.

Operands are prepared at the precision of each operation. Forward includes
the channel-bit transpose and weight layout change. The cuDNN control starts
from the summed dense input. Use benchmark_sew_tensorcore for end-to-end costs.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.conv import _input_grad
from .benchmark_sew_precision import _flags
from .benchmark_tile_energy import Board

SHAPES = ((32, 1, 2), (32, 2, 3), (16, 1, 2), (16, 2, 3), (8, 1, 2), (8, 2, 3))


def _case(dtype, width, stride, streams, rate):
    ext = cuda_extension()
    c = 2048 // width
    o = c * stride
    shape = (128, c, width, width)
    wh = (o, c, 3, 3)
    oh = width // stride
    gen = torch.Generator(device="cuda").manual_seed(931)
    events = [torch.rand(shape, device="cuda", generator=gen) < rate for _ in range(streams)]
    data = [ext.pack_cuda(x) for x in events]
    dense = sum(t.float() for t in events).to(dtype)
    w = torch.randn(wh, device="cuda", generator=gen).to(dtype)
    wc = w.contiguous(memory_format=torch.channels_last)
    g = torch.randn((128, o, oh, oh), device="cuda", generator=gen).to(dtype)
    gf = g.float()
    xc = dense.contiguous(memory_format=torch.channels_last)
    gc = g.contiguous(memory_format=torch.channels_last)
    p = ((stride, stride), (1, 1), (1, 1), 1)
    return {
        "forward": {
            "torch": lambda: torch.conv2d(dense, w, None, *p),
            "channels_last": lambda: torch.conv2d(xc, wc, None, *p),
            "gate": lambda: ext.packed_ordered_cuda(data, w, shape, *p),
            "tensorcore": lambda: ext.packed_tc_cuda(data, w, shape, stride, False)},
        "dweight": {
            "torch": lambda: torch.nn.grad.conv2d_weight(dense, wh, g, *p),
            "channels_last": lambda: torch.nn.grad.conv2d_weight(xc, wh, gc, *p),
            "gate": lambda: ext.packed_terms_dw_cuda(data, gf, shape, (3, 3), *p),
            "tensorcore": lambda: ext.packed_tc_cuda(data, g, shape, stride, True)},
        "dinput": {
            "torch": lambda: torch.nn.grad.conv2d_input(shape, w, g, *p),
            "channels_last": lambda: torch.nn.grad.conv2d_input(shape, wc, gc, *p),
            "gate": lambda: _input_grad(gf, w, shape, shape, p, True),
            "tensorcore": lambda: torch.nn.grad.conv2d_input(shape, wc, g, *p).float()},
    }


def _compare(ref, y):
    if ref.shape != y.shape:
        raise ValueError("gradient or current shape mismatch")
    delta = y.float() - ref.float()
    error = (delta.norm() / ref.float().norm().clamp_min(1e-12)).item()
    if not error <= .01:
        raise AssertionError(f"AMP relative L2 error {error} exceeds .01")
    return error


def _measure(ops, rounds, board):
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, fn in ops.items():
            for _ in range(4):
                fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(4):
                    result = fn()
            graph.replay()
            stream.synchronize()
            graphs[name] = graph, result
            board.sample()
    ref = graphs["torch"][1]
    errors = {k: _compare(ref, out) for k, (_, out) in graphs.items()}
    rng = random.Random(931)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    runs = {k: [] for k in ops}
    for _ in range(rounds):
        for k in rng.sample(list(ops), len(ops)):
            a.record()
            graphs[k][0].replay()
            b.record()
            b.synchronize()
            ms = a.elapsed_time(b)
            runs[k].append(ms * 250.)
            time.sleep(ms * .003)
        board.sample()
    return dict(median_us={k: median(v) for k, v in runs.items()}, relative_l2=errors)


def benchmark(args, board):
    rows = []
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        for w, s, t in SHAPES:
            ops = _case(dtype, w, s, t, args.rate)
            if args.profile:
                for stage in ops.values():
                    stage["tensorcore"]()
                torch.cuda.synchronize()
                with torch.cuda.profiler.profile():
                    for stage in ops.values():
                        stage["tensorcore"]()
                    torch.cuda.synchronize()
                board.sample()
                continue
            result = {key: _measure(fn, args.rounds, board) for key, fn in ops.items()}
            rows.append(dict(dtype=name, width=w, stride=s, streams=t, **result))
            print(name, w, s, *(round(r["median_us"]["tensorcore"]) for r in result.values()),
                  flush=True)
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cudnn=torch.backends.cudnn.version(), rate=args.rate, frames=128,
                rounds=args.rounds, calls=4, peak_C=board.peak, rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--rate", type=float, default=.8)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args(argv)
    if (not 3 <= args.rounds <= 99 or not 0 < args.rate <= 1 or args.device_index < 0
            or not args.profile and (not args.output or args.output.suffix != ".json"
                                     or args.output.exists())):
        p.error("invalid settings or unavailable output file")
    board = Board(args.device_index)
    try:
        board.attach()
        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8
                or not torch.backends.cudnn.is_available()):
            p.error("expose one SM80+ GPU with cuDNN")
        with _flags(False):
            report = benchmark(args, board)
        if not args.profile:
            with args.output.open("x") as f:
                json.dump(report, f, allow_nan=False, indent=2)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
