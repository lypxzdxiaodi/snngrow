# SPDX-License-Identifier: Apache-2.0
"""Compare packed and native 3x3 dWeight, including layout preparation.

The cuDNN control receives pre-summed, dense FP32 input. The CUDA
baseline must be an ABI-compatible build from a trusted checkout.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
import time

import torch

from snngrow.experimental import _backend
from .benchmark_sew_training import _same
from .benchmark_tile_energy import Board, capture, INNER


def _bench(old, board, width, streams, stride, rate, rounds):
    torch.manual_seed(929)
    ext = _backend.cuda_extension()
    ci, co = 2048 // width, stride * 2048 // width
    shape = (128, ci, width, width)
    bits = [torch.rand(shape, device="cuda") < rate for _ in range(streams)]
    data = [ext.pack_cuda(x) for x in bits]
    dense = sum(x.float() for x in bits)
    dy = torch.randn(128, co, width // stride, width // stride, device="cuda")

    def packed(lib):
        return lib.packed_terms_dw_cuda(data, dy, shape, (3, 3), (stride,) * 2,
                                        (1, 1), (1, 1), 1)

    def native():
        return torch.nn.grad.conv2d_weight(dense, (co, ci, 3, 3), dy, stride, 1)

    methods = dict(prior=lambda: packed(old), current=lambda: packed(ext), cudnn=native)
    graphs, peaks = {}, {}
    for name, fn in methods.items():
        fn()
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        peaks[name] = torch.cuda.max_memory_allocated() - start
        graphs[name] = capture(fn)
        time.sleep(.12)
        board.sample()
    if not _same(graphs["prior"][1], graphs["current"][1]):
        raise AssertionError("packed dWeight changed accumulation order")
    reference = graphs["cudnn"][1].double()
    error = graphs["current"][1].double() - reference
    rel = (error.norm() / reference.norm()).item()
    if not rel < 1e-4:
        raise AssertionError(f"large dWeight gradient error {rel}")
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rng = random.Random(29)
    order, times = list(graphs), {k: [] for k in graphs}
    for _ in range(rounds):
        rng.shuffle(order)
        for k in order:
            a.record()
            graphs[k][0].replay()
            b.record()
            b.synchronize()
            ms = a.elapsed_time(b)
            times[k].append(1000 * ms / INNER)
            time.sleep(ms * .012)
        board.sample()
    return dict(width=width, streams=streams, stride=stride, rate=rate,
                frames=128, ci=ci, co=co, bitwise_prior=True,
                relative_l2=rel, max_abs=error.abs().max().item(),
                median_us={k: median(v) for k, v in times.items()}, extra_bytes=peaks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--device-index", required=True, type=int)
    p.add_argument("--rounds", default=19, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if (not 3 <= args.rounds <= 99 or args.device_index < 0
            or args.output.exists() or args.output.suffix != ".json"):
        p.error("invalid settings or existing output")
    spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    if old is _backend.cuda_extension() or not torch.backends.cudnn.is_available():
        raise ValueError("a distinct baseline and cuDNN are required")
    board = Board(args.device_index)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        board.attach()
        torch.backends.cuda.matmul.allow_tf32 = False
        rows = []
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                        allow_tf32=False):
            for w, n, s in [(8, 3, 2), (16, 3, 2), (8, 2, 1), (16, 2, 1),
                            (32, 2, 1), (32, 3, 2)]:
                for r in (.03, .17, .8):
                    row = _bench(old, board, w, n, s, r, args.rounds)
                    print(w, n, s, r, row["median_us"], flush=True)
                    rows.append(row)
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      cudnn=torch.backends.cudnn.version(), peak_sampled_C=board.peak,
                      rounds=args.rounds, calls_per_graph=INNER, rows=rows)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
