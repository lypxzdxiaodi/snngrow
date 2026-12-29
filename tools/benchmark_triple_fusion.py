# SPDX-License-Identifier: Apache-2.0
"""Ordered three-stream convolution into packed inference BN + IF.

Use --case from tools.benchmark_real_triple --export. Compare the torch
BN path, the existing packed_eval_cuda epilogue and a channel-blocked
pipeline. The latter consumes each tile before allocating the next one.
Only output spikes leave the block. All paths materialize FP32 current
for at least one tile. No training, state carry, or dense spike buffer.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from snngrow.experimental._backend import cuda_extension
from ._board_energy import cool, summary
from .benchmark_real_triple import load_case
from .benchmark_tile_energy import Board, INNER, capture, window


def _tiles(tile):
    if tile not in (16, 32, 64):
        raise ValueError("expected 16, 32 or 64 filters per tile")
    return tuple(slice(c, c + tile) for c in range(0, 128, tile))


@torch.no_grad()
def make_runners(case, tile=64):
    """Prepare FP32 CUDA callables for the frozen CIFAR-10 layer2 input."""
    slices = _tiles(tile)
    packed, w, shape = case["packed"], case["weight"], case["shape"]
    t, bn, cell = case["steps"], case["bn"], case["cell"]
    if not w.is_cuda or w.dtype != torch.float32 or torch.is_autocast_enabled():
        raise ValueError("expected FP32 CUDA weights with autocast off")
    ext = cuda_extension()
    n = shape[0] // t
    mean, var = bn["running_mean"], bn["running_var"]
    gamma, beta = bn["weight"], bn["bias"]
    inv = torch.rsqrt(var + bn["eps"])
    threshold, reset = cell["v_threshold"], cell["v_reset"]

    def conv(filters):
        return ext.packed_ordered_cuda(
            packed, filters, shape, (2, 2), (1, 1), (1, 1), 1)

    def separate():
        norm = F.batch_norm(conv(w), mean, var, gamma, beta, False, 0., bn["eps"])
        return ext.temporal_forward_cuda(
            norm.view(t, n, 128, 16, 16), None, None, None, None,
            False, threshold, reset, False, False)[0]

    def consume(filters, m, r, a, b):
        current = conv(filters).view(t, n, len(filters), 16, 16)
        return ext.packed_eval_cuda(
            current, m, r, a, b, None, None, False, threshold, reset)

    def fused():
        return consume(w, mean, inv, gamma, beta)

    # Every plane ends at a byte boundary. Copy the packed bytes back
    # in NCHW order, without concatenating channel blocks across frames.
    parts = [(s, w[s], mean[s], inv[s], gamma[s], beta[s]) for s in slices]

    def tiled():
        result = packed[0].new_empty((t * n, 128, 32))
        for s, filters, m, r, a, b in parts:
            result[:, s].copy_(consume(filters, m, r, a, b).view(t * n, tile, 32))
        return result.flatten()

    return dict(separate=separate, fused=fused, tiled=tiled)


@torch.no_grad()
def benchmark(case, tile, board, pairs, seconds, duty):
    runners = make_runners(case, tile)
    names = list(runners)
    graphs, peaks = {}, {}
    ref = runners["separate"]()
    for name, fn in runners.items():
        # Measure the additional eager allocation, including output, with
        # fixed inputs/parameters and reference resident before the call.
        fn()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = fn()
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - base
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
        del y
        graphs[name], out = capture(fn)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        del out
    trials = []
    for i in range(pairs):
        k = (i // 2) % len(names)
        order = names[k:] + names[:k]
        row = {}
        for name in order if i % 2 == 0 else reversed(order):
            cool(board)
            row[name] = window(board, graphs[name], seconds, duty=duty)
        trials.append(row)
    stats = {}
    for name in names:
        rows = [r[name] for r in trials]
        stats[name] = dict(**summary(rows), median_active_us=median(
            r["active_us"] for r in rows), eager_peak_extra_bytes=peaks[name])
    return dict(operation="SEW layer2 first 3x3 conv, frozen BN, IF and packing",
                shape=case["shape"], steps=case["steps"], tile=tile,
                seed=case["seed"], epoch=case["epoch"], batch_index=case["batch_index"],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                tf32=False, packed_bytes=ref.numel(), packed_equal=True,
                target_duty=duty, graph_calls=INNER, peak_sampled_C=board.peak,
                scope="Prepared packed input. NVML board energy includes pacing. "
                      "Eager peak excludes inputs and CUDA Graph pool.",
                summary=stats, trials=trials)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device-index", type=int, required=True)
    p.add_argument("--tile", type=int, choices=(16, 32, 64), default=64)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--seconds", type=float, default=.6)
    p.add_argument("--duty", type=float, default=.36)
    a = p.parse_args(argv)
    if (a.device_index < 0 or a.output.exists() or a.output.suffix.lower() != ".json"
            or not .05 <= a.duty <= .5 or a.pairs < 2 or a.pairs % 2
            or not math.isfinite(a.seconds) or a.seconds < .5):
        p.error("choose a new JSON output, valid device and even, paced measurement windows")
    board = Board(a.device_index)
    prior = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        board.attach()
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        data = benchmark(load_case(a.case), a.tile, board, a.pairs, a.seconds, a.duty)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x", encoding="utf8") as f:
            f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prior
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
