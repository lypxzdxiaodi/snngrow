# SPDX-License-Identifier: Apache-2.0
"""Single-kernel three-stream Conv-BN-IF for the frozen SEW projection.

Requires Linux and nvcc. Use --case from tools.benchmark_real_triple --export.
Weights stay OIHW. Only input bitstreams, frozen parameters and output bits
cross the kernel boundary. No backward or cross-batch voltage carry.
"""
import argparse
import ctypes as ct
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from .benchmark_real_triple import _time, load_case
from .benchmark_tile_energy import Board, INNER, capture
from .benchmark_triple_fusion import make_runners


@lru_cache(maxsize=None)
def _library(major, minor):
    # Keep this isolated experiment out of the package build. Linux retains
    # the mapped library after cleanup. The cache keeps it live for replay.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "projection.so"
        src = Path(__file__).with_name("_single_triple.cu")
        subprocess.run(["nvcc", "-std=c++17", "-O3", f"-arch=sm_{major}{minor}",
                        "--shared", "-Xcompiler=-fPIC", "-cudart=shared",
                        str(src), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    lib.launch.argtypes = [ct.c_void_p] * 9 + [
        ct.c_int, ct.c_int, ct.c_float, ct.c_float, ct.c_int, ct.c_void_p]
    lib.launch.restype = ct.c_int
    return lib


def _check(x, shape, dtype, device):
    if (x.layout != torch.strided or tuple(x.shape) != shape or x.dtype != dtype
            or not x.is_cuda or x.device != device or not x.is_contiguous()
            or x.data_ptr() % 4 or x.is_neg()):
        raise ValueError("expected aligned contiguous CUDA tensors on one device")


def _geometry(shape, steps):
    if (len(shape) != 4 or tuple(shape[1:]) != (64, 32, 32)
            or type(shape[0]) is not int or type(steps) is not int
            or not 1 <= steps <= shape[0] <= 32767 or shape[0] % steps):
        raise ValueError("expected time-major 64 x 32 x 32 projection inputs")
    return shape[0] // steps


@torch.no_grad()
def single_runner(case):
    """Prepare a frozen inference closure. Keep buffers live through graph replay."""
    shape, steps = case["shape"], case["steps"]
    batch = _geometry(shape, steps)
    packed, w = tuple(case["packed"]), case["weight"]
    bn, cell = case["bn"], case["cell"]
    device = w.device
    if len(packed) != 3 or torch.is_autocast_enabled():
        raise ValueError("expected three streams with autocast off")
    _check(w, (128, 64, 3, 3), torch.float32, device)
    for x in packed:
        _check(x, (shape[0] * 8192,), torch.uint8, device)
    for name in ("running_mean", "running_var", "weight", "bias"):
        _check(bn[name], (128,), torch.float32, device)
    threshold, reset = cell["v_threshold"], cell["v_reset"]
    rest = 0. if reset is None else reset
    inv = torch.rsqrt(bn["running_var"] + float(bn["eps"]))
    tensors = (*packed, w, bn["running_mean"], inv, bn["weight"], bn["bias"])
    specs = [(tuple(x.shape), x.dtype) for x in tensors]
    count = shape[0] * 4096
    lib = _library(*torch.cuda.get_device_capability(device))

    @torch.no_grad()
    def forward():
        with torch.cuda.device(device):
            out = torch.empty((count,), device=device, dtype=torch.uint8)
            stream = torch.cuda.current_stream(device)
            for x, (size, dtype) in zip(tensors, specs):
                _check(x, size, dtype, device)
                x.record_stream(stream)
            status = lib.launch(*(x.data_ptr() for x in tensors), out.data_ptr(),
                                batch, steps, threshold, rest, reset is not None,
                                stream.cuda_stream)
            if status:
                raise RuntimeError(f"triple_conv_bn_if launch failed with CUDA error {status}")
            return out
    return forward


@torch.no_grad()
def benchmark(case, args, board):
    single = single_runner(case)
    runners = make_runners(case)
    methods = dict(separate=runners["separate"], fused=runners["fused"], single=single)
    reference = methods["separate"]()
    graphs, peaks = {}, {}
    for name, fn in methods.items():
        fn()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = fn()
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - base
        torch.testing.assert_close(y, reference, rtol=0, atol=0)
        del y
        if not args.profile:
            graphs[name], result = capture(fn)
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
            del result
    board.sample()
    if args.profile:
        with torch.cuda.profiler.profile():
            single()
            torch.cuda.synchronize()
        return
    result = _time(board, graphs, args)
    for name in methods:
        result["summary"][name]["eager_peak_extra_bytes"] = peaks[name]
    return dict(shape=case["shape"], steps=case["steps"], seed=case["seed"],
                epoch=case["epoch"], batch_index=case["batch_index"],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                packed_equal=True, packed_bytes=reference.numel(), tf32=False,
                rounds=args.rounds, pairs=args.pairs, target_duty=args.duty,
                graph_calls=INNER, peak_sampled_C=board.peak,
                scope="Frozen FP32 projection through output bits. Excludes nvcc, "
                      "invstd setup, graph setup and state carry. NVML includes pauses. "
                      "Eager peak excludes prepared inputs and graph pool.", **result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--device-index", type=int, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--rounds", type=int, default=19)
    p.add_argument("--pairs", type=int, default=0)
    p.add_argument("--seconds", type=float, default=.55)
    p.add_argument("--duty", type=float, default=.08)
    args = p.parse_args(argv)
    if (args.device_index < 0 or args.rounds < 1 or args.pairs < 0 or args.pairs % 2
            or not .05 <= args.duty <= .5 or not math.isfinite(args.seconds)
            or args.seconds < .5):
        p.error("invalid timing or physical device index")
    if args.profile:
        if args.output or args.pairs:
            p.error("profiling is independent of energy and timing")
    elif not args.output or args.output.exists() or args.output.suffix != ".json":
        p.error("choose a new JSON output")
    board = Board(args.device_index)
    try:
        board.attach()
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            result = benchmark(load_case(args.case), args, board)
        if not args.profile:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
