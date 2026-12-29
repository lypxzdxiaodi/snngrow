# SPDX-License-Identifier: Apache-2.0
"""Compare saved-state IF + training BN backward on a packed SEW projection.

Use the private four-step cache from tools.benchmark_real_triple. The forward
and the seeded spike cotangent are shared, outside timing. No gradient of the
last state or initial state, no PLIF, no convolution backward and no SGD.
Linux with nvcc only. The fused runner is a local VJP, not an autograd layer.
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
from .benchmark_single_triple import _check
from .benchmark_tile_energy import Board, INNER, capture


@lru_cache(maxsize=None)
def _library(major, minor):
    with TemporaryDirectory() as tmp:
        so = Path(tmp) / "fusion.so"
        src = Path(__file__).with_name("_sew_fusion.cu")
        subprocess.run(["nvcc", "-std=c++17", "-O3", f"-arch=sm_{major}{minor}",
                        "--shared", "-Xcompiler=-fPIC", "-cudart=shared",
                        str(src), "-o", str(so)], check=True)
        lib = ct.CDLL(str(so))
    lib.backward.argtypes = ([ct.c_void_p] * 11 + [ct.c_int] * 2
                             + [ct.c_float] * 3 + [ct.c_int] * 2 + [ct.c_void_p])
    lib.backward.restype = ct.c_int
    return lib


def _geometry(shape):
    if (len(shape) != 5 or shape[0] != 4 or tuple(shape[-2:]) != (16, 16)
            or not 1 <= shape[1] <= 32 or not 1 <= shape[2] <= 65535):
        raise ValueError("expected contiguous [4,N,C,16,16], N <= 32")
    return shape[1], shape[2]


@torch.no_grad()
def prepare(x, bn, cell, ds):
    """Run one shared training forward. Inputs must remain alive for replay."""
    import snngrow_backend as ext

    shape, device = tuple(x.shape), x.device
    n, c = _geometry(shape)
    _check(x, shape, torch.float32, device)
    _check(ds, shape, torch.float32, device)
    for key in ("weight", "bias", "running_mean", "running_var"):
        _check(bn[key], (c,), torch.float32, device)
    gamma, beta, eps = bn["weight"], bn["bias"], bn["eps"]
    rm, rv = bn["running_mean"].clone(), bn["running_var"].clone()
    flat = x.flatten(0, 1)
    norm, mean, inv, reserve, impl = torch.ops.aten._batch_norm_impl_index(
        flat, gamma, beta, rm, rv, True, .1, eps, torch.backends.cudnn.enabled)
    threshold, reset = cell["v_threshold"], cell["v_reset"]
    alpha, detach = cell["alpha"], cell["detach_reset"]
    bits, _, voltage, _ = ext.temporal_forward_cuda(
        norm.view_as(x), None, None, None, None, False, threshold, reset, True, False)

    def separate():
        dy = ext.temporal_backward_cuda(
            voltage, None, None, None, None, ds, None, False, threshold, reset,
            alpha, detach, True, False, False, False, False)[0]
        dx, dg, db = torch.ops.aten._batch_norm_impl_index_backward(
            impl, flat, dy.flatten(0, 1), gamma, rm, rv, mean, inv,
            True, eps, [True, True, True], reserve)
        return dx.view_as(x), dg, db

    lib = _library(*torch.cuda.get_device_capability(device))
    inputs = x, voltage, bits, ds, mean, inv, gamma
    specs = [(shape, torch.float32)] * 4 + [((c,), torch.float32)] * 3
    specs[2] = ((x.numel() // 8,), torch.uint8)

    def fused():
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            for a, (size, dtype) in zip(inputs, specs):
                _check(a, size, dtype, device)
                a.record_stream(stream)
            dx = torch.empty_like(x)
            dg, db = torch.empty_like(gamma), torch.empty_like(gamma)
            scratch = x.new_empty((c, n, 2))
            buffers = (*inputs, scratch, dx, dg, db)
            status = lib.backward(*(a.data_ptr() for a in buffers),
                                  n, c, alpha, threshold, 0. if reset is None else reset,
                                  reset is not None, detach, stream.cuda_stream)
            if status:
                raise RuntimeError(f"IF/BN backward failed with CUDA error {status}")
            return dx, dg, db
    return dict(separate=separate, fused=fused), bits, impl


def _errors(ref, value):
    errors = {}
    for name, a, b in zip(("dCurrent", "dGamma", "dBeta"), ref, value):
        v = a.double()
        error = (b.double() - v).abs()
        denom = v.norm().item()
        peak = error.max().item()
        rel = error.norm().item() / denom if denom else None
        if not math.isfinite(peak) or (rel if rel is not None else peak) > 2e-5:
            raise AssertionError(f"{name}: peak={peak}, relative_l2={rel}")
        errors[name] = dict(max_abs=peak, relative_l2=rel)
    return errors


@torch.no_grad()
def benchmark(case, args, board):
    import snngrow_backend as ext

    steps, shape = case["steps"], case["shape"]
    if steps != 4 or shape[0] % steps or not 1 <= shape[0] // steps <= 32:
        raise ValueError("expected four steps and up to 32 images")
    current = ext.packed_ordered_cuda(
        case["packed"], case["weight"], shape, (2, 2), (1, 1), (1, 1), 1)
    x = current.unflatten(0, (steps, -1))
    ds = torch.randn(x.shape, device=x.device, dtype=torch.float32,
                     generator=torch.Generator(device=x.device).manual_seed(928))
    methods, bits, impl = prepare(x, case["bn"], case["cell"], ds)
    ref = methods["separate"]()
    errors = _errors(ref, methods["fused"]())
    graphs, peaks = {}, {}
    for name, fn in methods.items():
        fn()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        peaks[name] = torch.cuda.max_memory_allocated() - base
        _errors(ref, out)
        del out
        if not args.profile:
            graphs[name], result = capture(fn)
            _errors(ref, result)
            del result
    board.sample()
    if args.profile:
        with torch.cuda.profiler.profile():
            for fn in methods.values():
                fn()
                torch.cuda.synchronize()
        return
    result = _time(board, graphs, args)
    for name in methods:
        result["summary"][name]["eager_peak_extra_bytes"] = peaks[name]
    return dict(shape=x.shape, seed=case["seed"], epoch=case["epoch"],
                batch_index=case["batch_index"], torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), tf32=False, bn_impl=impl,
                packed_spike_bytes=bits.numel(), error_vs_separate=errors,
                rounds=args.rounds, pairs=args.pairs, target_duty=args.duty,
                graph_calls=INNER, peak_sampled_C=board.peak,
                scope="FP32 IF surrogate and training BN backward only. "
                      "Shared ordered current, saved voltages, forward bits and fixed cotangent. "
                      "No dWeight, dInput of convolution or SGD. NVML includes pauses. "
                      "Eager peak excludes prepared inputs and graph pool.", **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rounds", type=int, default=19)
    parser.add_argument("--pairs", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=.55)
    parser.add_argument("--duty", type=float, default=.08)
    args = parser.parse_args(argv)
    if (args.device_index < 0 or args.rounds < 1 or args.pairs < 0 or args.pairs % 2
            or not .05 <= args.duty <= .5 or not math.isfinite(args.seconds)
            or args.seconds < .5):
        parser.error("invalid timing or device index")
    if args.profile:
        if args.output or args.pairs:
            parser.error("profiling must run separately")
    elif not args.output or args.output.exists() or args.output.suffix != ".json":
        parser.error("choose a new JSON output")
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
