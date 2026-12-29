# SPDX-License-Identifier: Apache-2.0
"""Measure packed 3x3 dWeight on one idle SM80+ GPU against two cuDNN layouts.

Use python -m tools.benchmark_tc_channel --output dw.json. Optionally pass
--previous with the absolute path of a trusted ABI-compatible P9.32 binary.
This executes native code. All paths start with prepared operands, excluding
both dense conversion and packed IF production. Each graph replays four calls.
"""
import argparse
import importlib.machinery
import importlib.util
import json
from pathlib import Path

import torch

from snngrow.experimental._backend import cuda_extension
from .benchmark_sew_precision import _flags
from .benchmark_tc_conv import Board, SHAPES, _compare, _measure
from .benchmark_tc_dw import _digest


class _CoolBoard(Board):
    def sample(self):
        t = super().sample()
        if t >= 70:
            raise RuntimeError("GPU reached 70 C, stop and retry once cool")
        return t


def _versions(path):
    ext = cuda_extension()
    if not all(hasattr(ext, k) for k in ("packed_tc_channel_conv_cuda",
                                         "packed_tc_channel_if_cuda", "packed_tc_cuda")):
        raise RuntimeError("build the P9.33 extension first")
    current = Path(ext.__file__)
    hashes = {"tensorcore": _digest(current)}
    if path is None:
        return ext, None, hashes
    hashes["previous"] = _digest(path)
    if path.samefile(current) or hashes["previous"] == hashes["tensorcore"]:
        raise ValueError("the previous and current extensions must differ")
    spec = importlib.util.spec_from_file_location("previous.snngrow_backend", path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ValueError("expected a native extension")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    if (old is ext or not hasattr(old, "packed_tc_cuda") or not hasattr(old, "packed_tc_if_cuda")
            or hasattr(old, "packed_tc_channel_conv_cuda")):
        raise ValueError("expected a P9.32 extension as --previous")
    return ext, old, hashes


def _case(ext, old, events, grad, stride):
    shape = tuple(events[0].shape)
    weight = (grad.size(1), shape[1], 3, 3)
    bits = [ext.pack_cuda(x) for x in events]
    dense = sum(x.to(grad.dtype) for x in events)
    nhwc = dense.contiguous(memory_format=torch.channels_last)
    dy = grad.contiguous(memory_format=torch.channels_last)
    dw = torch.nn.grad.conv2d_weight
    ops = {
        "torch": lambda: dw(dense, weight, grad, stride, 1),
        "channels_last": lambda: dw(nhwc, weight, dy, stride, 1),
        "tensorcore": lambda: ext.packed_tc_cuda(bits, grad, shape, stride, True),
    }
    if old is not None:
        ops["previous"] = lambda: old.packed_tc_cuda(bits, grad, shape, stride, True)
    if len(events) == 1 and stride == 1:
        # One IF step with a zero initial voltage and 0/1 currents copies
        # the original events into the exact format used between layers.
        tiles = ext.packed_tc_channel_if_cuda(dense.unsqueeze(0), False)[0]
        ops["native_channels"] = lambda: ext.packed_tc_channel_conv_cuda(tiles, grad, True)
    elif stride == 1:
        counts = ext.packed_tc_tiles_cuda(bits, shape)
        ops["counted_channels"] = lambda: ext.packed_tc_channel_conv_cuda(counts, grad, True)
    return ops, weight


def _check(ops, shape):
    current = ops["tensorcore"]()
    dense = ops["channels_last"]()
    if current.shape != shape or current.dtype != torch.float32 or not current.isfinite().all():
        raise AssertionError("invalid spatial packed dWeight")
    exact = {}
    errors = {"tensorcore": _compare(dense, current)}
    for name in ("previous", "native_channels", "counted_channels"):
        if name in ops:
            other = ops[name]()
            if (other.shape != shape or other.dtype != current.dtype or not torch.equal(
                    current.view(torch.int32), other.view(torch.int32))):
                raise AssertionError(f"{name} disagrees bitwise with spatial packed dWeight")
            exact[name] = True
            errors[name] = _compare(dense, other)
    return exact, errors


def benchmark(args, board):
    ext, old, hashes = _versions(args.previous)
    torch.manual_seed(931)
    rows = []
    with _flags(False):
        for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            for w, s, t in SHAPES:
                c = 2048 // w
                shape = (128, c, w, w)
                grad = torch.randn(128, c * s, w // s, w // s, device="cuda", dtype=dtype)
                # Keep the previous benchmark's RNG sequence for the paired cases.
                torch.randn(c * s, c, 3, 3, device="cuda", dtype=dtype)
                for n in (1, t):
                    board.sample()
                    events = [torch.rand(shape, device="cuda") < args.rate for _ in range(n)]
                    ops, weight = _case(ext, old, events, grad, s)
                    exact, errors = _check(ops, weight)
                    result = _measure(ops, args.rounds, board)
                    rows.append(dict(dtype=name, width=w, stride=s, streams=n,
                                     bitwise_equal=exact, relative_l2_vs_channels_last=errors,
                                     **result))
                    print(name, w, s, n, result["median_us"], flush=True)
                    del ops, events
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), sha256=hashes,
                rate=args.rate, frames=128, seed=931, rounds=args.rounds, calls=4,
                peak_C=board.peak, rows=rows,
                scope="Prepared dWeight inputs. relative_l2 uses torch NCHW as reference. "
                      "bitwise_equal uses current spatial tensorcore as reference. "
                      "Missing keys denote untested paths.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--previous", type=Path, help="absolute path to a trusted P9.32 extension")
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--rate", type=float, default=.8)
    args = p.parse_args(argv)
    path = args.previous
    if path is not None and (not path.is_absolute() or not path.is_file() or
                             not path.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))):
        p.error("--previous requires an absolute path to an existing native extension")
    if (not 3 <= args.rounds <= 99 or not 0 < args.rate <= 1 or args.device_index < 0
            or args.output.suffix != ".json" or args.output.exists()
            or not args.output.parent.is_dir()):
        p.error("invalid settings or unavailable output file")
    board = _CoolBoard(args.device_index)
    try:
        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8
                or not torch.backends.cudnn.is_available()):
            p.error("expose one SM80+ GPU with cuDNN")
        board.attach()
        report = benchmark(args, board)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, allow_nan=False, indent=2)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
