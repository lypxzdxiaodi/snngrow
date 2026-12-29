# SPDX-License-Identifier: Apache-2.0
"""Compare packed 3x3 Tensor Core dWeight with a trusted P9.31 binary.

Run as python -m tools.benchmark_tc_dw. Both modules must be built for
the same Python, PyTorch and CUDA ABI. Loading --previous executes native
code. Use only a binary you built and trust. Expose one idle SM80+ device
and pass its physical NVML index. Times exclude input generation and packing.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path

import torch

from snngrow.experimental._backend import cuda_extension
from .benchmark_tc_conv import Board, SHAPES, _measure


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _versions(path):
    ext = cuda_extension()
    if ext is None or not hasattr(ext, "packed_tc_from_tiles_cuda"):
        raise RuntimeError("Build and install the current P9.32 extension first")
    current = Path(ext.__file__)
    hashes = {"previous": _digest(path), "new": _digest(current)}
    if path.samefile(current) or hashes["previous"] == hashes["new"]:
        raise ValueError("The previous and current extensions must differ")
    spec = importlib.util.spec_from_file_location("previous.snngrow_backend", path)
    if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ValueError("Expected a native extension")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    if (old is ext or not hasattr(old, "packed_tc_cuda")
            or hasattr(old, "packed_tc_from_tiles_cuda")):
        raise ValueError("Expected a P9.31 extension as --previous")
    return old, ext, hashes


def benchmark(previous, board):
    old, ext, hashes = _versions(previous)
    torch.manual_seed(931)
    rows = []
    for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        for w, s, t in SHAPES:
            c = 2048 // w
            sh = (128, c, w, w)
            g = torch.randn(128, c * s, w // s, w // s, device="cuda", dtype=dt)
            # Preserve the original benchmark's weight draw and hence its RNG sequence.
            torch.randn(c * s, c, 3, 3, device="cuda", dtype=dt)
            for n in (1, t):
                board.sample()
                data = [ext.pack_cuda(torch.rand(sh, device="cuda") < .8) for _ in range(n)]

                def go(module):
                    return module.packed_tc_cuda(data, g, sh, s, True)

                a, b = go(old), go(ext)
                if (a.dtype != torch.float32 or b.dtype != torch.float32
                        or a.shape != (c * s, c, 3, 3) or b.shape != a.shape
                        or not torch.isfinite(a).all().item()
                        or not torch.equal(a.view(torch.int32), b.view(torch.int32))):
                    raise AssertionError(f"dWeight mismatch for {name}, W={w}, S={s}, N={n}")
                # _measure calls its reference "torch". Both arms here use packed MMA.
                times = _measure({"torch": lambda: go(old), "new": lambda: go(ext)},
                                 11, board)["median_us"]
                us = {"previous": times["torch"], "new": times["new"]}
                rows.append(dict(dtype=name, width=w, stride=s, streams=n, bitwise_equal=True,
                                 median_us=us, speedup=us["previous"] / us["new"]))
                print(name, w, s, n, f"previous={us['previous']:.2f} us",
                      f"new={us['new']:.2f} us", flush=True)
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, sha256=hashes, rate=.8, frames=128, seed=931,
                rounds=11, calls=4, peak_C=board.peak, rows=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", required=True, type=Path,
                   help="absolute path to the trusted P9.31 snngrow_backend shared library")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device-index", type=int, default=0)
    args = p.parse_args(argv)
    if (not args.previous.is_absolute() or not args.previous.is_file()
            or not args.previous.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))):
        p.error("--previous must be an absolute path to an existing native extension")
    if (args.output.suffix != ".json" or args.output.exists()
            or not args.output.parent.is_dir() or args.device_index < 0):
        p.error("choose an unused .json output and nonnegative device index")
    board = Board(args.device_index)
    try:
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability()[0] < 8:
            p.error("expose one SM80+ GPU")
        board.attach()
        report = benchmark(args.previous, board)
        with args.output.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
