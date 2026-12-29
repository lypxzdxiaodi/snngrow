# SPDX-License-Identifier: Apache-2.0
"""Paced FP32 forward or dWeight board energy with prepared operands on one NVIDIA GPU.

CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --output energy.json
Use --device-index for the physical NVML index. The script verifies CUDA's UUID.
"""
import argparse
import ctypes as ct
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
from ._board_energy import cool, measure, ratio, summary


class Board:
    def __init__(self, index):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.dev = ct.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(self.dev)))
        self.peak = 0
        self.gfx = self.client("Graphics")
        if self.client("Compute")[0] or self.gfx[1] > 16 << 20:
            raise RuntimeError("Choose an idle GPU")
        self.energy()

    def check(self, rc):
        if rc:
            raise RuntimeError(f"NVML returned {rc}. Total energy and process queries are required")

    def client(self, kind):
        # Use only processInfo_v3's leading PID and resident bytes. Never
        # record process IDs. The host PID can differ in a container.
        query = getattr(self.lib, f"nvmlDeviceGet{kind}RunningProcesses_v3")
        count = ct.c_uint(8)
        buf = (ct.c_uint64 * 128)()
        self.check(query(self.dev, ct.byref(count), buf))
        if count.value > 1:
            raise RuntimeError("Multiple GPU clients")
        return (buf[0] & 0xffffffff, buf[1]) if count.value else (0, 0)

    def attach(self):
        props = torch.cuda.get_device_properties(0)
        uuid = ("GPU-" + str(props.uuid).removeprefix("GPU-")).encode()
        handle = ct.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid, ct.byref(handle)))
        if handle.value != self.dev.value:
            raise RuntimeError("CUDA_VISIBLE_DEVICES and NVML index disagree")
        torch.zeros(1, device="cuda")
        self.owner = self.client("Compute")[0]
        if not self.owner:
            raise RuntimeError("Missing compute client")
        if self.sample() >= 77:
            raise RuntimeError("Board too warm to start")

    def energy(self):
        e = ct.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.dev, ct.byref(e)))
        return e.value  # cumulative millijoules

    def sample(self):
        t = ct.c_uint()
        self.check(self.lib.nvmlDeviceGetTemperature(self.dev, 0, ct.byref(t)))
        self.peak = max(self.peak, t.value)
        if t.value >= 78:
            raise RuntimeError(f"Thermal limit reached ({self.peak} C). Retry once cool")
        if self.client("Compute")[0] != self.owner or self.client("Graphics") != self.gfx:
            raise RuntimeError("GPU clients changed during measurement")
        return t.value


INNER = 8


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8):
            warm = fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(INNER):
                output = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def window(board, graph, seconds, *, duty=1/3):
    return measure(board, graph.replay, seconds, calls=INNER, duty=duty)


def overlap_stats(counts, terms, stride=None):
    """Diagnostic on prepared dense reference counts, outside the timed path.

    The P9.14 full-plane kernels use eight threads per row, four rows per
    warp. An overlap anywhere in the halo disables the single-plane branch.
    Report the same geometry for all N as a fixed predictor, not a counter
    of actual instructions issued by other kernel layouts.
    """
    if stride is None:
        stride = max(1, terms - 1)
    overlap = counts >= 2
    rows = torch.nn.functional.pad(overlap.any(dim=-1), (1, 1))
    windows = rows.unfold(-1, 3 * stride + 3, 4 * stride)
    return dict(rate=counts.double().mean().item() / terms,
                overlap=overlap.double().mean().item(),
                no_overlap_four_rows=(~windows.any(dim=-1)).double().mean().item())


@torch.no_grad()
def case(board, n, terms, args, baseline=None):
    import snngrow_backend as ext
    stride = args.dw_stride or max(1, terms - 1)
    shape = n, 64, 32, 32
    x = torch.zeros(shape, device="cuda")
    packed, dense_terms = [], []
    for t in range(terms):
        # Consume an identical sequence of draws for either spike pattern
        # so weights are matched for a fixed seed and batch list.
        fresh = torch.rand(shape, device="cuda") < args.rate
        if t == 0 or not args.coincident:
            mask = fresh
        if args.include_merge and terms > 1:
            dense_terms.append(mask.float())
        packed.append(ext.pack_cuda(mask))
        x.add_(mask)
    stats_input = overlap_stats(x, terms, stride)
    weight = torch.randn(64 * stride, 64, 3, 3, device="cuda") / 24
    params = packed, weight, shape, (stride, stride), (1, 1), (1, 1), 1
    if args.dw:
        # Normalise dY by reduction length so FP32 reference error has
        # comparable scale across batches. Input counts stay integer.
        side = 32 // stride
        grad = torch.randn(n, weight.shape[0], side, side, device=x.device) / math.sqrt(n * side * side)

    def current(module):
        if args.dw:
            return module.packed_terms_dw_cuda(packed, grad, shape, (3, 3), *params[3:])
        if terms == 1:
            return module.packed_conv2d_cuda(packed[0], *params[1:])
        return module.packed_ordered_cuda(*params)

    ordered, a = capture(lambda: current(ext))
    if args.dw:
        dense, b = capture(lambda: torch.nn.grad.conv2d_weight(
            x, weight.shape, grad, stride=stride, padding=1))
    else:
        dense, b = capture(lambda: torch.nn.functional.conv2d(x, weight, stride=stride, padding=1))
    torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    if terms > 1 and not args.dw:
        assert torch.equal(a.view(torch.int32), ext.packed_terms_cuda(*params).view(torch.int32))
    key_main = "packed_dw" if args.dw else "ordered"
    names = (key_main, "dense")
    graphs = dict(zip(names, (ordered, dense)))
    if baseline is not None:
        prior, prev = capture(lambda: current(baseline))
        torch.testing.assert_close(a.view(torch.int32), prev.view(torch.int32), rtol=0, atol=0)
        graphs["prior"] = prior
        names = (*names, "prior")
    if args.include_merge and terms > 1:
        def merge_conv():
            combined = dense_terms[0] + dense_terms[1]
            if len(dense_terms) == 3:
                combined.add_(dense_terms[2])
            return torch.nn.functional.conv2d(combined, weight, stride=stride, padding=1)
        graphs["dense_merge"], merged = capture(merge_conv)
        torch.testing.assert_close(b, merged, rtol=0, atol=0)
        names = (*names, "dense_merge")
    if args.pair and terms == 2:
        msg = ext.encode_add_pair_cuda(*packed, x.numel())

        def split():
            planes = ext.decode_add_pair_cuda(msg, x.numel())
            return ext.packed_ordered_cuda(planes, *params[1:])

        def direct():
            return ext.packed_pair_conv2d_cuda(msg, weight, shape)

        def local():
            data = ext.encode_add_pair_cuda(*packed, x.numel())
            return ext.packed_pair_conv2d_cuda(data, weight, shape)

        for key, fn in (("split", split), ("direct", direct), ("encode_direct", local)):
            graphs[key], y = capture(fn)
            torch.testing.assert_close(a.view(torch.int32), y.view(torch.int32), rtol=0, atol=0)
            names = (*names, key)
    if args.indexed and terms == 2:
        indexed = ext.prepare_add_pair_cuda(*packed)

        def cached():
            return ext.prepared_pair_conv2d_cuda(indexed, weight, shape)

        def prepare():
            data = ext.prepare_add_pair_cuda(*packed)
            return ext.prepared_pair_conv2d_cuda(data, weight, shape)

        for key, fn in (("indexed", cached), ("prepare_conv", prepare)):
            graphs[key], y = capture(fn)
            torch.testing.assert_close(a.view(torch.int32), y.view(torch.int32), rtol=0, atol=0)
            names = (*names, key)
    trials = []
    for i in range(args.pairs):
        pair = {}
        # Rotate extra contestants so the middle position is not reserved
        # for the dense baseline in every paired block.
        off = (i // 2) % len(names)
        order = names[off:] + names[:off]
        for name in (order if i % 2 == 0 else order[::-1]):
            cool(board)
            pair[name] = window(board, graphs[name], args.seconds, duty=args.duty)
            print(name, pair[name], board.peak, flush=True)
        trials.append(pair)
    med = {k: round(median(r[k]["mJ_per_call"] for r in trials), 5) for k in names}
    saving = round(100 * (1 - med[key_main] / med["dense"]), 2)
    print(n, terms, med, saving, board.peak, flush=True)
    stats = {name: summary([r[name] for r in trials]) for name in names}
    factors = {name: ratio(stats[key_main], stats[name]) for name in names if name != key_main}
    return dict(batch=n, terms=terms, stride=stride, out_channels=weight.shape[0],
                input_stats=stats_input, median_mJ_per_call=med, summary=stats,
                **{key_main + "_over": factors},
                reduction_percent=saving, trials=trials)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=1.20)
    parser.add_argument("--duty", type=float, default=1/3, help="target duty fraction in [0.05, 0.5]")
    parser.add_argument("--rate", type=float, default=.8)
    parser.add_argument("--batches", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--streams", type=int, nargs="+", choices=(1, 2, 3), default=[2, 3],
                        help="ordered ADD stream counts. One tests a single packed Conv2d")
    parser.add_argument("--coincident", action="store_true", help="reuse the first mask on every stream")
    parser.add_argument("--include-merge", action="store_true", help="also time summing dense input streams")
    parser.add_argument("--pair", action="store_true",
                        help="time split, direct and encode + direct compressed ADD for two streams")
    parser.add_argument("--indexed", action="store_true",
                        help="time prepared two-stream masks with and without construction")
    parser.add_argument("--baseline", type=Path,
                        help="trusted ABI-compatible prior CUDA extension for paired replay")
    parser.add_argument("--dw", action="store_true",
                        help="time packed and dense dWeight for 2 streams (stride 1) or 3 (stride 2)")
    parser.add_argument("--dw-stride", type=int, choices=(1, 2),
                        help="fix dWeight geometry across stream counts: stride 1 (64 outputs) or 2 (128)")
    args = parser.parse_args(argv)
    if args.dw_stride and not args.dw:
        parser.error("--dw-stride requires --dw")
    if args.dw and (1 in args.streams or args.include_merge or args.pair or args.indexed):
        parser.error("--dw supports two or three streams without --include-merge, --pair or --indexed")
    if len(set(args.streams)) != len(args.streams):
        parser.error("duplicate stream count")
    if not 0 <= args.rate <= 1 or not .05 <= args.duty <= .5 or min(args.batches) <= 0:
        parser.error("invalid rate, duty, or batch size")
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('Choose a new JSON output file')
    if not math.isfinite(args.seconds) or args.pairs < 2 or args.pairs % 2 or args.seconds < .5:
        parser.error("Choose an even pair count >=2 and windows >=0.5 s")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
    board = Board(args.device_index)
    try:
        board.attach()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(914)
        data = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    fp32=True, tf32=False, rate=args.rate, pair=args.pair, indexed=args.indexed,
                    coincident=args.coincident, target_duty=args.duty, seed=914, graph_calls=INNER,
                    min_seconds=args.seconds, pairs=args.pairs,
                    static_graphics_bytes=board.gfx[1],
                    counter="nvmlDeviceGetTotalEnergyConsumption",
                    operation="dWeight" if args.dw else "forward",
                    scope=("paced, gross GPU board, prepared dWeight, no idle subtraction" if args.dw else
                           "paced, gross GPU board, prepared forward, no idle subtraction"),
                    results=[])
        for n in args.batches:
            for terms in args.streams:
                data["results"].append(case(board, n, terms, args, baseline))
                data["peak_sampled_C"] = board.peak
                args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                time.sleep(.8)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
