# SPDX-License-Identifier: Apache-2.0
"""Compare packed convolution tiles on the shapes reached by CIFAR ResNets."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import conv2d

from snngrow.experimental import PackedConv2d, PackedSpikes, packed_terms_conv2d
from snngrow.experimental._backend import cuda_extension

# H=W, Cin, Cout, number of terms, kernel, stride
CASES = ((32, 3, 64, 1, 3, 1), (32, 64, 64, 1, 3, 1), (32, 64, 64, 2, 3, 1),
         (32, 64, 128, 1, 3, 2), (32, 64, 128, 3, 3, 2), (32, 64, 128, 3, 1, 2),
         (16, 128, 128, 1, 3, 1), (16, 128, 128, 2, 3, 1),
         (16, 128, 256, 1, 3, 2), (16, 128, 256, 3, 3, 2),
         (16, 128, 256, 3, 1, 2), (8, 256, 256, 1, 3, 1),
         (8, 256, 256, 2, 3, 1), (8, 256, 512, 1, 3, 2),
         (8, 256, 512, 3, 3, 2), (8, 256, 512, 3, 1, 2),
         (4, 512, 512, 1, 3, 1), (4, 512, 512, 2, 3, 1))

PROJECTIONS = ((32, 64, 128, 1, 1, 2), (16, 128, 256, 1, 1, 2), (8, 256, 512, 1, 1, 2))


@torch.no_grad()
def case(args, batch, spec, baseline=None):
    side, ci, co, terms, k, stride = spec
    model = PackedConv2d(ci, co, k, stride=stride, padding=k // 2,
                         device="cuda", bias=False, backend="cuda")
    inputs, dense = [], torch.zeros(batch, ci, side, side, device="cuda")
    shared = None
    for _ in range(terms):
        # Consume the same random draws for matched independent and
        # coincident runs. Pack each term separately in both cases.
        x = torch.rand_like(dense) < args.rate
        if shared is None:
            shared = x
        elif args.coincident:
            x = shared
        elif args.shared_channels:
            # Repeat inside each 16-channel tile so the previous whole-tile
            # equality check cannot accept a partially shared block.
            dst = x.view(batch, -1, 16, side, side)
            src = shared.view_as(dst)
            dst[:, :, :args.shared_channels].copy_(src[:, :, :args.shared_channels])
            del dst, src
        elif args.shared_rows:
            x[:, :, :args.shared_rows].copy_(shared[:, :, :args.shared_rows])
        inputs.append(PackedSpikes.from_bool(x))
        dense.add_(x)
        del x
    del shared

    dw = args.operation == "dw"
    payloads = [x._data for x in inputs]
    params = (model.stride, model.padding, model.dilation, 1)
    if dw:
        dy = torch.randn(batch, co, side // stride, side // stride, device="cuda")
        dy.mul_(stride / (side * batch ** .5))

    def raw(extension):
        if dw:
            op = extension.packed_conv2d_dw_cuda if terms == 1 else extension.packed_terms_dw_cuda
            return op(payloads[0] if terms == 1 else payloads, dy, tuple(dense.shape),
                      (k, k), *params)
        op = extension.packed_conv2d_cuda if terms == 1 else extension.packed_terms_cuda
        if terms > 1 and args.counted and (extension is not baseline or args.baseline_counted):
            op = extension.packed_counted_cuda
        if terms > 1 and args.ordered and (extension is not baseline or args.baseline_ordered):
            op = extension.packed_ordered_cuda
        return op(payloads[0] if terms == 1 else payloads, model.weight, tuple(dense.shape),
                  *params)

    def packed():
        if dw:
            return raw(cuda_extension())
        if terms == 1:
            return model(inputs[0])
        mode = "ordered" if args.ordered else "counted" if args.counted else "fused"
        return packed_terms_conv2d(inputs, model, add_backend=mode)

    def reference():
        if dw:
            return torch.nn.grad.conv2d_weight(dense, model.weight.shape, dy,
                                               stride=stride, padding=k // 2)
        return conv2d(dense, model.weight, stride=stride, padding=k // 2)

    y = packed()
    target = reference()
    torch.testing.assert_close(y, target, atol=2e-4, rtol=2e-4)
    err = (y - target).abs().max().item()
    digest = hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()
    funcs = {"torch": reference, "packed": packed}
    delta = None
    if baseline is not None:
        new = cuda_extension()
        torch.testing.assert_close(raw(new), y, atol=0, rtol=0)
        prior = raw(baseline)
        torch.testing.assert_close(prior, target, atol=2e-4, rtol=2e-4)
        if args.baseline_ordered or args.baseline_counted:
            torch.testing.assert_close(prior, y, atol=0, rtol=0)
        if args.training_tiles and not torch.equal(prior.view(torch.int32), y.view(torch.int32)):
            raise AssertionError("packed weight gradient differs from the prior extension")
        delta = (prior - y).abs().max().item()
        del prior
        funcs = {"torch": reference, "packed": lambda: raw(new), "baseline": lambda: raw(baseline)}
    del y, target
    times = {name: {"event_us": [], "wall_us": []} for name in funcs}
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for fn in funcs.values():
        for _ in range(3):
            fn()
    order = list(funcs)
    rng = random.Random(args.seed)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for name in order:
            fn = funcs[name]
            torch.cuda.synchronize()
            then = perf_counter_ns()
            start.record()
            for _ in range(args.inner):
                fn()
            stop.record()
            stop.synchronize()
            times[name]["wall_us"].append((perf_counter_ns() - then) / 1000 / args.inner)
            times[name]["event_us"].append(start.elapsed_time(stop) * 1000 / args.inner)
    for result in times.values():
        result["median_us"] = median(result["event_us"])
        result["wall_median_us"] = median(result["wall_us"])
    return dict(batch=batch, side=side, ci=ci, co=co, terms=terms, kernel=k, stride=stride,
                max_abs_error=err, max_abs_change=delta, output_sha256=digest, times=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--operation", choices=("forward", "dw"), default="forward")
    routes = parser.add_mutually_exclusive_group()
    routes.add_argument("--ordered", action="store_true", help="compare equivalent ordered ADD tiles")
    routes.add_argument("--counted", action="store_true",
                        help="measure bit-counted ADD against the original conditional-add baseline")
    parser.add_argument("--baseline-ordered", action="store_true",
                        help="compare to the earlier ordered kernel with the same gate order")
    parser.add_argument("--baseline-counted", action="store_true",
                        help="call the earlier counted kernel instead of the independent-gates kernel")
    parser.add_argument("--many-side", type=int, choices=(16, 32), default=32)
    parser.add_argument("--many-streams", action="store_true",
                        help="measure stride 1/2 sums with 3, 4, 6 and 8 bitstreams")
    parser.add_argument("--training-tiles", action="store_true",
                        help="exercise two- and three-stream dW tiles at 32, 16 and 8. "
                             "Require identical FP32 bits when a prior extension is supplied")
    parser.add_argument("--wide-only", action="store_true",
                        help="only test the two 32x32 multi-stream spatial convolutions")
    parser.add_argument("--dual-only", action="store_true",
                        help="isolate the 32x32, 64-to-64 two-stream 3x3 case")
    parser.add_argument("--include-single", action="store_true",
                        help="also benchmark the 64-to-64 single-stream control with --wide-only")
    parser.add_argument("--rate", type=float, default=.2)
    pattern = parser.add_mutually_exclusive_group()
    pattern.add_argument("--coincident", action="store_true",
                         help="repeat the same spike mask across all residual streams")
    pattern.add_argument("--shared-channels", type=int, default=0,
                         help="tie the first 1-15 channels per 16 in --wide-only cases")
    pattern.add_argument("--shared-rows", type=int, default=0,
                         help="tie the first 1-31 rows of --wide-only cases")
    parser.add_argument("--seed", type=int, default=9121)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path,
                        help="trusted earlier snngrow_backend binary for paired native measurements")
    args = parser.parse_args()
    if args.dual_only:
        if args.include_single or args.many_streams:
            parser.error("--dual-only cannot include other stream counts")
        args.wide_only = True
    if args.baseline_ordered and not (args.baseline and args.ordered):
        parser.error("baseline-ordered requires both --baseline and --ordered")
    if args.training_tiles and (args.operation != "dw" or args.wide_only or args.many_streams):
        parser.error("--training-tiles requires --operation dw without other shape filters")
    if args.baseline_counted and not (args.baseline and args.counted):
        parser.error("baseline-counted requires both --baseline and --counted")
    if (args.counted or args.ordered) and args.operation != "forward":
        parser.error("--ordered and --counted only affect forward")
    if min(args.inner, args.repeats, *args.batches) < 1 or not 0 <= args.rate <= 1:
        parser.error("expected positive iteration counts, batch sizes and rate in [0,1]")
    if args.include_single and (not args.wide_only or args.many_streams):
        parser.error("--include-single requires --wide-only without --many-streams")
    if not (0 <= args.shared_channels < 16 and 0 <= args.shared_rows < 32):
        parser.error("partial masks require 0-15 shared channels or 0-31 shared rows")
    if (args.shared_channels or args.shared_rows) and (not args.wide_only or args.many_streams):
        parser.error("partial masks require --wide-only without --many-streams")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    baseline = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        if baseline is cuda_extension():
            raise RuntimeError("expected two distinct extension builds")
    specs = CASES + PROJECTIONS if args.operation == "dw" else CASES
    if args.wide_only:
        specs = [s for s in specs if s[0] == 32 and s[3] > 1 and s[4] == 3]
    if args.dual_only:
        specs = [s for s in specs if s[3] == 2]
    if args.many_streams:
        ci = 2048 // args.many_side
        specs = [(args.many_side, ci, ci * stride, n, 3, stride)
                 for stride in (1, 2) for n in (3, 4, 6, 8)]
    if args.training_tiles:
        specs = [s for s in specs if s[0] >= 8 and s[3] in (2, 3)]
    if args.include_single:
        # Run last so toggling this control never changes an earlier
        # multi-stream input or its weights for the first batch.
        specs.append((32, 64, 64, 1, 3, 1))
    runs = [case(args, b, spec, baseline) for b in args.batches for spec in specs]
    report = dict(batch="T*N", rate=args.rate, coincident=args.coincident, seed=args.seed, dtype="FP32", tf32=False,
                  include_single=args.include_single, dual_only=args.dual_only,
                  shared_channels=args.shared_channels, shared_rows=args.shared_rows,
                  training_tiles=args.training_tiles, operation=args.operation,
                  ordered=args.ordered, timing="interleaved with prepared operands",
                  native_pair=bool(baseline), counted=args.counted, baseline_counted=args.baseline_counted,
                  baseline_ordered=args.baseline_ordered, repeats=args.repeats, inner=args.inner, runs=runs)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
