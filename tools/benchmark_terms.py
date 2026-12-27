# SPDX-License-Identifier: Apache-2.0
"""SEW ADD convolutions. Run python -m tools.benchmark_terms --output terms.json"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as F

from snngrow.experimental import PackedConv2d, packed_sigmoid, packed_terms_conv2d
from snngrow.experimental.terms import sum_current


# Terms, T, N, Cin, Cout, side, kernel, stride. Include both the small-image
# stem and later stages reached after an early spatial downsampling.
CASES = (
    (2, 3, 2, 64, 64, 32, 3, 1),
    (3, 3, 2, 128, 256, 16, 3, 2),
    (2, 3, 2, 64, 64, 8, 3, 1),
    (6, 4, 4, 256, 256, 8, 3, 1),
    (2, 3, 2, 512, 512, 4, 3, 1),
    (3, 3, 2, 128, 256, 8, 1, 2),
    (8, 3, 2, 256, 512, 4, 1, 2),
)
BACKENDS = ("separate", "auto")


def summarize(samples):
    center = median(samples)
    return dict(median_us=round(center, 3),
                mad_us=round(median(abs(v - center) for v in samples), 3),
                samples_us=[round(v, 3) for v in samples])


def measure(step, args):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for _ in range(args.warmup):
        for backend in BACKENDS:
            step(backend)
    torch.cuda.synchronize()
    samples = {k: {"cuda": [], "wall": []} for k in BACKENDS}
    for r in range(args.repeats):
        # Alternate AB and BA, timing both implementations in every round.
        for backend in BACKENDS if r % 2 == 0 else reversed(BACKENDS):
            begin = perf_counter_ns()
            start.record()
            for _ in range(args.inner):
                step(backend)
            stop.record()
            stop.synchronize()
            samples[backend]["wall"].append((perf_counter_ns() - begin) / (1000 * args.inner))
            samples[backend]["cuda"].append(start.elapsed_time(stop) * 1000 / args.inner)
    result = {k: {field: summarize(v) for field, v in data.items()}
              for k, data in samples.items()}
    result["separate_over_auto"] = {
        field: round(median(samples["separate"][field]) / median(samples["auto"][field]), 4)
        for field in ("cuda", "wall")
    }
    return result


def validate(terms, conv, dense, dy, train):
    # Confirm that 'auto' really selected the new path. Never publish a
    # separate-vs-separate result if the build lacks either CUDA kernel.
    with torch.no_grad():
        _, fused = sum_current(terms, conv, "auto")
        if not fused:
            raise RuntimeError("auto did not select fused ADD convolution")
    dense.requires_grad_()
    ref = F.conv2d(dense.flatten(0, 1), conv.weight, stride=conv.stride,
                   padding=conv.padding).reshape_as(dy)
    dw, dx = torch.autograd.grad(ref, (conv.weight, dense), dy)
    errors = {}
    for backend in BACKENDS:
        y, (got_dw, *got_dx) = train(backend)
        with torch.no_grad():
            def compare(a, b):
                torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
                return (a - b).abs().max().item()

            errors[backend] = dict(y=compare(y, ref), dw=compare(got_dw, dw),
                                   dx_by_term=[compare(g, dx) for g in got_dx])
    return errors


def run(case, args):
    count, t, n, ci, co, side, k, stride = case
    shape = (t, n, ci, side, side)
    conv = PackedConv2d(ci, co, k, stride=stride, padding=k // 2, bias=False,
                        device="cuda", backend="cuda")
    terms = []
    dense = torch.zeros(shape, device="cuda")
    for _ in range(count):
        v = args.rate - torch.rand(shape, device="cuda")
        dense.add_(v >= 0)
        terms.append(packed_sigmoid(v.requires_grad_(), backend="cuda"))
    # Stop at the actual packed input edges, so every branch gets its dX
    # and the reused inputs do not include surrogate work in the timings.
    params = (conv.weight, *(x._carrier for x in terms))
    size = side // stride
    dy = torch.randn(t, n, co, size, size, device="cuda") / 128

    def forward(backend):
        return packed_terms_conv2d(terms, conv, add_backend=backend)

    def train(backend):
        y = forward(backend)
        return y, torch.autograd.grad(y, params, dy)

    errors = validate(terms, conv, dense, dy, train)
    del dense
    with torch.no_grad():
        forward_times = measure(forward, args)
    train_times = measure(train, args)
    return dict(terms=count, shape=shape, output_channels=co, kernel=k, stride=stride,
                packed_bytes=sum(x.storage_nbytes for x in terms), auto_fused=True,
                max_abs_error_vs_dense=errors, forward=forward_times, train=train_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--inner", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rate", type=float, default=.15)
    args = parser.parse_args()
    if min(args.repeats, args.inner) < 1 or args.warmup < 0 or not 0 <= args.rate <= 1:
        parser.error("expected positive repeats/inner, nonnegative warmup and rate in [0, 1]")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        seed=args.seed, rate=args.rate, tf32=False, repeats=args.repeats,
        inner=args.inner, warmup=args.warmup,
        workload="FP32 bias-free packed ADD Conv2d, eager, prepacked [T,N,C,H,W]",
        forward="no_grad", train="forward + dW + dX for every term, no surrogate or optimizer",
        timing="alternating AB/BA, CUDA events and synchronized wall microseconds per call",
        reference="FP32 PyTorch conv2d on numeric sum, rtol=atol=2e-4",
        runs=[run(case, args) for case in CASES],
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
