#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Short CUDA benchmark. Run with python -m tools.benchmark_packed from the checkout.

Time eager calls on the current stream. MAD is the median absolute deviation
of the per-call times. The training paths start from identical bool inputs.
Peak deltas count live PyTorch CUDA allocations above the pre-call baseline,
excluding allocator reserves and allocations outside the PyTorch allocator.
"""
import argparse
import json
from statistics import median

import torch
import torch.nn.functional as F

import snngrow_backend
from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import PackedSpikes, packed_conv2d, packed_linear, packed_sigmoid


def measure(fn, args, peak=False):
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    stats = {}
    if peak:
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        stats["peak_delta_bytes"] = torch.cuda.max_memory_allocated() - baseline

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(args.repeats):
        start.record()
        for _ in range(args.inner):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / args.inner)
    center = median(samples)
    stats.update(median_us=center, mad_us=median(abs(t - center) for t in samples))
    return stats


def weights(*shape):
    # Dyadic weights keep the pre-threshold sums exact, including ties at 0.
    return torch.randint(-8, 9, shape, device="cuda").float() / 64


@torch.no_grad()
def forward(args, conv, classifier=False):
    if conv:
        shape, w = (8, 16, 16, 16), weights(32, 16, 3, 3)
    elif classifier:
        shape, w = (8, 8192), weights(10, 8192)
    else:
        shape, w = (256, 512), weights(256, 512)
    v = torch.rand(shape, device="cuda") - (1 - args.rate)
    x = v >= 0
    dense = x.float()
    packed = PackedSpikes.from_bool(x)
    if conv:
        ref = lambda a: F.conv2d(a, w, padding=1)
        op = lambda a: packed_conv2d(a, w, padding=1, backend="cuda")
    else:
        ref = lambda a: F.linear(a, w)
        op = lambda a: packed_linear(a, w, backend="cuda")

    calls = {
        "fp32": lambda: ref(dense),
        "bool_to_fp32_and_op": lambda: ref(x.float()),
        "prepacked": lambda: op(packed),
        "bool_pack_and_op": lambda: op(PackedSpikes.from_bool(x)),
    }
    if not conv:
        # The raw CUTLASS kernel consumes [K, N]. Exclude the transpose
        # copy here and expose the cost of preparing it separately.
        wt = w.t().contiguous()
        calls["cutlass_bool_pretransposed"] = lambda: snngrow_backend.spike_gemm_cuda(x, wt)
        calls["cutlass_bool_and_transpose"] = lambda: snngrow_backend.spike_gemm_cuda(x, w.t())
    conversions = {
        "pack": lambda: PackedSpikes.from_bool(x),
        "threshold_pack": lambda: packed_sigmoid(v, backend="cuda"),
        "threshold_then_pack": lambda: PackedSpikes.from_bool(v >= 0),
    }
    expected = ref(dense)
    for fn in calls.values():
        torch.testing.assert_close(fn(), expected, atol=1e-5, rtol=1e-5)
    for fn in conversions.values():
        torch.testing.assert_close(fn().unpack(), x)
    torch.testing.assert_close(packed.unpack(), x)
    calls.update(conversions, unpack=packed.unpack)
    return {
        "input": shape, "weight": list(w.shape), "actual_rate": x.float().mean().item(),
        "packed_bytes": packed.storage_nbytes,
        "timings": {name: measure(fn, args) for name, fn in calls.items()},
    }


def train(args):
    # One conv -> hard spike with sigmoid derivative -> linear, no optimizer.
    x = torch.rand((8, 16, 16, 16), device="cuda") < args.rate
    wc = weights(32, 16, 3, 3).requires_grad_()
    wl = weights(10, 32 * 16 * 16).requires_grad_()
    dy = weights(8, 10)
    sigmoid = Sigmoid(spike_out=False)

    def step(packed):
        if packed:
            v = packed_conv2d(PackedSpikes.from_bool(x), wc, padding=1, backend="cuda")
            s = packed_sigmoid(v, backend="cuda").flatten(1)
            y = packed_linear(s, wl, backend="cuda")
        else:
            v = F.conv2d(x.float(), wc, padding=1)
            y = F.linear(sigmoid(v).flatten(1), wl)
        return y.detach(), *torch.autograd.grad(y, (wc, wl), dy)

    torch.testing.assert_close(step(True), step(False), atol=2e-5, rtol=1e-4)
    return {
        "input": list(x.shape), "conv_weight": list(wc.shape), "linear_weight": list(wl.shape),
        "fp32_from_bool": measure(lambda: step(False), args, peak=True),
        "packed_from_bool": measure(lambda: step(True), args, peak=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--inner", type=int, default=3, help="calls per timed sample")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.rate <= 1 or min(args.repeats, args.inner) < 1 or args.warmup < 0:
        parser.error("rate must be in [0, 1], repeats and inner positive, warmup nonnegative")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "tf32": False, "settings": vars(args),
        "linear": forward(args, conv=False), "conv2d": forward(args, conv=True),
        "classifier": forward(args, conv=False, classifier=True),
    }
    if not args.skip_training:
        report["conv_sigmoid_linear_forward_backward"] = train(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
