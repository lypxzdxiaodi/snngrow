# SPDX-License-Identifier: Apache-2.0
"""Forward-only CUDA comparisons. python -m tools.benchmark_spatial --output spatial.json"""
import argparse
import json
import math
from functools import reduce
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as F

from snngrow.experimental import (
    PackedSpikes, encode_latency, encode_rate, encode_static,
    packed_adaptive_avg_pool2d, packed_adaptive_max_pool2d, packed_residual_many,
)


def nbytes(x):
    return x.storage_nbytes if isinstance(x, PackedSpikes) else x.numel() * x.element_size()


def verify(name, variants, generators):
    # The first implementation is the dense PyTorch oracle. Pack the oracle
    # once outside measurement, including the unused bits of the final byte.
    expected = variants["torch"][0]()
    if name == "adaptive_max":
        expected = expected.bool()
    binary = expected.dtype == torch.bool
    if binary:
        bits = PackedSpikes.from_bool(expected).payload
    error = 0.
    for label, (fn, _) in variants.items():
        if label == "torch":
            continue
        out = fn()
        if binary:
            if isinstance(out, PackedSpikes):
                assert out.shape == expected.shape
                torch.testing.assert_close(out.unpack(), expected)
                out = out.payload
            torch.testing.assert_close(out, bits, atol=0, rtol=0)
        else:
            torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
            error = max(error, (out - expected).abs().max().item())
    if generators:
        for gen in generators[1:]:
            torch.testing.assert_close(gen.get_state(), generators[0].get_state())
    return dict(output_shape=list(expected.shape), exact_bits=binary,
                max_abs_error=error, matching_rng_state=True if generators else None)


def summary(values, work):
    mid = median(values)
    return dict(median_us=round(mid, 3), mad_us=round(median(abs(x - mid) for x in values), 3),
                samples_us=[round(x, 3) for x in values], calls_per_s=round(1e6 / mid, 1),
                giga_elements_per_s=round(work / (1000 * mid), 4))


def measure(name, shape, work, variants, args, generators=()):
    check = verify(name, variants, generators)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    for _ in range(args.warmup):
        for fn, _ in variants.values():
            fn()
    torch.cuda.synchronize()
    metrics = {}
    for label, (fn, input_bytes) in variants.items():
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = fn()
        torch.cuda.synchronize()
        metrics[label] = dict(input_bytes=input_bytes, output_bytes=nbytes(result),
                              peak_delta_bytes=torch.cuda.max_memory_allocated() - base)
        del result
    samples = {k: {"cuda": [], "wall": []} for k in variants}
    order = list(variants)
    for r in range(args.repeats):
        # Rotate the first method, then reverse on each complete cycle.
        first = r % len(order)
        cycle = order[first:] + order[:first]
        if (r // len(order)) % 2:
            cycle.reverse()
        for label in cycle:
            fn = variants[label][0]
            begin = perf_counter_ns()
            start.record()
            for _ in range(args.inner):
                fn()
            end.record()
            end.synchronize()
            elapsed = (perf_counter_ns() - begin) / (1000 * args.inner)
            samples[label]["wall"].append(elapsed)
            samples[label]["cuda"].append(start.elapsed_time(end) * 1000 / args.inner)
    for label, fields in samples.items():
        for key, values in fields.items():
            metrics[label][key] = summary(values, work)
    return dict(name=name, input_shape=list(shape), logical_elements=work,
                validation=check, variants=metrics)


def encoders(args):
    x = torch.rand(64, 3, 32, 32, device="cuda")
    steps = args.steps
    n = x.numel() * steps
    gens = [torch.Generator(device="cuda").manual_seed(args.seed + 1) for _ in range(3)]

    def torch_rate():
        out = torch.empty((steps, *x.shape), device=x.device, dtype=torch.bool)
        for t in range(steps):
            noise = torch.rand(x.shape, generator=gens[0], device=x.device)
            torch.lt(noise, x, out=out[t])
            del noise
        return out

    def torch_latency():
        when = steps - (x.double().clamp(0., 1.) * steps).ceil()
        return torch.arange(steps, device=x.device).view(-1, 1, 1, 1, 1) == when

    yield measure("rate", x.shape, n, {
        "torch": (torch_rate, nbytes(x)),
        "frame_pack": (lambda: encode_rate(x, steps, gens[1], backend="reference"), nbytes(x)),
        "packed": (lambda: encode_rate(x, steps, gens[2], backend="cuda"), nbytes(x)),
    }, args, gens)
    yield measure("latency", x.shape, n, {
        "torch": (torch_latency, nbytes(x)),
        "packed": (lambda: encode_latency(x, steps, backend="cuda"), nbytes(x)),
    }, args)
    hits = x < .15
    bits = PackedSpikes.from_bool(hits)
    # Frames here are byte aligned. repeat() produces a materialized
    # contiguous sequence in both PyTorch baselines.
    yield measure("static", x.shape, n, {
        "torch": (lambda: hits.repeat(steps, 1, 1, 1, 1), nbytes(hits)),
        "torch_bytes": (lambda: bits._data.repeat(steps), nbytes(bits)),
        "pack_then_repeat": (lambda: encode_static(hits, steps, backend="cuda"), nbytes(hits)),
        "packed": (lambda: encode_static(bits, steps, backend="cuda"), nbytes(bits)),
    }, args)


def spatial(args):
    shape = (4, 8, 64, 31, 33)
    size = (7, 9)
    n = math.prod(shape)
    values = [torch.rand(shape, device="cuda") < .15 for _ in range(6)]
    terms = [PackedSpikes.from_bool(x) for x in values]
    dense = values[0].float()
    flat = dense.flatten(0, 1)
    target = (*shape[:-2], *size)
    # PyTorch pools require numeric inputs. Conversion of the dense maximum
    # to bool is restricted to validation. The timed path returns FP32.
    def torch_max():
        return F.adaptive_max_pool2d(flat, size).view(target)

    def torch_avg():
        return F.adaptive_avg_pool2d(flat, size).view(target)

    def packed_max():
        return packed_adaptive_max_pool2d(terms[0], size, backend="cuda")

    def packed_avg():
        return packed_adaptive_avg_pool2d(terms[0], size, backend="cuda")

    yield measure("adaptive_max", shape, n, {
        "torch": (torch_max, nbytes(dense)), "packed": (packed_max, nbytes(terms[0])),
    }, args)
    yield measure("adaptive_avg", shape, n, {
        "torch": (torch_avg, nbytes(dense)), "packed": (packed_avg, nbytes(terms[0])),
    }, args)
    for count in (3, 6):
        inputs = values[:count]
        packed = terms[:count]
        raw = [x._data for x in packed]
        for mode, op in (("AND", torch.bitwise_and), ("OR", torch.bitwise_or),
                         ("XOR", torch.bitwise_xor)):
            yield measure(f"{mode.lower()}_{count}", shape, n * count, {
                "torch": (lambda: reduce(op, inputs), n * count),
                "torch_bytes": (lambda: reduce(op, raw), nbytes(raw[0]) * count),
                "packed": (lambda: packed_residual_many(packed, mode, backend="cuda"),
                           nbytes(raw[0]) * count),
            }, args)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.repeats, args.inner, args.steps) < 1 or args.warmup < 0:
        parser.error("repeats, inner, steps must be positive and warmup nonnegative")
    torch.manual_seed(args.seed)
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        seed=args.seed, steps=args.steps, repeats=args.repeats, inner=args.inner, warmup=args.warmup,
        timing="Forward only, rotating order, CUDA events and synchronized wall time per call",
        throughput="Generated positions for encoders, input positions across all streams otherwise",
        peak="Peak allocated bytes above live input baseline including output, excluding reserves",
        inputs="Uniform FP32 probabilities, 15% static/spatial spikes, resident on the GPU",
        baseline="Dense bool for logic and encoding, FP32 for pooling. torch_bytes uses packed uint8",
        packed="Native CUDA, prepacked inputs for static, pooling and logic. Average returns FP32",
        frame_pack="CUDA torch.rand per frame, compare, pack via PackedSpikes.from_bool, copy",
        runs=[*encoders(args), *spatial(args)],
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
