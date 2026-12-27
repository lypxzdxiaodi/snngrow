# SPDX-License-Identifier: Apache-2.0
"""Compare saved activations and replay. python -m tools.benchmark_replay --output run.json"""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch import nn

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell, PackedSpikes,
)


def make_block(channels, kind, replay):
    conv = PackedConv2d(channels, channels, 3, padding=1, bias=False, backend="cuda")
    bn = nn.BatchNorm2d(channels)
    cell = (PackedPLIFCell if kind == "plif" else PackedIFCell)(backend="cuda")
    return PackedConvBNNeuron(conv, bn, cell, memory_efficient=replay).cuda().train()


def backward(pair, params, upstream):
    spikes, state = pair
    # Pass the downstream spike gradient directly. No dense readout allocation.
    return torch.autograd.grad((spikes._carrier, state), params, upstream)


def inspect_forward(block, packed, initial, params, upstream):
    storages, sequences = {}, {}
    size = math.prod(packed.shape)

    def capture(t):
        # A view can be saved by more than one operation. Count the entire
        # underlying storage once, including shared contiguous T*N views.
        storage = t.untyped_storage()
        key = storage.data_ptr()
        storages[key] = storage.nbytes()
        if t.dtype == torch.float32 and t.numel() == size:
            sequences[key] = storage.nbytes()
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
        result = block(packed, initial)
    grads = backward(result, params, upstream)
    metrics = {
        "saved_unique_bytes": sum(storages.values()),
        "saved_fp32_sequence_bytes": sum(sequences.values()),
        "saved_fp32_sequences": len(sequences),
    }
    # Keep the correctness probe off the device during memory measurement.
    return metrics, result[0].payload.cpu(), result[1].detach().cpu(), [g.cpu() for g in grads]


def validate(models, params, x, initial, upstream):
    metrics = {}
    metrics["saved"], spikes, state, grads = inspect_forward(
        models["saved"], x, initial, params["saved"], upstream)
    metrics["replay"], actual, final, got = inspect_forward(
        models["replay"], x, initial, params["replay"], upstream)
    torch.testing.assert_close(actual, spikes, rtol=0., atol=0.)
    torch.testing.assert_close(final, state, rtol=0., atol=0.)
    torch.testing.assert_close(models["saved"].bn.state_dict(), models["replay"].bn.state_dict(),
                               rtol=0., atol=0.)
    names = [name for name, _ in models["saved"].named_parameters()] + ["initial_state"]
    errors = {}
    for name, g, ref in zip(names, got, grads):
        torch.testing.assert_close(g, ref, rtol=2e-4, atol=2e-4,
                                   msg=lambda msg: f"{name} gradient mismatch\n{msg}")
        errors[name] = (g - ref).abs().max().item()
    if metrics["replay"]["saved_fp32_sequences"]:
        raise RuntimeError("replay retained a full FP32 sequence")
    return metrics, dict(exact_payload=True, exact_state=True, exact_bn_buffers=True,
                         max_abs_gradient_error=errors)


def summarize(samples):
    mid = median(samples)
    return dict(median_us=round(mid, 3), mad_us=round(median(abs(x - mid) for x in samples), 3),
                samples_us=[round(x, 3) for x in samples])


def run(shape, kind, args):
    models = {key: make_block(shape[2], kind, key == "replay") for key in ("saved", "replay")}
    models["replay"].load_state_dict(models["saved"].state_dict())
    x = PackedSpikes.from_bool(torch.rand(shape, device="cuda") < 0.15)
    initial = torch.zeros(shape[1:], device="cuda", requires_grad=True)
    upstream = (torch.randn(shape, device="cuda") / 128, torch.randn_like(initial) / 128)
    params = {k: (*m.parameters(), initial) for k, m in models.items()}
    metrics, parity = validate(models, params, x, initial, upstream)

    def step(key):
        backward(models[key](x, initial), params[key], upstream)

    # The hooks only instrument the correctness probe. Keep them outside
    # the warm-up, live memory peak and timing measurements.
    for key in models:
        for _ in range(3):
            step(key)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step(key)
        torch.cuda.synchronize()
        metrics[key]["training_peak_delta_bytes"] = torch.cuda.max_memory_allocated() - base

    # Synchronize once per group so the forward/backward split itself never
    # introduces a stream barrier. Pre-initialize all CUDA events.
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(args.inner)]
    for triplet in events:
        for event in triplet:
            event.record()
    order = list(models)
    rng = random.Random(args.seed)
    samples = {k: {field: [] for field in ("cuda_forward", "cuda_backward",
                                          "cuda_forward_backward", "wall_forward_backward")}
               for k in models}
    for _ in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            torch.cuda.synchronize()
            begin = perf_counter_ns()
            for start, middle, end in events:
                start.record()
                pair = models[key](x, initial)
                middle.record()
                backward(pair, params[key], upstream)
                end.record()
                del pair
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - begin) / (1000 * args.inner)
            samples[key]["wall_forward_backward"].append(elapsed)
            for field, i, j in (("cuda_forward", 0, 1), ("cuda_backward", 1, 2),
                                ("cuda_forward_backward", 0, 2)):
                total = sum(e[i].elapsed_time(e[j]) for e in events)
                samples[key][field].append(total * 1000 / args.inner)
    for key in models:
        metrics[key]["timing"] = {field: summarize(ts) for field, ts in samples[key].items()}
    return dict(cell=kind, shape=shape, input_bytes=x.storage_nbytes,
                fp32_sequence_bytes=math.prod(shape) * 4, parity=parity, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--inner", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.repeats, args.inner) < 1:
        parser.error("repeats and inner must be positive")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    shapes = [(4, 4, 16, 32, 32), (8, 4, 32, 16, 16), (17, 2, 32, 16, 16)]
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        seed=args.seed, repeats=args.repeats, inner=args.inner, warmup=3, tf32=False,
        workload="FP32 eager training, bias-free 3x3 Conv + BN + IF/PLIF, 15% packed input",
        backward="spike and final-state cotangents, parameter and initial-state gradients, no optimizer",
        saved="unique storages saved by forward, including shared input and parameter storages",
        peak="peak PyTorch allocated bytes above pre-step baseline, excludes allocator reserves",
        timing="interleaved CUDA events and synchronized wall time per forward/backward step",
        runs=[run(shape, kind, args) for shape in shapes for kind in ("if", "plif")],
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
