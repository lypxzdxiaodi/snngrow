# SPDX-License-Identifier: Apache-2.0
"""Compare FP32 and packed SEW edges and inverted dropout on one CUDA stream.

Run python -m tools.benchmark_edges --output edges.json from the checkout.
The unfused comparator recreates the earlier operations with the current
extension. Loading a separate baseline binary is not required.
"""
import argparse
import json
import random
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F
from spikingjelly.activation_based import layer
from spikingjelly.activation_based.model.sew_resnet import sew_function

import snngrow_backend as ext
from snngrow.experimental import PackedDropout, PackedResidual, PackedSpikes, packed_sigmoid
from snngrow.experimental.edges import _Gate
from .benchmark_kernels import measure, stats, values


SHAPE = (8, 32, 32, 32)
STEPS = 4
P = .25


def unfused(a, b, mode="AND", scale=1.):
    """Original byte operation, optional gradient bridge and separate readout."""
    if mode == "IAND":
        data = a._data & ~b._data
    else:
        data = a._data & b._data
    edge = None
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        edge = _Gate.apply(a._carrier, b._carrier, a, b, mode, "cuda")
    return PackedSpikes._owned(data, a.shape, edge) * scale


def with_backward(fn, inputs, grad):
    def run():
        y = fn()
        return y.detach(), *torch.autograd.grad(y, inputs, grad)
    return run


def compare(calls, args, dense_inputs, packed_inputs, grad):
    with torch.no_grad():
        forward = measure(calls, args)
    train = {key: with_backward(fn, dense_inputs if key in ("torch", "spikingjelly")
                                else packed_inputs, grad) for key, fn in calls.items()}
    return {"forward": forward, "forward_backward": measure(train, args)}


def residual(args, mode, x, y, a, b, grad):
    packed = PackedResidual(mode, readout=True, backend="cuda")
    dense = {"AND": lambda: x * y, "IAND": lambda: x * (1 - y), "ADD": lambda: x + y}
    calls = {"torch": dense[mode], "spikingjelly": lambda: sew_function(x, y, mode),
             "packed": lambda: packed(a, b)}
    # ADD already had a one-kernel readout. A two-readout sum would not
    # represent the earlier implementation.
    if mode != "ADD":
        calls["unfused"] = lambda: unfused(a, b, mode)
    return compare(calls, args, (x, y), (a._carrier, b._carrier), grad)


def locked_dropout(args, x, a, grad):
    sj = layer.Dropout(p=P, step_mode="m").cuda().train()
    packed = PackedDropout(P, inverted=True, locked=True, step_mode="m", backend="cuda")
    with torch.no_grad():
        sj(x)
        scaled = sj.mask
        keep = PackedSpikes.from_bool(scaled != 0)
        # This comparator gives the earlier expression a full pre-tiled mask
        # outside the timer. The fused path stores just one time step.
        tiled = PackedSpikes.from_bool((scaled != 0).expand_as(x))
    calls = {"torch": lambda: x * scaled, "spikingjelly": lambda: sj(x),
             "unfused": lambda: unfused(a, tiled, scale=1. / (1. - P)),
             "packed": lambda: packed(a, mask=keep)}
    result = compare(calls, args, (x,), (a._carrier,), grad)
    result.update(mask_shape=list(keep.shape), keep_fraction=(scaled != 0).float().mean().item(),
                  shared_mask_bytes=keep.storage_nbytes, tiled_mask_bytes=tiled.storage_nbytes)
    return result


@torch.no_grad()
def random_dropout(args, x, a):
    """Time independent draws. Validate support and keep rate, not RNG equality."""
    sj = layer.Dropout(p=P, step_mode="s").cuda().train()
    packed = PackedDropout(P, inverted=True, backend="cuda")

    def old():
        mask = PackedSpikes._owned(ext.dropout_mask_cuda(a._data, a.numel, P), a.shape)
        return unfused(a, mask, scale=1. / (1. - P))

    def fresh_sj():
        sj.reset()
        return sj(x)

    calls = {"torch": lambda: F.dropout(x, P, True), "spikingjelly": fresh_sj,
             "unfused": old, "packed": lambda: packed(a)}
    stream = torch.cuda.current_stream()
    runners, fractions = {}, {}
    for key, fn in calls.items():
        out = fn()
        torch.testing.assert_close(out, (out != 0).float() / (1. - P))
        assert not torch.any((out != 0) & (x == 0))
        fractions[key] = (out != 0).sum().item() / (x != 0).sum().item()
        if abs(fractions[key] - (1. - P)) > .025:
            raise RuntimeError(f"{key} dropout keep rate outside expected range")
        for _ in range(4):
            fn()
        if args.eager:
            def repeat(call=fn):
                for _ in range(args.inner):
                    call()
            runners[key] = repeat
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(args.inner):
                    last = fn()
            graph.replay()
            first = last.clone()
            graph.replay()
            if torch.equal(last, first):
                raise RuntimeError(f"{key} dropout reused random draws on graph replay")
            runners[key] = graph.replay
    stream.synchronize()
    order, rng = list(runners), random.Random(args.seed)
    times = {key: [] for key in runners}
    for _ in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            runners[key]()
            end.record()
            times[key].append((start, end))
    stream.synchronize()
    result = {k: stats([a.elapsed_time(b) * 1000 / args.inner for a, b in pairs])
              for k, pairs in times.items()}
    return {"forward": result, "observed_keep_fraction": fractions}


def inputs(shape):
    voltage = (torch.rand(shape, device="cuda") - .9).requires_grad_()
    dense = (voltage.detach() >= 0).float().requires_grad_()
    return dense, packed_sigmoid(voltage, backend="cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.repeats, args.inner) < 1:
        parser.error("repeats and inner must be positive")
    torch.manual_seed(args.seed)
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "spikingjelly": version("spikingjelly"),
        "mode": "eager" if args.eager else "graph", "seed": args.seed,
        "repeats": args.repeats, "inner": args.inner, "shape": list(SHAPE),
        "locked_dropout_steps": STEPS, "p": P, "protocol": {
            "inputs": "precomputed packed bits and matching FP32 spikes",
            "output": "numeric FP32 in all methods, including AND and IAND",
            "backward": "includes forward, stops at spike inputs before surrogate derivative",
            "unfused": "previous byte gate and separate readout simulated with current primitives",
            "locked": "same mask across time, pre-tiled outside the timer for unfused",
            "random": "fresh independent draws and inverted scaling, forward only",
        },
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x, a = inputs(SHAPE)
        y, b = inputs(SHAPE)
        grad = values(*SHAPE)
        report["event_rates"] = [x.detach().mean().item(), y.detach().mean().item()]
        runs = {}
        for mode in ("ADD", "AND", "IAND"):
            runs["sew_" + mode.lower()] = residual(args, mode, x, y, a, b, grad)
        sequence, seq_bits = inputs((STEPS, *SHAPE))
        runs["dropout_locked"] = locked_dropout(args, sequence, seq_bits, values(*sequence.shape))
        runs["dropout_random"] = random_dropout(args, x, a)
        report["runs"] = runs
    stream.synchronize()
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
