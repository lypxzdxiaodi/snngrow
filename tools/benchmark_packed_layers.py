# SPDX-License-Identifier: Apache-2.0
"""Compare individual CUDA layers with PyTorch and SpikingJelly 0.0.0.0.14.

Run from the checkout with python -m tools.benchmark_packed_layers [--eager].
Every timed result is checked against an independent FP32 implementation.
"""
import argparse
import json
from importlib.metadata import version

import torch
from spikingjelly.activation_based import layer, neuron, surrogate
from spikingjelly.activation_based.model.sew_resnet import sew_function

from snngrow.experimental import (
    PackedBatchNorm2d, PackedDropout, PackedIFCell, PackedPLIFCell,
    PackedResidual, PackedSpikes, packed_sigmoid,
)
from .benchmark_kernels import measure, values


SHAPE = (8, 32, 32, 32)
NAMES = ("torch", "spikingjelly", "packed")


class _Fire(torch.autograd.Function):
    """PyTorch hard threshold with the same alpha=4 sigmoid derivative."""
    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage >= 0).float()

    @staticmethod
    def backward(ctx, grad):
        voltage, = ctx.saved_tensors
        s = torch.sigmoid(4 * voltage)
        return grad * (1 - s) * s * 4


def benchmark_cell(args, current, initial, ds, dv, parametric):
    common = dict(v_threshold=.5, v_reset=0., detach_reset=False)
    reference = dict(surrogate_function=surrogate.Sigmoid(alpha=4.), backend="torch")
    if parametric:
        common.update(init_tau=2., decay_input=True)
        sj = neuron.ParametricLIFNode(**common, **reference).cuda()
        packed = PackedPLIFCell(**common, alpha=4., backend="cuda", device="cuda")
        torch.testing.assert_close(sj.w, packed.w)
        w = packed.w.detach().clone().requires_grad_()
    else:
        sj = neuron.IFNode(**common, **reference).cuda()
        packed = PackedIFCell(**common, alpha=4., backend="cuda")
    # Each implementation sees identical nonzero input state on every call.
    # Use train-mode dynamics even under no_grad, including the hard reset.
    def dense_step():
        u = (initial + (current - initial) * w.sigmoid()
             if parametric else initial + current)
        spikes = _Fire.apply(u - .5)
        return spikes, u * (1 - spikes)

    def sj_step():
        sj.v = initial
        spikes = sj(current)
        state = sj.v
        sj.reset()
        return spikes, state

    def packed_step():
        spikes, state = packed(current, initial)
        return spikes * 1., state

    calls = dict(zip(NAMES, (dense_step, sj_step, packed_step)))
    with torch.no_grad():
        forward = measure(calls, args, atol=0., rtol=0.)

    def train_step(fn, params):
        def step():
            spikes, state = fn()
            grads = torch.autograd.grad((spikes, state), (current, initial, *params), (ds, dv))
            return spikes.detach(), state.detach(), *grads
        return step

    params = ((w,) if parametric else (), tuple(sj.parameters()), tuple(packed.parameters()))
    train = {name: train_step(calls[name], p) for name, p in zip(NAMES, params)}
    return {"forward": forward,
            "forward_backward": measure(train, args, atol=2e-4, rtol=5e-5)}


def benchmark_bn(args, voltage, x, bits, dy):
    channels = x.size(1)
    modules = dict(zip(NAMES, (
        torch.nn.BatchNorm2d(channels, device="cuda"),
        layer.BatchNorm2d(channels, step_mode="s").cuda(),
        PackedBatchNorm2d(channels, backend="cuda", device="cuda"),
    )))
    sj_fire = surrogate.Sigmoid(alpha=4.).cuda()
    with torch.no_grad():
        ref = modules["torch"]
        ref.weight.copy_(1 + values(channels))
        ref.bias.copy_(values(channels))
        for name in ("spikingjelly", "packed"):
            modules[name].load_state_dict(ref.state_dict())
        inputs = {"torch": x, "spikingjelly": x, "packed": bits}
        calls = {name: (lambda key=name: modules[key](inputs[key])) for name in NAMES}
        for module in modules.values():
            module.eval()
        evaluation = measure(calls, args, atol=2e-5, rtol=3e-5)
        for module in modules.values():
            module.train()
        # Training outputs depend only on the current batch. All three
        # modules update running statistics and the batch counter equally.
        for fn in calls.values():
            fn()
        for name in ("spikingjelly", "packed"):
            torch.testing.assert_close(modules[name].running_mean, ref.running_mean)
            torch.testing.assert_close(modules[name].running_var, ref.running_var)
        forward = measure(calls, args, atol=2e-5, rtol=3e-5)

    def with_grad(module, fire):
        def step():
            y = module(fire(voltage))
            grads = torch.autograd.grad(y, (voltage, module.weight, module.bias), dy)
            return y.detach(), *grads
        return step

    # Include the same sigmoid surrogate on every training path to exercise
    # the actual gradient bridge from the BN input back to the voltage.
    fire = (_Fire.apply, sj_fire, lambda v: packed_sigmoid(v, backend="cuda"))
    train = {name: with_grad(modules[name], f) for name, f in zip(NAMES, fire)}
    return {"eval_forward": evaluation, "train_forward": forward,
            "sigmoid_bn_forward_backward": measure(train, args, atol=2e-4, rtol=5e-5)}


@torch.no_grad()
def benchmark_edges(args, x, bits):
    probability = .25
    sj = layer.Dropout(p=probability, step_mode="s").cuda().train()
    packed = PackedDropout(p=probability, inverted=True, backend="cuda").train()
    # Generate the scaled mask once with SpikingJelly's own training path.
    # As in a locked sequence, reuse it instead of benchmarking different RNGs.
    sj(x)
    scaled = sj.mask
    keep = PackedSpikes.from_bool(scaled != 0)
    dropout = measure({"torch": lambda: x * scaled, "spikingjelly": lambda: sj(x),
                       "packed": lambda: packed(bits, mask=keep)}, args)
    result = {"dropout": {"forward": dropout, "p": probability,
                          "actual_keep_rate": (scaled != 0).float().mean().item()}}
    y = (torch.rand_like(x) < .1).float()
    right = PackedSpikes.from_bool(y.bool())
    for mode, op in (("ADD", torch.add), ("AND", torch.mul)):
        residual = PackedResidual(mode, backend="cuda")

        def run():
            out = residual(bits, right)
            return out * 1. if isinstance(out, PackedSpikes) else out

        calls = {"torch": lambda: op(x, y),
                 "spikingjelly": lambda: sew_function(x, y, mode),
                 "packed": run}
        result["sew_" + mode.lower()] = {"forward": measure(calls, args, atol=0., rtol=0.)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.inner, args.repeats) < 1:
        parser.error("inner and repeats must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "spikingjelly": version("spikingjelly"),
        "sj_backend": "activation_based/torch", "shape": list(SHAPE),
        "mode": "eager" if args.eager else "graph", "seed": args.seed,
        "repeats": args.repeats, "inner": args.inner, "tf32": False,
        "protocol": {
            "forward": "no_grad, precomputed FP32 or packed inputs",
            "readout": "IF, PLIF and AND include packed-to-FP32 numeric output",
            "cells": "single step, identical initial state, threshold 0.5, hard reset 0, alpha 4",
            "cell_backward": "gradients from spikes and next voltage to current, state and PLIF w",
            "bn_backward": "includes sigmoid threshold and surrogate gradients",
            "dropout": "inverted scaling with a shared locked mask, no mask generation",
        },
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        current = (values(*SHAPE) * 8).requires_grad_()
        initial = (values(*SHAPE) * 8).requires_grad_()
        ds, dv = values(*SHAPE), values(*SHAPE)
        voltage = (torch.rand(SHAPE, device="cuda") - .9).requires_grad_()
        x = (voltage.detach() >= 0).float()
        bits = PackedSpikes.from_bool(x.bool())
        report["actual_bn_and_edge_rate"] = x.mean().item()
        runs = {}
        for key, parametric in (("if", False), ("plif", True)):
            runs[key] = benchmark_cell(args, current, initial, ds, dv, parametric)
        runs["bn"] = benchmark_bn(args, voltage, x, bits, ds)
        runs.update(benchmark_edges(args, x, bits))
        report["runs"] = runs
    stream.synchronize()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
