# SPDX-License-Identifier: Apache-2.0
"""Interleaved wall timing. python -m tools.benchmark_temporal --output runs.json"""
import argparse
import json
import random
from time import perf_counter_ns
from importlib.metadata import version
from pathlib import Path

import cupy
import numpy
import torch
from torch import nn
from torch.nn import functional as F
from spikingjelly.activation_based import neuron, surrogate

from snngrow.experimental import (
    PackedSpikes, PackedConvBNNeuron, PackedConv2d, PackedIFCell, PackedPLIFCell,
    packed_temporal,
)
from .benchmark_kernels import stats


def measure(calls, args, *, atol=1e-5, rtol=1e-5):
    # Eager Python and CuPy both contribute host costs. Synchronize on
    # either side of the complete group so launch overhead counts equally.
    reference = calls["torch"]()
    for fn in calls.values():
        torch.testing.assert_close(fn(), reference, atol=atol, rtol=rtol)
        for _ in range(4):
            fn()
    order = list(calls)
    rng = random.Random(args.seed)
    elapsed = {key: [] for key in order}
    for _ in range(args.repeats):
        rng.shuffle(order)
        for key in order:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            for _ in range(args.inner):
                calls[key]()
            torch.cuda.synchronize()
            elapsed[key].append((perf_counter_ns() - start) / (1000 * args.inner))
    return {label: stats(samples) for label, samples in elapsed.items()}


class _Threshold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).float()

    @staticmethod
    def backward(ctx, grad):
        s = (4 * ctx.saved_tensors[0]).sigmoid()
        return grad * (1 - s) * s * 4


def torch_cell(x, w):
    v = torch.zeros_like(x[0])
    k = None if w is None else w.sigmoid()
    out = []
    for current in x.unbind():
        u = v + current if k is None else v + (current - v) * k
        spike = _Threshold.apply(u - 1.)
        v = u * (1 - spike)
        out.append(spike)
    return torch.stack(out), v


def sj_cell(plif, backend):
    cls = neuron.ParametricLIFNode if plif else neuron.IFNode
    return cls(step_mode="m", backend=backend,
               surrogate_function=surrogate.Sigmoid(alpha=4.)).cuda().train()


def has_cupy(y):
    todo, seen = [y.grad_fn], set()
    while todo:
        node = todo.pop()
        if node is None or node in seen:
            continue
        if "ATGF" in type(node).__name__:
            return True
        seen.add(node)
        todo.extend(fn for fn, _ in node.next_functions)
    return False


def sj_step(mod, x):
    mod.reset()
    y = mod(x)
    return y, mod.v


def numeric(pair):
    bits, v = pair
    return bits * 1., v


def train(args, plif, shape, block):
    cell = (PackedPLIFCell() if plif else PackedIFCell()).cuda()
    w = cell.w if plif else None
    sj = {name: sj_cell(plif, name) for name in ("torch", "cupy")}
    x = (torch.randint(-9, 14, shape, device="cuda").float() / 8).requires_grad_()
    if block:
        # The batch reduction is across all T*N samples. Identical dyadic
        # weights keep bit decisions independent of convolution sum order.
        model = make_block(cell, shape[2], 3)
        dense = (x > .45).float()
        bits = PackedSpikes.from_bool(dense.bool())

        def current():
            c = model.conv
            y = F.conv2d(dense.flatten(0, 1), c.weight, padding=1)
            return model.bn(y).unflatten(0, shape[:2])

        def packed():
            return numeric(model(bits))

        tensors = (*model.conv.parameters(), *model.bn.parameters())
    else:
        def current():
            return x

        def packed():
            return numeric(packed_temporal(x, cell))

        tensors = (x,)

    assert has_cupy(sj_step(sj["cupy"], current())[0])

    def loop():
        v = None
        out = []
        for step in x.unbind():
            y, v = cell(step, v)
            out.append(y * 1.)
        return torch.stack(out), v

    calls = {"torch": lambda: torch_cell(current(), w),
             "sj_torch": lambda: sj_step(sj["torch"], current()),
             "sj_cupy": lambda: sj_step(sj["cupy"], current()),
             "packed": packed}
    if not block:
        calls["packed_loop"] = loop
    y, v = calls["torch"]()
    grad = (torch.randn_like(y) / 128, torch.randn_like(v) / 128)

    def backward(name, fn):
        module = sj[name[3:]] if name.startswith("sj_") else cell

        def run():
            result = fn()
            return torch.autograd.grad(result, (*tensors, *module.parameters()), grad)
        return run

    for fn in calls.values():
        torch.testing.assert_close(fn()[0], y, rtol=0., atol=0.)
    return dict(input=shape, rate=y.detach().mean().item(),
                forward=measure(calls, args, atol=1e-5, rtol=1e-5),
                forward_backward=measure({k: backward(k, f) for k, f in calls.items()},
                                         args, atol=3e-4, rtol=1e-4))


def make_block(cell, channels, k):
    conv = PackedConv2d(channels, channels, k, padding=k // 2, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.randint_like(conv.weight, -4, 5) / 32)
    return PackedConvBNNeuron(conv, nn.BatchNorm2d(channels), cell).cuda()


@torch.no_grad()
def inference(args, k, shape):
    model = make_block(PackedPLIFCell(), shape[2], k).eval()
    model.bn.running_var.fill_(.0625 - model.bn.eps)
    x = (torch.rand(shape, device="cuda") < .15).float()
    bits = PackedSpikes.from_bool(x.bool())

    def dense():
        y = F.conv2d(x.flatten(0, 1), model.conv.weight, padding=k // 2)
        return torch_cell(model.bn(y).unflatten(0, shape[:2]), model.cell.w)

    calls = {"torch": dense, "packed": lambda: numeric(model(bits)),
             "direct": lambda: numeric(model.direct_eval(bits))}
    stats = measure(calls, args)
    memory = {}
    memory_calls = dict(calls, packed_bytes=lambda: model(bits),
                        direct_bytes=lambda: model.direct_eval(bits))
    for label, fn in memory_calls.items():
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        memory[label] = torch.cuda.max_memory_allocated() - start
    return dict(input=shape, kernel=k, rate=x.mean().item(), forward=stats,
                peak_additional_bytes=memory)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=13)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.repeats < 1 or args.inner < 1:
        p.error("repeats and inner must be positive")
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  cupy=cupy.__version__, numpy=numpy.__version__, spikingjelly=version("spikingjelly"),
                  seed=args.seed, repeats=args.repeats, inner=args.inner, tf32=False,
                  mode="synchronized eager wall time, interleaved, FP32 numeric readout and last voltage",
                  inputs="prepared spike payloads for conv, numeric inputs for neurons",
                  backward="spike and voltage cotangents, dX for neurons or dW/dBN for blocks, PLIF dw",
                  runs={})
    # CuPy's current stream is thread-local. The autograd engine can launch
    # SJ backward on another thread. Use the common legacy default stream
    # for both libraries and the events, including backward launches.
    with torch.cuda.stream(torch.cuda.default_stream()), cupy.cuda.Stream.null:
        for plif in (False, True):
            kind = "plif" if plif else "if"
            for block, shape in [(False, (8, 4, 32, 16, 16)), (True, (4, 2, 8, 16, 16))]:
                name = ("conv_bn_" if block else "") + kind
                result["runs"][name] = train(args, plif, shape, block)
        for k in (1, 3):
            name = f"eval_plif_{k}x{k}"
            result["runs"][name] = inference(args, k, (4, 4, 16, 16, 16))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
