# SPDX-License-Identifier: Apache-2.0
"""Full-width multi-step training. Run with python -m tools.benchmark_resnet."""
import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from .benchmark_kernels import stats
from .resnet_reference import clone, compare, evaluate, is_packed, run

METHODS = ("torch", "sj_torch", "sj_cupy", "saved", "replay")


def inputs(depth, mode, neuron, t, batch, size, seed, small_stem=False, rounded=True,
           rate=.2, bn_mode="fused"):
    torch.manual_seed(seed)
    layers = (2, 2, 2, 2) if depth == 18 else (3, 4, 6, 3)
    base = PackedResNet(layers, sew=mode, neuron=neuron, num_classes=10, v_threshold=.77,
                        small_stem=small_stem, bn_mode=bn_mode).cuda().train()
    # No weight quantization in the implementation. For correctness fixtures
    # choose dyadic filters to separate reduction order from indexing errors.
    if rounded:
        with torch.no_grad():
            for p in base.parameters():
                if p.ndim == 4:
                    p.mul_(512).round_().div_(512)
    x = torch.rand(t, batch, 3, size, size, device="cuda") < rate
    dy = torch.randn(t, batch, 10, device="cuda") / 8
    return base, x, dy


def check(base, x, dy, methods=METHODS):
    reference = evaluate(clone("torch", base), "torch", x, dy)
    errors = {}
    for name in methods:
        if name == "torch":
            continue
        result = evaluate(clone(name, base), name, x, dy)
        errors[name] = compare(reference, result, name)
        del result
    errors["input_gradient_norm"] = reference[1]["input"].norm().item()
    errors["output_norm"] = reference[0].norm().item()
    return errors


def measure(base, x, dy, args, methods=METHODS):
    from spikingjelly.activation_based import functional
    packed = PackedSpikes.from_bool(x)
    dense = x.float()
    models = {name: clone(name, base) for name in methods}
    samples = {name: [] for name in methods}
    peak, retained = {}, {}

    def step(name, record=False):
        model = models[name]
        if name.startswith("sj_"):
            functional.reset_net(model)
        if record:
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
        data = packed if is_packed(name) else dense
        y = model(data) if name.startswith("sj_") else run(model, name, data)
        if record:
            retained[name] = torch.cuda.memory_allocated() - start
        grads = torch.autograd.grad(y, tuple(model.parameters()), dy)
        if record:
            peak[name] = torch.cuda.max_memory_allocated() - start
        del y, grads

    for name in methods:
        step(name)
        step(name, record=True)
    order, rng = list(methods), random.Random(args.seed)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for name in order:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            for _ in range(args.inner):
                step(name)
            torch.cuda.synchronize()
            samples[name].append((perf_counter_ns() - start) / (args.inner * 1000))
    return dict(training_us={k: dict(**stats(v), samples_us=v) for k, v in samples.items()},
                after_forward_bytes=retained, peak_added_bytes=peak)


def main():
    import cupy
    p = argparse.ArgumentParser()
    p.add_argument("--depth", choices=(18, 34), type=int, default=18)
    p.add_argument("--mode", choices=("spiking", "ADD", "AND", "IAND"), default="spiking")
    p.add_argument("--neuron", choices=("if", "plif"), default="if")
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--rate", type=float, default=.2)
    p.add_argument("--bn-mode", choices=("fused", "torch"), default="fused")
    p.add_argument("--small-stem", action="store_true")
    p.add_argument("--check-native", action="store_true",
                   help="disable cuDNN only for the strict dyadic correctness pass")
    p.add_argument("--compare-add", action="store_true",
                   help="also time the original per-stream convolutions")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--memory-budget-mib", type=int)
    p.add_argument("--seed", type=int, default=966)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--inner", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.repeats, args.inner, args.steps, args.batch, args.size) < 1:
        p.error("positive dimensions and iteration counts required")
    if not 0. <= args.rate <= 1.:
        p.error("--rate must be in [0, 1]")
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("use the common default stream for SJ CuPy backward")
    mode = None if args.mode == "spiking" else args.mode
    base, x, dy = inputs(args.depth, mode, args.neuron, args.steps, args.batch, args.size,
                         args.seed, args.small_stem, rate=args.rate, bn_mode=args.bn_mode)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  spikingjelly=version("spikingjelly"), cupy=cupy.__version__,
                  depth=args.depth, mode=args.mode, neuron=args.neuron, seed=args.seed,
                  small_stem=args.small_stem, shape=list(x.shape), rate=x.float().mean().item(),
                  target_rate=args.rate, bn_mode=args.bn_mode,
                  widths=list(base.widths), parameters=sum(p.numel() for p in base.parameters()),
                  repeats=args.repeats, inner=args.inner, tf32=False, classes=10,
                  timing="interleaved synchronized eager wall clock, training, FP32 dyadic conv filters",
                  included="prepared inputs, time logits and all parameter gradients, reset SJ each call",
                  excluded="encoding, input derivative (checked separately), loss, optimizer, data loader",
                  peak="PyTorch allocator incremental peak, including gradients, excluding model and inputs")
    methods = METHODS
    if args.compare_add:
        if mode != "ADD":
            p.error("--compare-add requires --mode ADD")
        methods += ("separate_saved", "separate_replay")
    if args.calibrate or args.memory_budget_mib is not None:
        base.memory_efficient = "auto"
        budget = None if args.memory_budget_mib is None else args.memory_budget_mib << 20
        result["schedule"] = base.calibrate_(PackedSpikes.from_bool(x), memory_budget_bytes=budget,
                                             repeats=args.repeats)
        methods += ("scheduled",)
    result["timing_cudnn"] = torch.backends.cudnn.enabled
    if args.check_native:
        with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
            result["check_cudnn"] = torch.backends.cudnn.enabled
            result["errors_vs_torch"] = check(base, x, dy, methods)
    else:
        result["check_cudnn"] = torch.backends.cudnn.enabled
        result["errors_vs_torch"] = check(base, x, dy, methods)
    gc.collect()
    torch.cuda.empty_cache()
    result.update(measure(base, x, dy, args, methods))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
