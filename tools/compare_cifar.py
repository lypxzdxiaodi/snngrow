# SPDX-License-Identifier: Apache-2.0
"""Compare four FP32 evaluations of one train_cifar checkpoint on identical spikes.

python -m tools.compare_cifar --resume runs/cifar/best.pt --max-eval-batches 16 \
    --batch-size 8 --test --output results.json

The checkpoint's held-out split is used by default if present. A separate,
untimed SpikingJelly training probe verifies the CuPy path without an update.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from snngrow.experimental import PackedResNet
from . import train_cifar
from .resnet_reference import has_atgf, run, sj_model


def _arguments(argv, *, description=__doc__, batch_size=8, batches=16, track_source=False):
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--max-eval-batches", type=int, default=batches)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--bn-mode", choices=("fused", "torch", "stats"))
    parser.add_argument("--add-backend", choices=("auto", "fused", "separate", "counted", "ordered"))
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--no-training-probe", action="store_true")
    args = parser.parse_args(argv)
    if args.output.resolve() == args.resume.resolve() or args.output.suffix.lower() in (".pt", ".pth"):
        parser.error("choose a JSON output path distinct from the checkpoint")
    options = ["--resume", str(args.resume), "--eval-only", "--amp", "off", "--device", "cuda",
               "--batch-size", str(args.batch_size), "--max-eval-batches", str(args.max_eval_batches),
               "--workers", str(args.workers)]
    if args.test:
        options.append("--test")
    if args.data:
        options.extend(["--data", str(args.data)])
    if args.bn_mode:
        options.extend(["--bn-mode", args.bn_mode])
    if args.add_backend:
        options.extend(["--add-backend", args.add_backend])
    if track_source:
        args.source_stat = args.resume.stat()
    config, saved = train_cifar._arguments(options)
    if config.fake or config.profile != "full":
        parser.error("the official model comparison requires real CIFAR and a full-width checkpoint")
    if config.model.startswith("sew") and config.cnf == "OR":
        parser.error("the official SpikingJelly model does not support SEW OR")
    return args, config, saved


@contextmanager
def _observe_atgf():
    """Count SJ CuPy autograd Function calls even in a no_grad eval pass."""
    calls = Counter()
    previous = sys.getprofile()
    apply_code = torch.autograd.Function.apply.__func__.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is apply_code:
            cls = frame.f_locals["cls"]
            if cls.__module__.startswith("spikingjelly.") and "ATGF" in cls.__name__:
                calls[cls.__name__] += 1

    try:
        sys.setprofile(observe)
        yield calls
    finally:
        sys.setprofile(previous)


def _cupy_training_probe(model, dense, labels):
    """Backpropagate through the network to conv1, then restore all BN buffers."""
    from spikingjelly.activation_based import functional

    batch = min(2, len(labels))
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    model.train()
    try:
        with torch.enable_grad(), _observe_atgf() as calls:
            seq = run(model, "sj_cupy", dense[:, :batch].contiguous())
            if not has_atgf(seq) or not calls:
                raise RuntimeError("SJ CuPy probe did not execute its training ATGF")
            loss = F.cross_entropy(seq.mean(0), labels[:batch].to(dense.device))
            grad, = torch.autograd.grad(loss, model.conv1.weight)
        if not torch.isfinite(grad).all():
            raise FloatingPointError("nonfinite SJ CuPy stem gradient")
        return dict(samples=batch, atgf_calls=dict(calls), conv1_grad_norm=grad.norm().item(),
                    optimizer_steps=0, bn_buffers_restored=True, included_in_eval=False)
    finally:
        functional.reset_net(model)
        with torch.no_grad():
            for target, original in buffers:
                target.copy_(original)
        model.eval()


def _scores(logits, labels, reference):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite evaluation logits")
    ranked = logits.topk(5, dim=1).indices
    hits = ranked.eq(labels[:, None])
    error = (logits - reference).abs()
    return dict(top1=100 * hits[:, 0].sum().item() / len(labels),
                top5=100 * hits.sum().item() / len(labels),
                prediction_agreement_pct=100 * logits.argmax(1).eq(reference.argmax(1)).sum().item()
                / len(labels), mean_abs_logits=error.double().mean().item(),
                max_abs_logits=error.max().item())


def _timing(times, peaks, samples):
    center = median(times)
    return dict(images_per_second=samples * 1e6 / sum(times),
                median_us=center, mad_us=median(abs(t - center) for t in times),
                batch_us=times, peak_added_bytes=max(peaks))


def _measure(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = perf_counter_ns()
    output = call()
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) * .001
    return output, elapsed, torch.cuda.max_memory_allocated() - before


def _forward(name, model, packed, dense):
    if name.startswith("sj_"):
        from spikingjelly.activation_based import functional
        # End with empty state. Otherwise the preceding batch's voltages
        # would be subtracted from the next incremental peak.
        result = model(dense).mean(0)
        functional.reset_net(model)
        return result
    return run(model, name, packed if name == "packed" else dense).mean(0)


@torch.no_grad()
def _compare(config, models, loader, training_probe, *, runners=None):
    rng = random.Random(getattr(config, "validation_seed", config.seed))
    encoder = train_cifar._eval_rng(config)
    runners = runners or {}
    order = [*models, *runners]
    output = {name: [] for name in order}
    times = {name: [] for name in [*order, "encode", "unpack_to_fp32"]}
    peaks = {name: [] for name in times}
    targets, orders = [], []
    payload = hashlib.sha256()
    for index, (images, labels) in enumerate(islice(loader, config.max_eval_batches)):
        train_cifar._wait_for_cooling()
        images = images.to(config.device, non_blocking=True)
        if index == 0:
            # Warm up with an independent generator. Validation draws must
            # match train_cifar --eval-only for the same seed and batch size.
            warm = train_cifar._eval_rng(config)
            x = train_cifar._encode(config, images, warm)
            values = x.unpack().float()
            for name, model in models.items():
                _forward(name, model, x, values)
            with _observe_atgf() as calls:
                _forward("sj_cupy", models["sj_cupy"], x, values)
            for runner in runners.values():
                runner.prepare(models["packed"], x)
            if runners:
                # Setup may release cached workspaces. Warm all methods again
                # together, keeping graph construction outside batch timing.
                for name, model in models.items():
                    _forward(name, model, x, values)
                for runner in runners.values():
                    runner(x)
            del x, values

        def sample(name, fn):
            value, elapsed, peak = _measure(fn)
            times[name].append(elapsed)
            peaks[name].append(peak)
            return value

        packed = sample("encode", lambda: train_cifar._encode(config, images, encoder))
        dense = sample("unpack_to_fp32", lambda: packed.unpack().float())
        payload.update(packed.payload.cpu().numpy().tobytes())
        targets.append(labels)
        # Each complete cycle places every method in each slot once.
        if index % len(order) == 0:
            rng.shuffle(order)
        orders.append(order.copy())
        for name in order:
            if name in runners:
                y = sample(name, lambda: runners[name](packed))
            else:
                y = sample(name, lambda: _forward(name, models[name], packed, dense))
            output[name].append(y.cpu())
            del y
        order = order[1:] + order[:1]
    if not targets:
        raise RuntimeError("empty CIFAR split")
    y = torch.cat(targets)
    ref = torch.cat(output["torch"])
    eager = torch.cat(output["packed"]) if runners else None
    metrics = {}
    for name, predictions in output.items():
        logits = torch.cat(predictions)
        metrics[name] = dict(**_scores(logits, y, ref),
                             **_timing(times[name], peaks[name], len(y)))
        if name in runners:
            metrics[name]["vs_packed"] = {k: v for k, v in _scores(logits, y, eager).items()
                                          if k not in ("top1", "top5")}
    metrics["sj_cupy"].update(eval_atgf_calls=dict(calls), eval_atgf_observed=bool(calls))
    return dict(samples=len(y), batches=len(targets), payload_sha256=payload.hexdigest(),
                eval=metrics, order=orders, encode=_timing(times["encode"], peaks["encode"], len(y)),
                unpack_to_fp32=_timing(times["unpack_to_fp32"], peaks["unpack_to_fp32"], len(y)),
                cupy_training_probe=(_cupy_training_probe(models["sj_cupy"], dense, labels)
                                     if training_probe else None))


def _run(args, config, saved, evaluate):
    import cupy
    if (torch.cuda.current_stream() != torch.cuda.default_stream()
            or cupy.cuda.get_current_stream().ptr != torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("use a shared default CUDA stream for PyTorch and CuPy")
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    settings = train_cifar._model_config(config)
    base = PackedResNet(**settings, backend="cuda")
    base.load_state_dict(saved["model"], strict=True)
    base.cuda().eval()
    result = dict(checkpoint=args.resume.name, epoch=saved["epoch"], dataset=config.dataset,
                  split="validation" if config.val_size and not config.test else "test",
                  split_size=len(loader.dataset), batch_size=config.batch_size, seed=config.seed,
                  validation_seed=config.validation_seed, steps=config.steps,
                  model=config.model, settings=settings, encoding=config.encoding,
                  parameters=sum(t.numel() for t in base.parameters()), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, cupy=cupy.__version__,
                  spikingjelly=version("spikingjelly"), tf32=False, dtype="float32",
                  protocol="One checkpoint, shared spikes, time-mean logits, no optimizer steps",
                  reference="torch", timing="Synchronized eager eval wall clock including SJ reset",
                  excluded="Loader, H2D, encoding, unpacking, scoring and training probe",
                  peak="Incremental PyTorch allocator peak excluding prepared inputs and weights",
                  cupy_note="SJ backend setting only unless eval_atgf_observed in untimed eval probe")
    del saved
    models = dict(packed=base, torch=base, sj_torch=sj_model(base, "torch"),
                  sj_cupy=sj_model(base, "cupy"))
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        result.update(evaluate(config, models, loader, not args.no_training_probe))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    return _run(*_arguments(argv), _compare)


if __name__ == "__main__":
    main()
