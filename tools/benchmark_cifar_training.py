# SPDX-License-Identifier: Apache-2.0
"""FP32 one-batch training diagnostics on a shared, unmodified CIFAR checkpoint.

python -m tools.benchmark_cifar_training --resume runs/best.pt --batch-size 16 \
    --repeats 12 --output train.json

The optional --baseline points to a trusted, ABI-compatible pre-change .so.
This isolated single-threaded benchmark selects a backend outside timed regions.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet, _backend
from . import compare_cifar, train_cifar
from .resnet_reference import clone, has_atgf, is_packed, run, sj_key


@contextmanager
def _native(extension):
    original = _backend._load_extension
    try:
        if extension is not None:
            _backend._load_extension = lambda: extension
        yield
    finally:
        _backend._load_extension = original


def _difference(left, right):
    """Accumulate norms across all parameters without a flattened model copy."""
    if not left.keys() == right.keys():
        raise ValueError("different tensor names")
    stats, maxima = [], []
    for key, value in left.items():
        if value.shape != right[key].shape:
            raise ValueError(f"shape mismatch for {key}")
        a, b = value.double().flatten(), right[key].double().flatten()
        diff = a - b
        stats.append(torch.stack([torch.dot(a, a), torch.dot(b, b),
                                  torch.dot(a, b), torch.dot(diff, diff)]))
        maxima.append(diff.abs().amax())
    aa, bb, ab, dd = torch.stack(stats).sum(0).tolist()
    values = torch.stack(maxima)
    if not torch.isfinite(values).all():
        raise FloatingPointError("nonfinite training result")
    return dict(tensors=len(left), max_abs=values.max().item(),
                largest_tensor=list(left)[int(values.argmax())],
                relative_l2=(dd / aa) ** .5 if aa else None,
                cosine=ab / (aa * bb) ** .5 if aa and bb else None)


def _compare(ref, other):
    logits, loss, grads, buffers = ref
    y, value, dy, running = other
    return dict(max_abs_logits=(logits - y).abs().max().item(),
                prediction_changes=int((logits.argmax(1) != y.argmax(1)).sum()),
                loss_delta=value - loss, gradients=_difference(grads, dy),
                bn_buffers=_difference(buffers, running))


def _step(model, method, data, labels, *, retain=False):
    params = dict(model.named_parameters())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start, split, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    begin = perf_counter_ns()
    start.record()
    logits = run(model, method, data).mean(0)
    loss = cross_entropy(logits, labels)
    split.record()
    if retain and method == "sj_cupy" and not has_atgf(loss):
        raise AssertionError("missing CuPy training ATGF")
    gradients = torch.autograd.grad(loss, tuple(params.values()))
    end.record()
    torch.cuda.synchronize()
    wall = (perf_counter_ns() - begin) / 1000
    if retain:
        return (logits.detach(), loss.item(), dict(zip(params, gradients)),
                {k: t.clone() for k, t in model.named_buffers()})
    return dict(forward_us=start.elapsed_time(split) * 1000,
                backward_us=split.elapsed_time(end) * 1000, wall_us=wall,
                peak_added_bytes=torch.cuda.max_memory_allocated() - initial)


def benchmark(config, saved, prior, repeats):
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    images, labels = next(iter(loader))
    rng = train_cifar._eval_rng(config)
    spikes = train_cifar._encode(config, images.cuda(), rng)
    dense, labels = spikes.unpack().float(), labels.cuda()
    base = PackedResNet(**train_cifar._model_config(config), backend="cuda")
    base.load_state_dict(saved["model"], strict=True)
    base.cuda().train()
    names = ["torch", "sj_torch", "sj_cupy", "saved", "replay"]
    if prior is not None:
        names += ["prior_saved", "prior_replay"]
    models = {k: clone(k, base) for k in names}

    def execute(name, retain=False):
        x = spikes if is_packed(name) else dense
        with _native(prior if name.startswith("prior_") else None):
            return _step(models[name], name, x, labels, retain=retain)

    # The first forward updates each independent model's BN buffers once.
    reference, packed, differences = execute("torch", True), {}, {}
    for name in names[1:]:
        actual = execute(name, True)
        if name.startswith("sj_"):
            target = (*reference[:2], *({sj_key(k): t for k, t in d.items()}
                                       for d in reference[2:]))
        else:
            target = reference
            packed[name] = actual
        differences[name] = _compare(target, actual)
    paired = {"replay_vs_saved": _compare(packed["saved"], packed["replay"])}
    if prior is not None:
        for key in ("saved", "replay"):
            paired[key + "_vs_prior"] = _compare(packed["prior_" + key], packed[key])
    loss = reference[1]
    del reference, packed, target, actual
    results = {k: [] for k in names}
    for name in names:
        for _ in range(2):
            execute(name)
    shuffle = random.Random(config.seed)
    orders = []
    for i in range(repeats):
        if i % len(names) == 0:
            shuffle.shuffle(names)
        orders.append(names[:])
        for name in names:
            results[name].append(execute(name))
        names = names[1:] + names[:1]
    summary = {}
    for name, samples in results.items():
        summary[name] = {k: (max if k == "peak_added_bytes" else median)(
            row[k] for row in samples) for k in samples[0]}
        summary[name]["images_per_second"] = len(labels) * repeats * 1e6 / sum(
            row["wall_us"] for row in samples)
    return dict(dataset=config.dataset, epoch=saved["epoch"], model=config.model,
                bn_mode=config.bn_mode, steps=config.steps, batch=len(labels), seed=config.seed,
                payload_sha256=hashlib.sha256(spikes.payload.cpu().numpy().tobytes()).hexdigest(),
                split="test" if config.test else ("validation" if config.val_size else "test"),
                cupy_atgf_observed=True, loss_torch=loss, vs_torch=differences, paired=paired,
                summary=summary, samples=results, order=orders, dtype="FP32", tf32=False,
                timing="CUDA events for forward with CE and backward, synchronized wall total. "
                       "Prepared batch, SJ state reset, no optimizer, all parameter gradients. "
                       "Repeated first batch on separate train-mode model copies. No checkpoint writes.")


def main(argv=None):
    import cupy
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--repeats", type=int, default=14)
    options, rest = parser.parse_known_args(argv)
    if options.repeats < 1:
        parser.error("positive repeats required")
    args, cfg, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=1)
    if args.output.suffix != ".json" or args.no_training_probe or cfg.max_eval_batches != 1:
        parser.error("use a .json output, one batch and the mandatory training probe")
    if (torch.cuda.current_stream() != torch.cuda.default_stream() or
            cupy.cuda.get_current_stream().ptr != torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("use a shared default stream")
    prior = None
    if options.baseline:
        spec = importlib.util.spec_from_file_location("prior.snngrow_backend", options.baseline)
        prior = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prior)
        if prior is _backend.cuda_extension():
            raise ValueError("baseline must be a different build")
    previous = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        result = benchmark(cfg, saved, prior, options.repeats)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
