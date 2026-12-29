# SPDX-License-Identifier: Apache-2.0
r"""Freeze SEW-ADD schedules and compare them on disjoint CIFAR batches.

python -m tools.benchmark_schedule_holdout --resume best.pt --data data \
    --prior-plan docs/research/packed-dispatch.json --batch-size 16 --max-eval-batches 72 --skip 40 \
    --add-backend auto --bn-mode stats --output holdout.json

Calibrate on batch 1 with guards 2..4. Advance the encoder over the entire
gap. Batch numbers are one-based and --max-eval-batches is inclusive.
"""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import random
from statistics import median

import torch

from snngrow.experimental import PackedResNet
from . import benchmark_cifar_training as training
from . import compare_cifar, diagnose_cifar, train_cifar


def _split(skip, last):
    if skip < 4 or last <= skip:
        raise ValueError("need four calibration batches and a disjoint holdout")
    return range(1, 5), range(skip + 1, last + 1)


def _flips(reference, candidate, table):
    """Compare canonical packed payloads. Padding bits are zero by contract."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("different or empty sets of firing cells")
    counts = []
    for name, a in reference.items():
        b = candidate[name]
        if a.shape != b.shape or a.device != b.device:
            raise ValueError("incompatible spike tensors")
        counts.append(table[(a._data ^ b._data).long()].sum())
    return dict(zip(reference, torch.stack(counts).tolist()))


def _summary(rows):
    result = {}
    for key in rows[0]["timing"]:
        trials = [r["timing"][key] for r in rows]
        wall = [v["wall_us"] for v in trials]
        pairs = [r["pairs"][key] for r in rows if key in r["pairs"]]
        entry = dict(wall_median_us=median(wall),
                     images_per_second=1e6 * sum(r["samples"] for r in rows) / sum(wall),
                     peak_added_bytes=max(v["peak_added_bytes"] for v in trials),
                     median_paired_speedup=median(r["timing"]["gate"]["wall_us"] / w
                                                  for r, w in zip(rows, wall)))
        if pairs:
            errors = [v["gradients"]["relative_l2"] for v in pairs
                      if v["gradients"]["relative_l2"] is not None]
            entry.update(flips=sum(v["flips"] for v in pairs),
                         flip_batches=sum(v["flips"] > 0 for v in pairs),
                         prediction_changes=sum(v["prediction_changes"] for v in pairs),
                         max_abs_logits=max(v["max_abs_logits"] for v in pairs),
                         max_abs_gradient=max(v["gradients"]["max_abs"] for v in pairs),
                         relative_l2_defined=len(errors),
                         max_relative_l2=max(errors, default=None),
                         median_relative_l2=median(errors) if errors else None)
        result[key] = entry
    return result


def _models(config, saved, prior, calibration, repeats):
    settings = train_cifar._model_config(config)
    if settings["sew"] != "ADD" or settings["add_backend"] != "auto":
        raise ValueError("requires a SEW-ADD network and --add-backend auto")

    def build(memory, add):
        opts = dict(settings, memory_efficient=memory, add_backend=add)
        model = PackedResNet(**opts, backend="cuda")
        model.load_state_dict(saved["model"], strict=True)
        return model.cuda().train()

    sample = calibration[0]
    if tuple(prior["shape"]) != sample.shape or prior["precision"] != "torch.float32":
        raise ValueError("prior schedule does not target the measured shape and dtype")
    old = build("auto", "auto")
    old.restore_schedule_(prior)
    new = build("auto", "auto")
    plan = new.calibrate_(sample, guard_samples=calibration[1:], repeats=repeats)
    models = dict(gate=build(False, "auto"), prior=old, new=new,
                  ordered=build(False, "ordered"), counted=build(False, "counted"))
    return models, plan


def _measure(models, buffers, spikes, labels, order, table):
    @torch.no_grad()
    def reset(name):
        for live, initial in buffers[name]:
            live.copy_(initial)

    def observe(name):
        model = models[name]
        reset(name)
        names = {m: k for k, m in model.named_modules()}
        with diagnose_cifar._capture(model) as events:
            values = training._step(model, "scheduled", spikes, labels, retain=True)
        return values, {names[cell]: event.detach() for cell, event in events.items()}

    # No hooks, copies, host comparisons or allocator resets inside timed spans.
    timing = {}
    for name in order:
        reset(name)
        timing[name] = training._step(models[name], "scheduled", spikes, labels)
    reference, trace = observe("gate")
    pairs = {}
    for name in models:
        if name == "gate":
            continue
        trial, events = observe(name)
        counts = _flips(trace, events, table)
        pairs[name] = dict(**training._compare(reference, trial),
                           flips=sum(counts.values()),
                           layers={k: v for k, v in counts.items() if v})
        del trial, events
    return dict(samples=len(labels), order=order[:], timing=timing, pairs=pairs,
                decisions=sum(t.numel for t in trace.values()))


def benchmark(config, saved, prior, skip, repeats):
    initial, held = _split(skip, config.max_eval_batches)
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    gen = train_cifar._eval_rng(config)
    shuffle = random.Random(config.seed)
    guard_digest, holdout_digest = hashlib.sha256(), hashlib.sha256()
    table = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.uint8,
                         device=config.device)
    calibration, rows = [], []
    for batch, (x, y) in enumerate(islice(loader, config.max_eval_batches), 1):
        train_cifar._wait_for_cooling()
        spikes = train_cifar._encode(config, x.to(config.device), gen)
        if len(y) != config.batch_size or (calibration and spikes.shape != calibration[0].shape):
            raise ValueError("all batches must have the calibrated full shape")
        if batch in initial:
            calibration.append(spikes)
            guard_digest.update(spikes.payload.cpu().numpy().tobytes())
            if batch == initial[-1]:
                models, plan = _models(config, saved, prior, calibration, repeats)
                buffers = {k: [(b, b.detach().clone()) for b in m.buffers()]
                           for k, m in models.items()}
                order = list(models)
                # Warm up on calibration data only. Each scored step starts
                # with the original checkpoint's running mean and variance.
                for model in models.values():
                    for _ in range(2):
                        training._step(model, "scheduled", spikes, y.to(config.device))
        if batch not in held:
            continue
        holdout_digest.update(spikes.payload.cpu().numpy().tobytes())
        if len(rows) % len(order) == 0:
            shuffle.shuffle(order)
        rows.append(dict(batch=batch, **_measure(models, buffers, spikes, y.to(config.device),
                                                 order, table)))
        order = order[1:] + order[:1]
    if len(rows) != len(held):
        raise ValueError("requested holdout exceeds available batches")
    return dict(dataset=config.dataset, model=config.model, epoch=saved["epoch"], seed=config.seed,
                split="test" if config.test or not config.val_size else "validation",
                steps=config.steps, encoding=config.encoding, batch_size=config.batch_size,
                samples=sum(r["samples"] for r in rows), decisions=sum(r["decisions"] for r in rows),
                calibration_batches=list(initial), calibration_sha256=guard_digest.hexdigest(),
                first_batch=held[0], last_batch=held[-1], payload_sha256=holdout_digest.hexdigest(),
                prior=prior["chosen"], calibration=plan, summary=_summary(rows), batches=rows,
                dtype="FP32", tf32=False, cudnn_deterministic=True, optimizer_steps=0,
                protocol="Fixed checkpoint, independent training copies with restored BN buffers. "
                         "Gate uses saved activations with uncalibrated auto ADD. Counted and ordered use "
                         "saved activations. Prior and new retain chosen memory and ADD layouts. "
                         "All errors against gate. XOR counts cover every emitted neuron bit. "
                         "Timings use prepared spikes, forward, CE, all parameter gradients and "
                         "CUDA synchronization. Hooked correctness passes timed separately and "
                         "excluded. No fitting on held batches.")


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--skip", type=int, default=40)
    parser.add_argument("--prior-plan", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7, help="calibration timing repeats")
    options, rest = parser.parse_known_args(argv)
    args, config, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=72)
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("choose a fresh .json output path")
    if options.repeats < 1 or args.no_training_probe:
        parser.error("require positive calibration repeats and a training probe")
    prior = json.loads(options.prior_plan.read_text(encoding="utf8"))
    # Accept the original calibration report or the published P10.9 archive.
    if "multi_batch" in prior:
        prior = prior["multi_batch"]["profile"]
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    previous = cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32
    try:
        cudnn.deterministic = True
        cudnn.benchmark = cudnn.allow_tf32 = matmul.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            report = benchmark(config, saved, prior, options.skip, options.repeats)
    finally:
        cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32 = previous
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return report


if __name__ == "__main__":
    main()
