# SPDX-License-Identifier: Apache-2.0
"""Compare CIFAR cross-entropy gradients at a fixed checkpoint.

python -m tools.analyze_cifar_gradients --resume runs/cifar/best.pt --data data \
    --batch-size 16 --max-eval-batches 8 --output gradients.json [--metrics metrics.jsonl] \
    [--direct-reference | --batched-reference]

The same encoded batch is used for each method and BN condition. The
checkpoint is never updated. Saved autograd tensors are offloaded to CPU.
"""
import argparse
from contextlib import contextmanager
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from snngrow.experimental import PackedConvBNNeuron, PackedResNet
from . import compare_cifar, diagnose_cifar, train_cifar
from .resnet_reference import torch_resnet


_PAIRS = (("saved", "torch"), ("replay", "torch"), ("replay", "saved"))
_CONDITIONS = ("train_bn", "frozen_bn")


def _gradients(reference, candidate):
    """Accumulate FP64 dot products without concatenating a network-sized vector."""
    if reference.keys() != candidate.keys():
        raise ValueError("parameter sets must match")
    sums = {}
    for name, ref in reference.items():
        other = candidate[name]
        if ref.shape != other.shape:
            raise ValueError(f"gradient shape mismatch for {name}")
        x = ref.reshape(-1).numpy()
        y = other.reshape(-1).numpy()
        delta = np.subtract(y, x, dtype=np.float64)

        def dot(a, b):
            return float(np.einsum("i,i->", a, b, dtype=np.float64))

        parts = dot(x, x), dot(y, y), dot(x, y), dot(delta, delta)
        if not all(math.isfinite(v) for v in parts):
            raise FloatingPointError(f"nonfinite gradient for {name}")
        groups = ["all", name.split(".")[0]]
        if name in ("stem.conv.weight", "fc.weight"):
            groups.append(name)
        if name.endswith(".cell.w"):
            groups.append("plif_w")
        for group in groups:
            acc = sums.setdefault(group, [0.] * 4)
            for i, value in enumerate(parts):
                acc[i] += value
    result = {}
    for group, (xx, yy, xy, dd) in sums.items():
        cos = max(-1., min(1., xy / math.sqrt(xx * yy))) if xx and yy else None
        result[group] = dict(cosine=cos, relative_l2=math.sqrt(dd / xx) if xx else None,
                             delta_l2=math.sqrt(dd), reference_l2=math.sqrt(xx),
                             candidate_l2=math.sqrt(yy))
    return result


def _stats(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return dict(defined=0, mean=None, median=None, min=None, max=None)
    return dict(defined=len(valid), mean=mean(valid), median=median(valid),
                min=min(valid), max=max(valid))


def _correlation(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    a, b = np.asarray(pairs, dtype=np.float64).T
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


@contextmanager
def _condition(model, frozen, replay):
    # Saved and replayed calls must start from identical BN buffers. Freeze
    # only the BN modules for the ablation, keeping train-time gradients.
    buffers = [(b, b.detach().clone()) for b in model.buffers()]
    flags = [(m, m.training, getattr(m, "memory_efficient", None)) for m in model.modules()]
    try:
        model.train()
        for m in model.modules():
            if frozen and isinstance(m, nn.BatchNorm2d):
                m.eval()
            if isinstance(m, (PackedResNet, PackedConvBNNeuron)):
                m.memory_efficient = replay
        yield
    finally:
        with torch.no_grad():
            for buf, saved in buffers:
                buf.copy_(saved)
        for module, training, memory in flags:
            module.training = training
            if memory is not None:
                module.memory_efficient = memory


def _step(model, spikes, target, method, frozen, captures, differences, *, direct_reference=False):
    @torch.no_grad()
    def observe(cell, events, level):
        for key, records in captures.items():
            if cell not in records:
                raise RuntimeError("missing or repeated packed cell")
            differences[key][cell] = diagnose_cifar._first(records.pop(cell), events, level)

    with _condition(model, frozen, method == "replay"), torch.enable_grad():
        with torch.autograd.graph.save_on_cpu():
            if method == "torch":
                logits = torch_resnet(model, spikes.unpack().float(), observer=observe,
                                      direct=direct_reference).mean(0)
            else:
                with diagnose_cifar._capture(model) as recorded:
                    logits = model(spikes)
                captures[method] = {cell: out.detach() for cell, out in recorded.items()}
                recorded.clear()
            loss = F.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite cross entropy")
        params = dict(model.named_parameters())
        gradients = torch.autograd.grad(loss, tuple(params.values()))
        return dict(loss=loss.item(), logits=logits.detach().cpu(),
                    gradients={k: g.detach().cpu() for k, g in zip(params, gradients)})


def _first_rows(order, differences, changed):
    if not order or len(order) != len(differences):
        raise RuntimeError("incomplete cell diagnostics")
    hits, times, margins = (torch.stack(v) for v in zip(*(differences[c] for c in order)))
    hit, layer = hits.max(0)
    index = torch.arange(layer.numel(), device=layer.device)
    return torch.stack((layer.masked_fill(hit == 0, -1), times[layer, index],
                        margins[layer, index], changed.to(layer.device)), 1).cpu()


def _batch(model, spikes, labels, frozen, *, direct_reference=False):
    captures, values = {}, {}
    differences = {"saved": {}, "replay": {}}
    for key in differences:
        values[key] = _step(model, spikes, labels, key, frozen, captures, differences)
    order = tuple(captures["saved"])
    if tuple(captures["replay"]) != order:
        raise RuntimeError("inconsistent packed layer order")
    values["torch"] = _step(model, spikes, labels, "torch", frozen, captures, differences,
                            direct_reference=direct_reference)
    if any(captures.values()):
        raise RuntimeError("unmatched packed cells")
    names = {m: name for name, m in model.named_modules()}
    batch = dict(samples=len(labels), loss={k: v["loss"] for k, v in values.items()}, pairs={})
    events = {}
    for candidate, reference in _PAIRS:
        a, b = values[candidate], values[reference]
        changed = a["logits"].argmax(1) != b["logits"].argmax(1)
        row = dict(loss_delta=a["loss"] - b["loss"], prediction_changes=int(changed.sum()),
                   max_abs_logits=float((a["logits"] - b["logits"]).abs().max()),
                   gradients=_gradients(b["gradients"], a["gradients"]))
        if reference == "torch":
            events[candidate] = rows = _first_rows(order, differences[candidate], changed)
            hit = rows[:, 0] >= 0
            row["spike_divergent"] = int(hit.sum())
            row["near_threshold"] = int((hit & (rows[:, 2].abs() <= 1e-5)).sum())
        batch["pairs"][candidate + "_vs_" + reference] = row
    return batch, [names[c] for c in order], events


def _summarize(batches, layers, steps, events):
    samples = sum(r["samples"] for r in batches)
    losses = {name: sum(b["loss"][name] * b["samples"] for b in batches) / samples
              for name in batches[0]["loss"]}
    summary = dict(mean_cross_entropy=losses, pairs={}, batches=batches)
    for name in batches[0]["pairs"]:
        rows = [b["pairs"][name] for b in batches]
        groups = {group: {key: _stats([r["gradients"][group][key] for r in rows])
                          for key in fields} for group, fields in rows[0]["gradients"].items()}
        result = dict(gradients=groups, loss_delta=_stats([r["loss_delta"] for r in rows]),
                      prediction_changes=sum(r["prediction_changes"] for r in rows),
                      max_abs_logits=max(r["max_abs_logits"] for r in rows))
        if name.endswith("_vs_torch"):
            data = torch.cat(events[name.split("_")[0]])
            result["first_spike"] = diagnose_cifar._summary(data, layers, steps)
            result["changed_first_spike"] = diagnose_cifar._summary(data[data[:, 3].bool()], layers, steps)
            errors = [r["gradients"]["all"]["relative_l2"] for r in rows]
            rates = [r["near_threshold"] / b["samples"] for r, b in zip(rows, batches)]
            result["near_fraction_vs_relative_l2_pearson"] = _correlation(rates, errors)
        summary["pairs"][name] = result
    return summary


def _analyze(config, model, loader, *, direct_reference=False):
    gen = train_cifar._eval_rng(config)
    digest, layers = hashlib.sha256(), None
    results = {key: [] for key in _CONDITIONS}
    events = {key: {"saved": [], "replay": []} for key in _CONDITIONS}
    for i, (images, target) in enumerate(islice(loader, config.max_eval_batches)):
        spikes = train_cifar._encode(config, images.to(config.device), gen)
        digest.update(spikes.payload.cpu().numpy().tobytes())
        labels = target.to(config.device)
        for condition in _CONDITIONS:
            batch, order, rows = _batch(model, spikes, labels, condition == "frozen_bn",
                                        direct_reference=direct_reference)
            if layers is not None and layers != order:
                raise RuntimeError("layer order changed")
            layers = order
            results[condition].append(dict(batch=i + 1, **batch))
            for key, value in rows.items():
                events[condition][key].append(value)
    if not layers:
        raise RuntimeError("empty probe split")
    report = {k: _summarize(results[k], layers, config.steps, events[k]) for k in _CONDITIONS}
    report.update(samples=sum(b["samples"] for b in results["train_bn"]),
                  batches=len(results["train_bn"]), layer_order=layers, payload_sha256=digest.hexdigest(),
                  optimizer_steps=0, bn_buffers_restored=True, calibration_applied=False,
                  direct_reference=bool(direct_reference),
                  reference_convolution=("F.unfold + torch.bmm" if direct_reference == "bmm" else
                                         "F.unfold + torch.matmul" if direct_reference else "F.conv2d"),
                  reference_k_layout=("C,R,S with S fastest. GEMM controls the reduction order."
                                      if direct_reference else "backend selected"),
                  saved_tensor_offload="cpu", near_threshold_abs_le=1e-5,
                  protocol="FP32, time-mean logits, batch-mean cross entropy, identical weights and spikes.",
                  comparisons="A_vs_B uses B as reference. Gradient statistics weight batches equally. "
                              "Zero-norm denominators and undefined correlations yield null.",
                  ablation="Only BatchNorm switches to eval for frozen_bn. Replay is requested for "
                           "eligible blocks. Native torch BN replay requires training statistics.",
                  interpretation="First spike uses packed layer order, then time and C,H,W. "
                                 "BatchNorm couples samples. Associations do not establish causation "
                                 "or measure a difference in optimizer trajectories.")
    return report


def _trend(rows, config, checkpoint_epoch):
    if not rows:
        raise ValueError("empty metrics log")
    split = "validation" if config.val_size else "test"
    for i, row in enumerate(rows):
        if (row["dataset"] != config.dataset or row["model"] != config.model or
                row["profile"] != config.profile or row["fake"] or row["limited"] or
                row.get("eval_split", "test") != split):
            raise ValueError("metrics do not match the full checkpoint training configuration")
        if i and row["epoch"] != rows[i - 1]["epoch"] + 1:
            raise ValueError("metrics epochs must be consecutive")
    best = max(rows, key=lambda r: r["eval"]["top1"])
    result = dict(first_epoch=rows[0]["epoch"], last_epoch=rows[-1]["epoch"], epochs=len(rows),
                  eval_split=split, checkpoint_epoch=checkpoint_epoch,
                  epochs_after_checkpoint=sum(row["epoch"] > checkpoint_epoch for row in rows),
                  best_eval_epoch=best["epoch"], best_eval_top1=best["eval"]["top1"],
                  final_top1_gap_pp=rows[-1]["train"]["top1"] - rows[-1]["eval"]["top1"],
                  scope="Recorded epochs only. The log does not identify a unique training run.")
    for section in ("train", "eval"):
        for metric in ("loss", "top1"):
            values = [float(row[section][metric]) for row in rows]
            if not all(map(math.isfinite, values)):
                raise ValueError("nonfinite training metrics")
            tail = values[-5:]
            x = np.arange(len(tail), dtype=float)
            x -= x.mean()
            slope = float(x @ tail / (x @ x)) if len(tail) > 1 else None
            result[f"{section}_{metric}"] = dict(first=values[0], last=values[-1],
                                                 delta=values[-1] - values[0], tail_epochs=len(tail),
                                                 tail_slope_per_epoch=slope)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--metrics", type=Path)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--batched-reference", dest="direct_reference", action="store_const",
                           const="bmm", default=False, help="use independent per-frame FP32 GEMMs")
    reference.add_argument("--direct-reference", action="store_true",
                        help="use unfold and FP32 matrix multiplication in the dense reference only")
    extra, rest = parser.parse_known_args(argv)
    args, config, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=8)
    if args.output.exists():
        raise FileExistsError("choose a new output file")
    trend = None
    if extra.metrics:
        with extra.metrics.open(encoding="utf8") as f:
            trend = _trend([json.loads(line) for line in f if line.strip()], config, saved["epoch"])
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    settings = train_cifar._model_config(config)
    model = PackedResNet(**settings, backend="cuda")
    model.load_state_dict(saved["model"], strict=True)
    epoch = saved["epoch"]
    del saved
    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        model.cuda()
        with torch.autocast("cuda", enabled=False):
            report = _analyze(config, model, loader, direct_reference=extra.direct_reference)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before
    report.update(epoch=epoch, dataset=config.dataset, model=config.model, settings=settings,
                  split="validation" if config.val_size and not config.test else "test",
                  split_size=len(loader.dataset), seed=config.seed, batch_size=config.batch_size,
                  steps=config.steps, encoding=config.encoding, tf32=False, training_trend=trend,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report


if __name__ == "__main__":
    main()
