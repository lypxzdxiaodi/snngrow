# SPDX-License-Identifier: Apache-2.0
"""Find cross-precision threshold flips on validation inputs of one CIFAR model.

python -m tools.trace_amp_divergence ROOT --dataset cifar10 --seed 2026 --weights fp16

Each batch is encoded once. Run both autocast formats twice on the same
checkpoint, with a native stem and with only the stem outside autocast.
Optionally pass --stem-margin 0.001 to recompute near-threshold trajectories
with FP32 weights. This adds a third pair of passes. Model edges stay packed.
Only diagnostic XOR masks and selected stencil gates are decoded. Read
pre-reset voltages from the same CUDA kernel that produced the spikes.
First means packed execution order, then time, then C/H/W storage order.
This single-threaded probe temporarily instruments the temporal kernel.
Do not interpret timing or allocation in this mode as model performance.
"""
import argparse
from contextlib import nullcontext
from itertools import islice
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from snngrow.experimental import PackedSpikes, block, resnet, temporal
from snngrow.training import cifar
from tools.summarize_amp_training import AMPS, MODELS, summarize


def _first(left, right, threshold):
    """Return first timestep, signed margins and total differing sites per sample."""
    a, va = left
    b, vb = right
    if a.shape != b.shape or a.shape != va.shape or a.shape != vb.shape:
        raise ValueError("inconsistent spike or voltage shapes")
    diff = PackedSpikes._owned(a._data ^ b._data, a.shape).unpack().flatten(2)
    hits, pos = diff.to(torch.uint8).max(2)
    any_hit, t = hits.max(0)
    n = torch.arange(len(t), device=t.device)
    loc = (t, n, pos[t, n])
    ma, mb = va.flatten(2)[loc] - threshold, vb.flatten(2)[loc] - threshold
    return t.masked_fill(any_hit == 0, -1), ma, mb, diff.sum((0, 2), dtype=torch.int32)


def _near(voltage, threshold, margin):
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("expected a finite positive voltage margin")
    return ((voltage - threshold).abs() <= margin).any(dim=0)


def _repair(x, weight, current, mask):
    """Overwrite only selected [N,C,H,W] trajectories with packed RGB 3x3 sums.

    Replay their entire time axis because a changed reset affects later steps.
    Limit scratch storage even for a large margin. Do not sum across taps in a
    parallel reduction as that would change the native FP32 addition order.
    """
    t, n, _, h, w = x.shape
    selected = mask.nonzero()
    step = torch.arange(t, device=x.device)[:, None, None]
    taps = torch.arange(27, device=x.device)
    for sites in selected.split(32768):
        if not len(sites):
            continue
        b, out, row, col = sites.unbind(1)
        y = row[:, None] + (taps // 3) % 3 - 1
        z = col[:, None] + taps % 3 - 1
        valid = (y >= 0) & (y < h) & (z >= 0) & (z < w)
        pos = (((step * n + b[:, None]) * 3 + taps // 9) * h + y) * w + z
        pos.masked_fill_(~valid, 0)
        gates = ((x._data[pos >> 3] >> (pos & 7)) & 1).bool() & valid
        values = weight.flatten(1)[out]
        total = weight.new_zeros((t, len(sites)))
        for gate, value in zip(gates.unbind(-1), values.unbind(-1)):
            total.add_(torch.where(gate, value, 0.))
        current[:, b, out, row, col] = total
    return len(selected)


class _Selective:
    """Two-pass evaluation probe. Each precision makes its own selection."""
    def __init__(self, margin):
        self.margin = margin
        self.counts = {amp: dict(selected=0, total=0) for amp in AMPS}

    def prepare(self, stem, x, dtype, verify):
        conv = stem.conv
        if (stem.training or stem.bn_mode != "torch" or conv.weight.dtype != torch.float32
                or conv.weight.shape[1:] != (3, 3, 3) or conv.bias is not None or conv.groups != 1
                or conv.stride != (1, 1) or conv.padding != (1, 1) or conv.dilation != (1, 1)):
            raise ValueError("expected the evaluation RGB CIFAR stem with torch BN")
        # Reuse the same BN and temporal kernels as the normal evaluation path.
        current = conv(x)
        native = temporal._forward
        voltages = []

        def capture(current, state, w, scale, offset, config, save, slope, tracing):
            result = native(current, state, w, scale, offset, config, True, False, False)
            voltages.append(result[2])
            return result

        with patch.object(conv, "forward", lambda _: current), patch.object(temporal, "_forward", capture):
            stem(x)
        voltage, = voltages
        mask = _near(voltage, stem.cell.v_threshold, self.margin)
        counts = self.counts["fp16" if dtype == torch.float16 else "bf16"]
        with torch.autocast("cuda", enabled=False):
            counts["selected"] += _repair(x, conv.weight, current, mask)
            counts["total"] += mask.numel()
            if verify:
                # One batch only. The control does not supply any repair values.
                if not torch.equal(current[:, mask], conv(x)[:, mask]):
                    raise RuntimeError("selective current differs from FP32 stem")
        return patch.object(conv, "forward", lambda _: current)


def _trace(model, x, dtype, promote, verify):
    names = {module: name for name, module in model.named_modules()}
    forward = temporal._forward
    stem = model.stem.forward
    records = {}
    voltages = []

    def save(current, state, w, scale, offset, config, save, slope, tracing):
        if save or slope or tracing:
            raise RuntimeError("expected eager evaluation without autograd")
        result = forward(current, state, w, scale, offset, config, True, False, False)
        voltages.append(result[2])
        return result

    def observe(current, cell, *args, **kwargs):
        name = names[cell]
        if name in records:
            raise RuntimeError("repeated neuron call")
        spikes, state = temporal.packed_temporal(current, cell, *args, **kwargs)
        if len(voltages) != 1:
            raise RuntimeError("expected one CUDA voltage trace")
        records[name] = (spikes, voltages.pop(), cell.v_threshold)
        return spikes, state

    def fp32(*args, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return stem(*args, **kwargs)

    if isinstance(promote, _Selective):
        with torch.autocast("cuda", dtype=dtype):
            control = promote.prepare(model.stem, x, dtype, verify)
    else:
        control = patch.object(model.stem, "forward", fp32) if promote else nullcontext()
    with torch.autocast("cuda", dtype=dtype), control:
        if verify:
            baseline = model(x)
        with patch.object(temporal, "_forward", save), patch.object(block, "packed_temporal", observe), \
                patch.object(resnet, "packed_temporal", observe):
            logits = model(x)
        if verify and not torch.equal(baseline, logits):
            raise RuntimeError("saving voltages changed logits")
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    return records, logits.topk(5, dim=1).indices[:, 0]


def _paired(model, x, promote, verify):
    left, a = _trace(model, x, torch.float16, promote, verify)
    right, b = _trace(model, x, torch.bfloat16, promote, verify)
    names = tuple(left)
    if not names or names[0] != "stem.cell" or names != tuple(right):
        raise RuntimeError("inconsistent neuron execution order")
    rows = []
    for name in names:
        sa, va, threshold = left.pop(name)
        sb, vb, other = right.pop(name)
        if threshold != other:
            raise RuntimeError("inconsistent neuron thresholds")
        rows.append(_first((sa, va), (sb, vb), threshold))
    times, ma, mb, flips = [torch.stack(v) for v in zip(*rows)]
    any_hit, layer = (times >= 0).to(torch.uint8).max(0)
    loc = (layer, torch.arange(len(layer), device=a.device))
    result = torch.stack((a, b, layer.masked_fill(any_hit == 0, -1), times[loc],
                          ma[loc], mb[loc], flips[0], flips[-1]), 1)
    return names, result.cpu()


def _group(rows, names, steps):
    a, b, layer, t, ma, mb, start, end = rows.T
    hit = layer >= 0
    if not torch.isfinite(rows).all() or ((ma[hit] >= 0) == (mb[hit] >= 0)).any():
        raise ValueError("invalid first-flip voltages")
    result = dict(samples=len(rows), no_flip=int((~hit).sum()), predictions_differ=int((a != b).sum()),
                  stem_flip_sites=int(start.double().sum()), last_flip_sites=int(end.double().sum()))
    if not hit.any():
        return result
    ia, ib = ma[hit].abs().double(), mb[hit].abs().double()
    result.update(first_by_layer_step={
        name: torch.bincount(t[layer == i].long(), minlength=steps).tolist()
        for i, name in enumerate(names) if (layer == i).any()},
        fp16_at_or_above=int((ma[hit] >= 0).sum()),
        both_within_1e_3=int((torch.maximum(ia, ib) <= .001).sum()),
        both_within_1e_2=int((torch.maximum(ia, ib) <= .01).sum()))
    for amp, m in zip(AMPS, (ia, ib)):
        result[amp + "_abs_margin"] = dict(mean=m.mean().item(), p50=m.quantile(.5).item(),
                                            p95=m.quantile(.95).item(), maximum=m.max().item())
    return result


def _summary(native, control, labels, names, steps, selective=None):
    if native.shape != control.shape or native.shape != (len(labels), 8) or not len(labels):
        raise ValueError("expected matched, nonempty validation rows")
    if (control[:, 6] != 0).any() or (control[:, 2] == 0).any():
        raise RuntimeError("FP32 stem produced inconsistent spikes")
    report = {}
    groups = [("native", native), ("fp32_stem", control)]
    if selective is not None:
        groups.append(("selective_stem", selective))
    for key, rows in groups:
        diff = rows[:, 0] != rows[:, 1]
        report[key] = dict(all=_group(rows, names, steps),
                           disagree=_group(rows[diff], names, steps),
                           agree=_group(rows[~diff], names, steps),
                           correct={a: int((rows[:, i] == labels).sum()) for i, a in enumerate(AMPS)})
        if key != "native":
            before = native[:, 0] != native[:, 1]
            report["paired" if key == "fp32_stem" else "selective_paired"] = dict(
                disagreement_removed=int((before & ~diff).sum()),
                disagreement_introduced=int((~before & diff).sum()),
                disagreement_persisted=int((before & diff).sum()))
    return report


@torch.no_grad()
def _evaluate(config, model, batches, stem_margin=None):
    if config.test or config.fake or config.val_size <= 0 or batches is not None and batches < 1:
        raise ValueError("require a nonempty real validation split")
    loader = cifar._loader(config, False, cifar._eval_rng(config, loader=True))
    rng = cifar._eval_rng(config)
    names = None
    native, control, labels, repaired = [], [], [], []
    probes = [(False, native), (True, control)]
    if stem_margin is not None:
        selective = _Selective(stem_margin)
        probes.append((selective, repaired))
    for images, targets in islice(loader, batches):
        cifar._wait_for_cooling()
        packed = cifar._encode(config, images.to(config.device, non_blocking=True), rng)
        for promote, results in probes:
            order, rows = _paired(model, packed, promote, not results)
            if names is not None and order != names:
                raise RuntimeError("neuron order changed across passes")
            names = order
            results.append(rows)
        labels.append(targets)
    if not labels:
        raise ValueError("empty loader")
    y = torch.cat(labels)
    expected = config.val_size if batches is None else min(config.val_size, batches * config.batch_size)
    if len(y) != expected:
        raise ValueError("incomplete validation split")
    result = _summary(torch.cat(native), torch.cat(control), y, names, config.steps,
                      torch.cat(repaired) if repaired else None)
    if repaired:
        result["selective_stem"].update(margin=stem_margin, trajectories=selective.counts)
    return result


def compare(root, dataset, seed, weights, *, validation_seed=2026, data=None, batches=None,
            stem_margin=None):
    root = Path(root)
    report = summarize(root, datasets=(dataset,), seeds=(seed,), validation_seed=validation_seed)
    if not report["strict_complete"] or not report["tests_complete"]:
        raise ValueError("expected complete paired checkpoint histories")
    run = report["datasets"][dataset]["pairs"][0][weights]
    path = root / str(seed) / weights / dataset / "best.pt"
    argv = ["--resume", str(path), "--eval-only", "--device", "cuda"]
    if data is not None:
        argv.extend(["--data", str(data)])
    config, state = cifar._arguments(argv)
    if config.amp != weights or state["epoch"] != run["best_epoch"] or config.bn_mode != "torch":
        raise ValueError("expected audited best checkpoint and torch BN")
    model = cifar._build_model(config, state).eval()
    previous = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = config.deterministic_cudnn
        result = _evaluate(config, model, batches, stem_margin)
    finally:
        torch.backends.cudnn.deterministic = previous
    n = result["native"]["all"]["samples"]
    if n == config.val_size:
        top1 = 100 * result["native"]["correct"][weights] / n
        if abs(top1 - state["best_top1"]) > 1e-7:
            raise ValueError(f"native validation mismatch: {top1} vs {state['best_top1']}")
    return dict(dataset=dataset, seed=seed, validation_seed=validation_seed, weights=weights,
                epoch=run["best_epoch"], model=config.model, steps=config.steps, split="validation",
                full_split=n == config.val_size, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", choices=tuple(MODELS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weights", choices=AMPS, required=True)
    parser.add_argument("--validation-seed", type=int, default=2026)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--batches", type=int, help="validation prefix only, default entire split")
    parser.add_argument("--stem-margin", type=float, help="probe selective FP32 trajectories in this voltage band")
    print(json.dumps(compare(**vars(parser.parse_args(argv))), allow_nan=False))


if __name__ == "__main__":
    main()
