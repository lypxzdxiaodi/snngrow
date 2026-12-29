# SPDX-License-Identifier: Apache-2.0
"""Measure how much training gradient error remains with identical firing decisions.

python -m tools.analyze_gradient_sources --resume runs/cifar/best.pt --data data \
    --batch-size 16 --max-eval-batches 8 --output sources.json [--direct-reference | --batched-reference]

The forced path is a counterfactual diagnostic only. The normal dense model,
packed model, trainable parameters and production thresholds are unchanged.
"""
import argparse
import hashlib
from itertools import islice
import json
from math import prod

import torch
from torch.nn import functional as F

from snngrow.experimental import PackedPLIFCell, PackedResNet
from . import analyze_cifar_gradients as gradients
from . import compare_cifar, train_cifar
from .resnet_reference import Threshold, _fire, torch_resnet


def _forced(current, cell, observer, teacher):
    """Use the packed decisions in both the reset and the output edges."""
    state = torch.zeros_like(current[0])
    k = cell.w.sigmoid() if isinstance(cell, PackedPLIFCell) else None
    spikes, levels = [], []
    if teacher.shape != current.shape:
        raise ValueError("teacher and current must have matching shapes")
    for z, bit in zip(current.unbind(), teacher.unbind()):
        u = state + z if k is None else state + (z - state) * k
        level = u - cell.v_threshold
        natural = Threshold.apply(level)
        # The identity-gradient correction is exactly -1, 0 or 1. Preserve
        # the dense derivative at the current voltage even on a changed bit.
        event = natural + (bit.to(natural.dtype) - natural).detach()
        state = u * (1 - event)
        spikes.append(event)
        levels.append(level.detach())
    out = torch.stack(spikes)
    observer(cell, out, torch.stack(levels))
    return out


def _dense(model, spikes, target, teacher, force, direct):
    rows = {}

    @torch.no_grad()
    def observe(cell, events, level):
        if cell in rows:
            raise RuntimeError("repeated cell")
        expected = teacher[cell].unpack()
        changed = (level >= 0) != expected
        rows[cell] = torch.stack((changed.sum(), (changed & (level.abs() <= 1e-5)).sum(),
                                  (events != expected).sum(), (~torch.isfinite(level)).sum()))

    def locked(x, cell, observer):
        return _forced(x, cell, observer, teacher[cell].unpack())

    with gradients._condition(model, False, False), torch.enable_grad():
        with torch.autograd.graph.save_on_cpu():
            logits = torch_resnet(model, spikes.unpack().float(), observer=observe,
                                  fire=locked if force else _fire, direct=direct).mean(0)
            loss = F.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite cross entropy")
        params = dict(model.named_parameters())
        grads = torch.autograd.grad(loss, tuple(params.values()))
    if rows.keys() != teacher.keys():
        raise RuntimeError("missing cells")
    flipped, near, remaining, invalid = torch.stack(list(rows.values())).sum(0).tolist()
    if invalid:
        raise FloatingPointError("nonfinite threshold margin")
    if (force and remaining) or (not force and remaining != flipped):
        raise RuntimeError("inconsistent dense firing decisions")
    return dict(logits=logits.detach().cpu(), loss=loss.item(), different_before=flipped,
                near_before=near, different_after=remaining,
                gradients={k: g.detach().cpu() for k, g in zip(params, grads)})


def _pair(candidate, reference):
    a, b = candidate["logits"], reference["logits"]
    stats = gradients._gradients(reference["gradients"], candidate["gradients"])
    return dict(loss_delta=candidate["loss"] - reference["loss"],
                prediction_changes=int((a.argmax(1) != b.argmax(1)).sum()),
                max_abs_logits=float((a - b).abs().max()), **stats["all"])


def _batch(model, spikes, target, direct):
    captures = {}
    saved = gradients._step(model, spikes, target, "saved", False, captures, {})
    teacher = captures["saved"]
    free = _dense(model, spikes, target, teacher, False, direct)
    forced = _dense(model, spikes, target, teacher, True, direct)
    keys = ("different_before", "near_before", "different_after")
    return dict(samples=len(target), decisions=sum(prod(t.shape) for t in teacher.values()),
                free={k: free[k] for k in keys}, forced={k: forced[k] for k in keys},
                pairs=dict(packed_vs_free=_pair(saved, free), packed_vs_forced=_pair(saved, forced),
                           forced_vs_free=_pair(forced, free)))


def _analyze(config, model, loader, *, direct_reference=False):
    gen = train_cifar._eval_rng(config)
    digest, rows = hashlib.sha256(), []
    for images, labels in islice(loader, config.max_eval_batches):
        train_cifar._wait_for_cooling()
        spikes = train_cifar._encode(config, images.to(config.device), gen)
        digest.update(spikes.payload.cpu().numpy().tobytes())
        rows.append(_batch(model, spikes, labels.to(config.device), direct_reference))
    if not rows:
        raise ValueError("empty analysis split")
    pairs = {}
    for key in rows[0]["pairs"]:
        values = [r["pairs"][key] for r in rows]
        pairs[key] = dict(relative_l2=gradients._stats([x["relative_l2"] for x in values]),
                          cosine=gradients._stats([x["cosine"] for x in values]),
                          prediction_changes=sum(x["prediction_changes"] for x in values),
                          max_abs_logits=max(x["max_abs_logits"] for x in values))
    counts = {mode: {k: sum(r[mode][k] for r in rows) for k in rows[0][mode]}
              for mode in ("free", "forced")}
    return dict(samples=sum(r["samples"] for r in rows), batches=rows, pairs=pairs,
                decisions=sum(r["decisions"] for r in rows), **counts,
                payload_sha256=digest.hexdigest(), direct_reference=bool(direct_reference),
                reference=("unfold and bmm" if direct_reference == "bmm" else
                           "unfold and matmul" if direct_reference else "F.conv2d"),
                train_bn=True, optimizer_steps=0, near_threshold_abs_le=1e-5,
                protocol="FP32 saved packed teacher. Free uses native dense spikes. Forced uses "
                         "teacher bits in reset and output, retains dense training BN, voltage "
                         "and sigmoid surrogate derivative. Different_before counts neuron-time "
                         "mismatches before each intervention, near_before is its subset close to "
                         "threshold. Different_after compares emitted bits. A_vs_B uses B as "
                         "reference. Errors need not add. Forced is a diagnostic only.")


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--batched-reference", dest="direct_reference", action="store_const",
                           const="bmm", default=False, help="use independent per-frame FP32 GEMMs")
    reference.add_argument("--direct-reference", action="store_true")
    extra, rest = parser.parse_known_args(argv)
    args, config, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=8)
    if args.output.exists():
        raise FileExistsError("choose a new output file")
    settings = train_cifar._model_config(config)
    model = PackedResNet(**settings, backend="cuda")
    model.load_state_dict(saved["model"], strict=True)
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        model.cuda()
        with torch.autocast("cuda", enabled=False):
            report = _analyze(config, model, loader, direct_reference=extra.direct_reference)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    report.update(dataset=config.dataset, epoch=saved["epoch"], model=config.model, settings=settings,
                  split="validation" if config.val_size and not config.test else "test",
                  batch_size=config.batch_size, steps=config.steps, seed=config.seed,
                  encoding=config.encoding, tf32=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report


if __name__ == "__main__":
    main()
