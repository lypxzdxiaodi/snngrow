# SPDX-License-Identifier: Apache-2.0
"""Untimed local fallback experiment for SEW-ResNet18 training.

Screen the *candidate's* train-mode BN and pre-reset voltages. On any near
threshold site, recompute that layer (all samples and steps) from its own
input counts using packed kernels. Keep the PyTorch BN, IF, surrogate and
classifier unchanged. The native trace is consumed only by the observer.
The hybrid performs dense work and host decisions. It is a diagnostic,
not a speed benchmark or a change to the packed model.
"""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from snngrow.experimental import PackedResNet, PackedSpikes, packed_terms_conv2d
from snngrow.training import cifar
from .benchmark_cifar_training import _step
from .benchmark_sew_training import _compare_step, _model, _prepare
from .benchmark_tile_energy import Board
from .diagnose_cifar import _capture
from .resnet_reference import _stream_counts, torch_resnet


@torch.no_grad()
def _near(current, unit, steps, margin):
    """Hard-reset IF at zero. Side-effect-free BN in the candidate precision."""
    b = unit.bn
    z = F.batch_norm(current, b.running_mean.clone(), b.running_var.clone(),
                     b.weight, b.bias, True, b.momentum, b.eps)
    z = z.unflatten(0, (steps, -1))
    voltage = torch.zeros_like(z[0])
    hits = torch.zeros((), device=z.device, dtype=torch.int64)
    for row in z.unbind():
        charged = voltage + row
        distance = charged - unit.cell.v_threshold
        hits += (distance.abs() <= margin).sum()
        voltage = torch.where(distance >= 0, 0., charged)
    return hits.item()


def _repack(x, streams):
    # For integer SEW-ADD inputs in [0, streams], unary planes reproduce
    # all repeated additions. d(sum)/d(input count) is one, so attach
    # the gradient of the numeric input once, even for coincident spikes.
    planes = [PackedSpikes.from_bool(x > i) for i in range(streams)]
    if x.requires_grad:
        planes[0] = PackedSpikes._owned(planes[0]._data, tuple(x.shape), x)
    return planes


def _replay(x, conv, streams):
    planes = _repack(x, streams)
    if streams == 1:
        return conv(planes[0])
    return packed_terms_conv2d(planes, conv, add_backend="ordered")


def _summarize(order, differences):
    if set(order) != set(differences):
        raise ValueError("incomplete neuron comparison")
    changed = {k: differences[k] for k in order if any(differences[k])}
    return dict(first=next(iter(changed), None), by_cell=changed,
                total=sum(sum(v) for v in changed.values()))


@torch.no_grad()
def _trace(base, packed, expected):
    model = _model(base, "ordered")
    names = {v: k for k, v in model.named_modules()}
    with _capture(model) as bits:
        y = model(packed, return_sequence=True).mean(0)
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    return {names[cell]: value for cell, value in bits.items()}


def _candidate(base, data, labels, reference, native_bits, margin):
    model = _model(base, "torch")
    names = {v: k for k, v in model.named_modules()}
    streams = _stream_counts(model)
    differences, selected = {}, {}

    def current(x, conv):
        name = names[conv]
        if margin is None:
            selected[name] = None
        else:
            y = F.conv2d(x, conv.weight, stride=conv.stride, padding=conv.padding)
            unit = model.get_submodule(name.rsplit(".", 1)[0])
            hits = _near(y, unit, len(data), margin)
            if not hits:
                return y
            selected[name] = hits
        return _replay(x, conv, streams[name])

    @torch.no_grad()
    def observe(cell, events, unused):
        key = names[cell]
        mismatch = native_bits[key].unpack() != events
        differences[key] = mismatch.flatten(1).sum(1).tolist()

    logits = torch_resnet(model, data, observer=observe,
                          direct=False if margin == 0 else current).mean(0)
    loss = F.cross_entropy(logits, labels)
    params = dict(model.named_parameters())
    grads = torch.autograd.grad(loss, tuple(params.values()))
    probe = (logits.detach(), loss.item(), dict(zip(params, grads)),
             dict(model.named_buffers()))
    return dict(margin=margin, selected_layers=selected, layers=len(streams),
                flips=_summarize(tuple(native_bits), differences),
                **_compare_step(reference, probe, exact=False))


def probe(base, batch, margins, board):
    packed, dense, labels = batch
    reference = _step(_model(base, "ordered"), "ordered", packed, labels, retain=True)
    bits = _trace(base, packed, reference[0])
    results = {}
    modes = [("torch", 0.)] + [(str(m), m) for m in margins] + [("full", None)]
    for key, margin in modes:
        board.sample()
        time.sleep(.35)
        row = _candidate(base, dense, labels, reference, bits, margin)
        results[key] = row
        print(key, len(row["selected_layers"]), row["flips"]["first"],
              row["flips"]["total"], row["prediction_changes"],
              row["gradients"]["relative_l2"], flush=True)
    board.sample()
    return dict(ordered_loss=reference[1], vs_ordered=results)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device-index", type=int, required=True)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--margin", type=float, nargs="+", default=[1e-7, 1e-6])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if (args.device_index < 0 or not 1 <= args.batches <= 16
            or not all(0 < m < math.inf for m in args.margin)
            or len(set(args.margin)) != len(args.margin)
            or args.output.exists() or args.output.suffix != ".json"):
        p.error("expected positive margins, 1 to 16 batches and a new JSON file")
    board = Board(args.device_index)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        board.attach()
        cfg, state = cifar._arguments([
            "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
            "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
            "--amp", "off", "--batch-size", "32", "--workers", "0"])
        if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
                or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
            p.error("requires a real four-step CIFAR-10 SEW-ResNet18 ADD IF checkpoint")
        data, digest = _prepare(cfg, args.batches)
        base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
        base.load_state_dict(state["model"])
        base.cuda().train()
        for name in _stream_counts(base):
            cell = base.get_submodule(name.rsplit(".", 1)[0]).cell
            if cell.v_reset != 0. or cell.detach_reset or cell.alpha != 4.:
                p.error("expected IF with hard reset to zero, alpha=4 and attached reset")
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, deterministic=True,
                                        benchmark=False, allow_tf32=False):
            rows = [probe(base, batch, args.margin, board) for batch in data]
        result = dict(seed=cfg.seed, epoch=state["epoch"], input_sha256=digest,
                      batch=cfg.batch_size, steps=cfg.steps, dtype="FP32", tf32=False,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      cudnn=torch.backends.cudnn.version(), peak_sampled_C=board.peak,
                      scope="Independent training batches without updates. Margin mode screens "
                            "its own dense voltages and replays whole layers. Full replaces "
                            "all convolutions. No external spike or voltage overrides.",
                      batches=rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as out:
            json.dump(result, out, allow_nan=False, indent=2)
            out.write("\n")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
