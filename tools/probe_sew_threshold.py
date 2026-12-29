# SPDX-License-Identifier: Apache-2.0
"""Untimed local fallback experiment for SEW-ResNet18 training.

Screen the *candidate's* train-mode BN and pre-reset voltages. On any near
threshold site, recompute that layer (all samples and steps) from its own
input counts using packed kernels. With --channels, gather only affected
output filters, retaining the full BN reduction domain for each channel.
Keep the PyTorch BN, IF, surrogate and classifier unchanged. The
native trace is consumed only by the observer.
The hybrid performs dense work and host decisions. It is a diagnostic,
not a speed benchmark or a change to the packed model.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import torch
from torch.nn import functional as F

from snngrow.experimental import PackedResNet, PackedSpikes, packed_terms_conv2d
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.conv import _input_grad, packed_conv2d
from snngrow.training import cifar
from .benchmark_cifar_training import _step
from .benchmark_sew_training import _compare_step, _model, _prepare
from .benchmark_tile_energy import Board
from .diagnose_cifar import _capture
from .resnet_reference import _stream_counts, torch_resnet


@torch.no_grad()
def _near(current, unit, steps, margin, *, channels=False):
    """Hard-reset IF at zero. Side-effect-free BN in the candidate precision."""
    b = unit.bn
    z = F.batch_norm(current, b.running_mean.clone(), b.running_var.clone(),
                     b.weight, b.bias, True, b.momentum, b.eps)
    z = z.unflatten(0, (steps, -1))
    voltage = torch.zeros_like(z[0])
    hits = torch.zeros((current.size(1),), device=z.device, dtype=torch.int64)
    for row in z.unbind():
        charged = voltage + row
        distance = charged - unit.cell.v_threshold
        hits += (distance.abs() <= margin).sum((0, 2, 3))
        voltage = torch.where(distance >= 0, 0., charged)
    return hits if channels else hits.sum().item()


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


def _filter_count(dense, streams, selected):
    # Keep small-map ordered CUDA on the full-filter tile path. Otherwise
    # an incomplete group can switch to a different split-K reduction.
    if streams > 1 and dense.size(1) % 4 == 0 and dense.size(-1) <= 8:
        return (selected + 3) // 4 * 4
    return selected


def _channel_replay(x, conv, streams, dense, ids, *, audit=False, operands=None):
    """Recompute every frame and pixel for each selected output filter."""
    weight = conv.weight.index_select(0, ids)
    planes = _repack(x, streams) if operands is None else operands
    kwargs = dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                  groups=conv.groups, backend=conv.backend)
    if streams == 1:
        subset = packed_conv2d(planes[0], weight, **kwargs)
    else:
        count = _filter_count(dense, streams, len(ids))
        if count > len(ids):
            weight = F.pad(weight, (0, 0, 0, 0, 0, 0, 0, count - len(ids)))
        selected = SimpleNamespace(weight=weight, bias=None, **kwargs)
        subset = packed_terms_conv2d(planes, selected, add_backend="ordered")[:, :len(ids)]
    if audit:
        # Off-path integrity check. The independent full replay is never
        # used for decisions or gradients and is excluded from work counts.
        with torch.no_grad():
            full = _replay(x, conv, streams)
            torch.testing.assert_close(subset, full.index_select(1, ids), rtol=0, atol=0)
    # Autograd sends zero to the replaced dense filters. The packed branch
    # receives exactly the cotangent of the selected channels.
    return dense.index_copy(1, ids, subset)


class _PackedGradient(torch.autograd.Function):
    """Avoid a split dX reduction when only a subset of filters was replayed.

    Both branches compute the same linear map in real arithmetic, so there
    is a single VJP over all filters. Save the candidate's own input bits.
    """

    @staticmethod
    def forward(ctx, x, weight, current, operands, params):
        ctx.shape, ctx.params = tuple(x.shape), params
        ctx.save_for_backward(weight, *(plane._data for plane in operands))
        return current

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        weight, *data = ctx.saved_tensors
        shape, params = ctx.shape, ctx.params
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _input_grad(grad, weight, shape, shape, params, True)
        if ctx.needs_input_grad[1]:
            ext = cuda_extension()
            args = (grad, shape, tuple(weight.shape[2:]), *params)
            dw = (ext.packed_conv2d_dw_cuda(data[0], *args) if len(data) == 1 else
                  ext.packed_terms_dw_cuda(data, *args))
        return dx, dw, None, None, None


def _unified(x, conv, streams, dense, ids, *, audit=False):
    with torch.no_grad():
        planes = _repack(x.detach(), streams)
        y = (_channel_replay(x, conv, streams, dense, ids, audit=audit, operands=planes)
             if len(ids) else dense)
    params = (conv.stride, conv.padding, conv.dilation, conv.groups)
    return _PackedGradient.apply(x, conv.weight, y.detach(), planes, params)


def _work(dense, weight, count):
    # Nominal dense-equivalent MAC slots, including padding. A packed kernel
    # uses conditional adds. These counters are not executed instructions.
    slots = dense.numel() // dense.size(1) * weight[0].numel()
    return dict(channels=dense.size(1), replay_channels=count,
                dense_macs=slots * dense.size(1), replay_macs=slots * count)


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


def _candidate(base, data, labels, reference, native_bits, margin, *, channels=False,
               audit=False, packed_grad=False):
    model = _model(base, "torch")
    names = {v: k for k, v in model.named_modules()}
    streams = _stream_counts(model)
    differences, selected, work = {}, {}, {}

    def current(x, conv):
        name = names[conv]
        if margin is None:
            selected[name] = None
        else:
            with torch.set_grad_enabled(not packed_grad and torch.is_grad_enabled()):
                y = F.conv2d(x, conv.weight, stride=conv.stride, padding=conv.padding)
            unit = model.get_submodule(name.rsplit(".", 1)[0])
            hits = _near(y, unit, len(data), margin, channels=True)
            ids = hits.nonzero().flatten()
            count = (_filter_count(y, streams[name], len(ids)) if channels
                     else (y.size(1) if len(ids) else 0))
            work[name] = _work(y, conv.weight, count)
            work[name]['near_channels'] = len(ids)
            if count:
                selected[name] = hits.sum().item()
            if packed_grad:
                return _unified(x, conv, streams[name], y, ids, audit=audit)
            if not count:
                return y
            if channels:
                return _channel_replay(x, conv, streams[name], y, ids, audit=audit)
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
    totals = {k: sum(row[k] for row in work.values()) for k in
              ("channels", "near_channels", "replay_channels", "dense_macs", "replay_macs")}
    return dict(replay_work=dict(**totals, by_layer=work) if work else None,
                margin=margin, selected_layers=selected, layers=len(streams),
                flips=_summarize(tuple(native_bits), differences),
                **_compare_step(reference, probe, exact=False))


def probe(base, batch, margins, board, *, channels=False, audit=False, packed_grad=False):
    packed, dense, labels = batch
    reference = _step(_model(base, "ordered"), "ordered", packed, labels, retain=True)
    bits = _trace(base, packed, reference[0])
    results = {}
    modes = [("torch", 0.)] + [(str(m), m) for m in margins] + [("full", None)]
    for key, margin in modes:
        board.sample()
        time.sleep(.35)
        row = _candidate(base, dense, labels, reference, bits, margin, channels=channels,
                         audit=audit, packed_grad=packed_grad)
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
    p.add_argument("--channels", action="store_true", help="replay affected output filters")
    p.add_argument("--packed-grad", action="store_true",
                   help="use a single packed dWeight and full dInput in channel mode")
    p.add_argument("--audit-channels", action="store_true",
                   help="also check gathered filters against whole packed replay")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.packed_grad and not args.channels:
        p.error("--packed-grad requires --channels")
    if args.audit_channels and not args.channels:
        p.error("--audit-channels requires --channels")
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
            rows = [probe(base, batch, args.margin, board, channels=args.channels,
                          audit=args.audit_channels, packed_grad=args.packed_grad)
                    for batch in data]
        result = dict(seed=cfg.seed, epoch=state["epoch"], input_sha256=digest,
                      batch=cfg.batch_size, steps=cfg.steps, dtype="FP32", tf32=False,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      cudnn=torch.backends.cudnn.version(), peak_sampled_C=board.peak,
                      granularity="channel" if args.channels else "layer",
                      audit_channels=args.audit_channels, packed_grad=args.packed_grad,
                      scope="Independent training batches without updates. Margin mode screens "
                            "its own dense voltages. MAC counts use dense kernel geometry "
                            "including aligned dummy filters, excluding audits. Full replaces "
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
