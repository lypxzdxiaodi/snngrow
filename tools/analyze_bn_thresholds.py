# SPDX-License-Identifier: Apache-2.0
"""Separate convolution, training BN reduction and firing differences on CIFAR.

python -m tools.analyze_bn_thresholds --resume runs/cifar/best.pt --data data \
    --batch-size 16 --max-eval-batches 8 --output thresholds.json

Use the packed saved-activation network as the layer-input teacher. All
interventions reuse its incoming spikes. A second, unconstrained comparison
reports the actual end-to-end disagreement on the same encoded batch.
"""
import hashlib
from itertools import islice
import json

import torch
from torch.nn import functional as F

from snngrow.experimental import PackedBasicBlock, PackedConvBNNeuron, PackedPLIFCell
from snngrow.experimental import PackedResNet
from snngrow.experimental.terms import sum_current
from . import analyze_cifar_gradients as gradients
from . import compare_cifar, diagnose_cifar, train_cifar
from .resnet_reference import _fire, torch_resnet


# The first two columns specify the baselines and interventions respectively.
_CONTRASTS = {
    "conv_shared_stats": ("dense_centered", "packed_shared"),
    "stats_input_response": ("packed_shared", "packed_centered"),
    "stats_reduction": ("packed_centered", "packed_var_mean"),
    "folded_affine": ("packed_var_mean", "packed_folded"),
    "native_affine": ("packed_centered", "packed_native"),
    "dense_native_affine": ("dense_centered", "dense_native"),
    "native_bn_pair": ("dense_native", "packed_native"),
    "fp64_bn_pair": ("dense_fp64", "packed_fp64"),
    "saved_vs_torch": ("dense_native", "saved"),
}


def _delta(x, y, threshold=False):
    """Keep only small counters on the GPU. Synchronize once per report."""
    error = (x - y).abs()
    fields = [error.new_tensor(x.numel(), dtype=torch.double), error.sum(dtype=torch.double),
              error.amax(), torch.count_nonzero(error)]
    if threshold:
        flip = (x >= 0) != (y >= 0)
        fields.extend((torch.count_nonzero(flip), torch.count_nonzero(flip & (x.abs() <= 1e-5)),
                       torch.count_nonzero(flip & (x < 0))))
    return torch.stack(fields)


def _combine(rows):
    stacked = torch.stack(rows)
    values = stacked.sum(0)
    values[2] = stacked[:, 2].amax()
    return values


def _report(rows):
    result = {}
    for key, totals in rows.items():
        n, absolute, maximum, changed, *events = totals.tolist()
        if not (torch.isfinite(totals).all() and n > 0):
            raise FloatingPointError(f"invalid measurements for {key}")
        row = dict(elements=int(n), differing=int(changed), mean_abs_error=absolute / n,
                   max_abs_error=maximum)
        if events:
            flips, near, rises = events
            row.update(flips=int(flips), flips_per_million=flips * 1e6 / n,
                       near_flips=int(near), near_pct=100 * near / flips if flips else None,
                       silent_to_firing=int(rises), firing_to_silent=int(flips - rises))
        result[key] = row
    return result


def _dense(x):
    if not isinstance(x, tuple):
        return x.unpack().float()
    # SEW ADD carries counts, including any coincident spikes.
    result = x[0].unpack().float()
    for term in x[1:]:
        result.add_(term.unpack())
    return result


def _channel(v):
    return v.reshape(1, 1, -1, 1, 1)


def _native(x, bn):
    # Use the same backend selection as nn.BatchNorm2d. Its saved statistics
    # are exposed directly, and only private copies of the buffers can change.
    value, mean, inv, _, _ = torch.ops.aten._batch_norm_impl_index(
        x.flatten(0, 1), bn.weight, bn.bias, bn.running_mean.clone(), bn.running_var.clone(),
        True, 0., bn.eps, torch.backends.cudnn.enabled)
    return value.reshape_as(x), mean, inv


def _centered(x, mean, inv, bn):
    # A common explicit FP32 expression keeps the affine ordering fixed when
    # swapping statistics. Native training kernels may contract operations.
    return (x - _channel(mean)) * _channel(inv) * _channel(bn.weight) + _channel(bn.bias)


def _double_bn(x, bn):
    value = x.double()
    var, mean = torch.var_mean(value, (0, 1, 3, 4), unbiased=False)
    inv = torch.rsqrt(var + bn.eps)
    return _centered(value, mean, inv, bn).float()


def _variants(unit, x, numeric):
    conv, bn = unit.conv, unit.bn
    dense = F.conv2d(_dense(x).flatten(0, 1), conv.weight, conv.bias, conv.stride, conv.padding,
                     conv.dilation, conv.groups)
    packed = (sum_current(x, conv, unit.add_backend)[0] if isinstance(x, tuple) else conv(x))
    dense = dense.reshape_as(packed)
    zd, md, rd = _native(dense, bn)
    zp, mp, rp = _native(packed, bn)
    var, mv = torch.var_mean(packed, (0, 1, 3, 4), unbiased=False)
    rv = torch.rsqrt(var + bn.eps)
    scale = rv * bn.weight
    offset = -mv * scale + bn.bias
    folded = packed * _channel(scale) + _channel(offset)
    values = dict(dense_native=zd, packed_native=zp, packed_folded=folded,
                  dense_centered=_centered(dense, md, rd, bn),
                  packed_shared=_centered(packed, md, rd, bn),
                  packed_centered=_centered(packed, mp, rp, bn),
                  packed_var_mean=_centered(packed, mv, rv, bn),
                  dense_fp64=_double_bn(dense, bn), packed_fp64=_double_bn(packed, bn))
    stats = dict(conv_current=_delta(dense, packed), input_mean=_delta(md, mp),
                 input_invstd=_delta(rd, rp), reduction_mean=_delta(mp, mv),
                 reduction_invstd=_delta(rp, rv))
    return values, stats, "packed_native" if numeric or unit.bn_mode in ("torch", "stats") else "packed_folded"


def _levels(values, cell):
    """Isolate a one-step crossing using the same previous voltage everywhere."""
    teacher = values["dense_native"]
    previous = torch.empty_like(teacher)
    state = torch.zeros_like(teacher[0])
    k = cell.w.sigmoid() if isinstance(cell, PackedPLIFCell) else None

    def charge(v, x):
        return v + x if k is None else v + (x - v) * k

    for t, x in enumerate(teacher):
        previous[t] = state
        u = charge(state, x)
        state = torch.where(u >= cell.v_threshold, 0., u)
    return {key: charge(previous, x) - cell.v_threshold for key, x in values.items()}


def _local(unit, inputs, projection, expected):
    args = inputs[unit]
    values, stats, active = _variants(unit, args[0], len(args) == 2 or projection is not None)
    if projection is not None:
        skip, extra, _ = _variants(projection, inputs[projection][0], True)
        for key in values:
            values[key].add_(skip[key])
        for key in stats:
            stats[key] = _combine([stats[key], extra[key]])
        del skip
    elif len(args) == 2:
        shortcut = _dense(args[1])
        for z in values.values():
            z.add_(shortcut)
    # The saved run uses native BN on numeric shortcuts. Do not infer this
    # from the network-wide BN option alone.
    cell = unit.cell
    actual = expected.unpack().float()
    reconstructed = _fire(values[active], cell)
    levels = _levels(values, cell)
    levels["saved"] = levels[active]
    stats["saved_reconstruction_bits"] = _delta(reconstructed, actual)
    stats["local_recurrent_bits"] = _delta((levels["dense_native"] >= 0).float(), actual)
    for key, (baseline, intervention) in _CONTRASTS.items():
        stats[key] = _delta(levels[baseline], levels[intervention], True)
    return active, stats


def _collect(model, spikes):
    # Capture only packed layer inputs and outputs. Numeric current and
    # counterfactual maps live for the duration of one layer at a time.
    inputs, units, projections, handles = {}, {}, {}, []

    def remember(module, args):
        inputs[module] = args

    try:
        for module in model.modules():
            if isinstance(module, PackedConvBNNeuron):
                units[module.cell] = module
                handles.append(module.register_forward_pre_hook(remember))
            elif isinstance(module, PackedBasicBlock) and module.sew is None and module.downsample:
                units[module.second.cell] = module.second
                projections[module.second.cell] = module.downsample
                handles.extend(m.register_forward_pre_hook(remember)
                               for m in (module.second, module.downsample))
        with gradients._condition(model, False, False), diagnose_cifar._capture(model) as captured:
            packed_logits = model(spikes)
    finally:
        for handle in handles:
            handle.remove()
    names = {module: name for name, module in model.named_modules()}
    local, differences = {}, {}
    for cell, expected in captured.items():
        unit = units[cell]
        local[names[cell]] = _local(unit, inputs, projections.get(cell), expected)

    def observe(cell, events, level):
        differences[cell] = diagnose_cifar._first(captured[cell], events, level)

    with gradients._condition(model, False, False):
        dense_logits = torch_resnet(model, spikes.unpack().float(), observer=observe).mean(0)
    if not (torch.isfinite(packed_logits).all() & torch.isfinite(dense_logits).all()):
        raise FloatingPointError("nonfinite logits")
    changed = packed_logits.argmax(1) != dense_logits.argmax(1)
    rows = gradients._first_rows(tuple(captured), differences, changed)
    return local, rows


@torch.no_grad()
def _analyze(config, model, loader):
    gen = train_cifar._eval_rng(config)
    digest, batches, fields, modes = hashlib.sha256(), [], {}, {}
    for images, _ in islice(loader, config.max_eval_batches):
        train_cifar._wait_for_cooling()
        spikes = train_cifar._encode(config, images.to(config.device), gen)
        digest.update(spikes.payload.cpu().numpy().tobytes())
        local, rows = _collect(model, spikes)
        if fields and list(fields) != list(local):
            raise RuntimeError("layer order changed")
        for name, (mode, measurements) in local.items():
            modes[name] = mode
            fields.setdefault(name, []).append(measurements)
        batches.append(rows)
    if not batches:
        raise RuntimeError("empty probe split")
    data = torch.cat(batches)
    changed = data[:, 3].bool()
    by_layer = {name: {key: _combine([r[key] for r in rows]) for key in rows[0]}
                for name, rows in fields.items()}
    overall = {key: _combine([row[key] for row in by_layer.values()])
               for key in next(iter(by_layer.values()))}
    return dict(samples=len(data), batches=len(batches), payload_sha256=digest.hexdigest(),
                prediction_changes=int(changed.sum()), training_bn=True, optimizer_steps=0,
                bn_buffers_restored=True, threshold_changed=False, calibration_applied=False,
                first_spike=diagnose_cifar._summary(data, list(fields), config.steps),
                changed_first_spike=diagnose_cifar._summary(data[changed], list(fields), config.steps),
                layers={name: dict(active_bn=modes[name], **_report(row))
                        for name, row in by_layer.items()}, overall=_report(overall),
                contrasts=_CONTRASTS, near_threshold_abs_le=1e-5,
                protocol="Packed saved teacher inputs per layer, common dense-native previous voltage "
                         "per time step. The free-network first_spike result uses independent states.",
                controls="conv_shared_stats holds dense native mean/invstd fixed. stats_input_response "
                         "recomputes native statistics after changing the convolution. stats_reduction "
                         "compares native statistics to var_mean on identical packed currents. "
                         "Centered FP32 is (x-mean)*invstd*gamma+beta. FP64 BN starts from FP32 currents "
                         "and rounds its outputs to FP32 before the neuron.",
                interpretation="Flips count neuron-time decisions, not samples. Contrasts overlap. "
                               "Near uses the first named margin. Projection currents include both "
                               "branches. local_recurrent_bits allows independent temporal resets. "
                               "saved_reconstruction_bits checks the local reconstruction against "
                               "captured packed spikes.")


def main(argv=None):
    args, config, saved = compare_cifar._arguments(argv, description=__doc__, batch_size=16, batches=8)
    if args.output.exists():
        raise FileExistsError("choose a new output file")
    settings = train_cifar._model_config(config)
    model = PackedResNet(**settings, backend="cuda")
    model.load_state_dict(saved["model"], strict=True)
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        model.cuda()
        with torch.autocast("cuda", enabled=False):
            report = _analyze(config, model, loader)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    report.update(dataset=config.dataset, epoch=saved["epoch"], model=config.model, settings=settings,
                  split="validation" if config.val_size and not config.test else "test",
                  split_size=len(loader.dataset), batch_size=config.batch_size, steps=config.steps,
                  encoding=config.encoding, seed=config.seed, tf32=False,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    return report


if __name__ == "__main__":
    main()
