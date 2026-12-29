# SPDX-License-Identifier: Apache-2.0
"""Locate the first differing neuron output per sample on shared CIFAR spikes.

python -m tools.diagnose_cifar --resume runs/cifar/best.pt --data data --test \
    --batch-size 16 --max-eval-batches 625 --output divergence.json

Layer order follows packed execution. Within the first differing layer use
the earliest time and then the first C,H,W position. Report the dense
pre-reset voltage minus threshold at that site. No labels or images are saved.
"""
from contextlib import contextmanager
import hashlib
from itertools import islice
import json

import torch

from snngrow.experimental import PackedBasicBlock, PackedConvBNNeuron, PackedResNet
from . import compare_cifar, train_cifar
from .resnet_reference import torch_resnet


@contextmanager
def _capture(model):
    """Collect packed cells, including post-add firing on numeric projections."""
    outputs, handles = {}, []

    def record(module, args, result):
        if isinstance(module, PackedConvBNNeuron):
            cell, events = module.cell, result[0]
        else:
            cell, events = module.second.cell, result
        if cell in outputs:
            raise RuntimeError("reused neuron cell in packed network")
        outputs[cell] = events

    try:
        for module in model.modules():
            if isinstance(module, PackedConvBNNeuron) or (
                    isinstance(module, PackedBasicBlock) and module.sew is None
                    and module.downsample is not None):
                handles.append(module.register_forward_hook(record))
        yield outputs
    finally:
        for hook in handles:
            hook.remove()


def _first(packed, dense, level):
    if packed.shape != dense.shape or dense.shape != level.shape:
        raise ValueError("inconsistent packed and dense neuron shapes")
    # torch.max returns the first occurrence. Resolve spatial ties by
    # storage order, without selecting a convenient voltage magnitude.
    mismatch = (packed.unpack() != dense).flatten(2)
    time_hits, positions = mismatch.to(torch.uint8).max(2)
    hit, time = time_hits.max(0)
    sample = torch.arange(dense.size(1), device=dense.device)
    margin = level.flatten(2)[time, sample, positions[time, sample]]
    return hit, time, margin


def _batch(model, packed):
    names = {module: name for name, module in model.named_modules()}
    with _capture(model) as spikes:
        logits = model(packed)
    order = tuple(spikes)
    differences = {}

    def observe(cell, events, level):
        if cell in differences or cell not in spikes:
            raise RuntimeError("dense and packed cells do not correspond")
        differences[cell] = _first(spikes.pop(cell), events, level)

    dense = torch_resnet(model, packed.unpack().float(), observer=observe).mean(0)
    if spikes or not order:
        raise RuntimeError("incomplete comparison of neuron outputs")
    if not (torch.isfinite(logits).all() & torch.isfinite(dense).all()):
        raise FloatingPointError("nonfinite evaluation logits")
    # The SEW oracle visits a projection before the second branch neuron.
    # Resolve cells by identity and reduce in packed execution order.
    hits, times, margins = (torch.stack(values) for values in
                            zip(*(differences[c] for c in order)))
    hit, layer = hits.max(0)
    sample = torch.arange(layer.numel(), device=layer.device)
    changed = logits.argmax(1) != dense.argmax(1)
    rows = torch.stack((layer.masked_fill(hit == 0, -1), times[layer, sample],
                        margins[layer, sample], changed), 1)
    return [names[c] for c in order], rows.cpu()


def _summary(rows, layers, steps):
    counts = rows.size(0)
    relevant = rows[rows[:, 0] >= 0]
    n = len(relevant)
    margin = relevant[:, 2].double()
    if not torch.isfinite(margin).all():
        raise FloatingPointError("nonfinite voltage margin")
    distance = margin.abs()
    quantiles = [0., .5, .9, .95, .99, 1.]
    by_layer = torch.bincount(relevant[:, 0].long(), minlength=len(layers))
    by_time = torch.bincount(relevant[:, 1].long(), minlength=steps)
    near = {}
    for tolerance in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        k = int((distance <= tolerance).sum())
        near[str(tolerance)] = dict(samples=k, pct_of_subset=100 * k / counts if counts else None,
                                    pct_of_divergent=100 * k / n if n else None)
    return dict(samples=counts, spike_divergent=n, no_spike_difference=counts - n,
                first_layer=dict(zip(layers, by_layer.tolist())), first_time=by_time.tolist(),
                dense_below=int((margin < 0).sum()), dense_at=int((margin == 0).sum()),
                dense_above=int((margin > 0).sum()),
                abs_margin_quantiles={f"p{int(q*100)}": float(distance.quantile(q)) if n else None
                                      for q in quantiles}, near_threshold=near)


@torch.no_grad()
def _diagnose(config, model, loader):
    generator = train_cifar._eval_rng(config)
    digest, batches, layers = hashlib.sha256(), [], None
    for images, _ in islice(loader, config.max_eval_batches):
        packed = train_cifar._encode(config, images.to(config.device, non_blocking=True), generator)
        digest.update(packed.payload.cpu().numpy().tobytes())
        order, rows = _batch(model, packed)
        if layers is not None and layers != order:
            raise RuntimeError("packed execution order changed between batches")
        layers = order
        batches.append(rows)
    if not batches:
        raise RuntimeError("empty evaluation split")
    data = torch.cat(batches)
    changed = data[:, 3].bool()
    return dict(samples=len(data), batches=len(batches), payload_sha256=digest.hexdigest(),
                layer_order=layers, prediction_change_pct=100 * int(changed.sum()) / len(data),
                all_samples=_summary(data, layers, config.steps),
                prediction_changed=_summary(data[changed], layers, config.steps),
                rule="First packed layer, then earliest zero-based time, then first C,H,W mismatch",
                margin="Dense pre-reset voltage minus threshold at that site. Near uses absolute <= tolerance.",
                interpretation="Descriptive association only. Prediction changes can also arise at readout.")


def main(argv=None):
    args, config, saved = compare_cifar._arguments(argv, description=__doc__, batch_size=16, batches=625)
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    settings = train_cifar._model_config(config)
    model = PackedResNet(**settings, backend="cuda")
    model.load_state_dict(saved["model"], strict=True)
    model.cuda().eval()
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            report = _diagnose(config, model, loader)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    report.update(epoch=saved["epoch"], dataset=config.dataset, model=config.model, settings=settings,
                  split="validation" if config.val_size and not config.test else "test",
                  split_size=len(loader.dataset), batch_size=config.batch_size, seed=config.seed,
                  steps=config.steps, encoding=config.encoding, dtype="float32", tf32=False,
                  cold_dispatch=True, torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


if __name__ == "__main__":
    main()
