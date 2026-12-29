# SPDX-License-Identifier: Apache-2.0
"""Paired short AMP fine-tuning probes on a real CIFAR validation split.

Example: python -m tools.probe_amp_convergence --resume runs/c10/best.pt
    --data ./data --amp fp16 --updates 12 --val-offset 4800 --output c10.json

Every seed starts from the same checkpoint and fresh SGD state. Each method
then trains independently on the same encoded batches. Only the first step
has identical weights. Later gradient gaps include trajectory divergence.
Both endpoints are scored by a common packed evaluation model with each
method's own parameters and BN buffers. These are short probes, not full
training runs or estimates of test-set accuracy.
"""
import argparse
import copy
from contextlib import ExitStack
import hashlib
from itertools import islice
import json
from math import isfinite
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Subset

from snngrow.experimental import PackedResNet
from snngrow.experimental.amp import rounded_cupy_plif
from . import train_cifar
from .benchmark_cifar_training import _difference
from .compare_cifar_thresholds import _gradients
from .resnet_reference import (has_atgf, ordered_current, ordered_sj_model, run,
                               sj_convolution_policy, sj_key, torch_resnet)


def _options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--resume", required=True, type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--amp", required=True, choices=("fp16", "bf16"))
    p.add_argument("--seeds", nargs="+", type=int, default=[4101, 4102, 4103])
    p.add_argument("--updates", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-offset", type=int, default=0, help="number of held-out images to skip")
    p.add_argument("--val-batches", type=int, default=8)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--momentum", type=float, default=.9)
    p.add_argument("--backends", nargs="+", choices=("packed", "torch", "sj_torch", "sj_cupy"),
                   default=["packed", "torch", "sj_torch", "sj_cupy"])
    p.add_argument("--check-last", action=argparse.BooleanOptionalAction, default=True,
                   help="repeat dense gradients at the packed state before the last update")
    a = p.parse_args(argv)
    if a.output.suffix != ".json" or a.output.exists() or a.output.resolve() == a.resume.resolve():
        p.error("choose a new JSON output distinct from the checkpoint")
    if "packed" not in a.backends or len(set(a.backends)) != len(a.backends):
        p.error("--backends requires packed and no duplicates")
    a.compare = [k for k in a.backends if k != "packed"]
    if len(set(a.seeds)) != len(a.seeds) or any(not 0 <= s < 2**32 for s in a.seeds):
        p.error("expected distinct uint32 seeds and distinct backends")
    if a.updates < 2 or a.batch_size < 1 or a.val_offset < 0 or a.val_batches < 1:
        p.error("expected at least two updates and valid batch and split sizes")
    if not isfinite(a.lr) or a.lr <= 0 or not 0 <= a.momentum < 1:
        p.error("expected finite positive lr and momentum in [0, 1)")
    return a


def _batches(cfg, dataset, count, seed=None):
    training = seed is not None
    if len(dataset) < count * cfg.batch_size:
        raise ValueError("requested full batches exceed the split")
    generator = (torch.Generator().manual_seed(seed) if training
                 else train_cifar._eval_rng(cfg, loader=True))
    rng = (torch.Generator(device=cfg.device).manual_seed(seed + 1) if training
           else train_cifar._eval_rng(cfg))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=training, generator=generator)
    # Materialize the crop/flip and encoding once, before any model consumes RNG.
    batches, digest = [], hashlib.sha256()
    with torch.random.fork_rng(devices=[]):
        if training:
            torch.random.default_generator.manual_seed(seed + 2)
        for images, labels in islice(loader, count):
            spikes = train_cifar._encode(cfg, images.to(cfg.device), rng)
            digest.update(spikes.payload.cpu().numpy().tobytes())
            digest.update(labels.numpy().tobytes())
            batches.append((spikes, labels.to(cfg.device)))
    return batches, digest.hexdigest()


def _score(logits, labels):
    loss = cross_entropy(logits.float(), labels)
    if not isfinite(loss.item()):
        raise FloatingPointError("nonfinite loss")
    return loss, int((logits.argmax(1) == labels).sum().item())


@torch.no_grad()
def _evaluate(evaluator, state, batches, dtype):
    evaluator.load_state_dict(state, strict=True)
    evaluator.eval()
    loss, correct, total = 0., 0, 0
    for spikes, target in batches:
        train_cifar._wait_for_cooling()
        with torch.autocast("cuda", dtype=dtype):
            y = evaluator(spikes)
        value, hits = _score(y, target)
        total += len(target)
        loss += value.item() * len(target)
        correct += hits
    return dict(samples=total, loss=loss / total, accuracy=correct / total)


def _as_packed(tensors, keys, method):
    if not method.startswith("sj_"):
        if tensors.keys() != keys.keys():
            raise ValueError("parameter or buffer mismatch")
        return tensors
    if {sj_key(k) for k in keys} != tensors.keys():
        raise ValueError("SpikingJelly parameter or buffer mismatch")
    return {k: tensors[sj_key(k)] for k in keys}


def _norm(values):
    norm = torch.linalg.vector_norm(torch.stack(
        [torch.linalg.vector_norm(t.detach(), dtype=torch.float64) for t in values.values()])).item()
    if not isfinite(norm):
        raise FloatingPointError("nonfinite norm")
    return norm


@torch.no_grad()
def _update(opt, params, grads):
    grad_norm = _norm(grads)
    before = {k: p.detach().clone() for k, p in params.items()}
    for name, p in params.items():
        p.grad = grads[name]
    opt.step()
    opt.zero_grad(set_to_none=True)
    delta = {k: p - before[k] for k, p in params.items()}
    update_norm = _norm(delta)
    if grad_norm == 0. or update_norm == 0.:
        raise FloatingPointError("zero gradient or ineffective optimizer step")
    return delta, grad_norm, update_norm


def _step(method, model, params, opt, spikes, labels, dtype, scale):
    train_cifar._wait_for_cooling()
    with torch.autocast("cuda", dtype=dtype):
        if method == "packed":
            logits = model(spikes)
        elif method == "torch":
            dense = ordered_current(model, policy="pad_row")
            logits = torch_resnet(model, spikes.unpack().float(), direct=dense).mean(0)
        else:
            logits = run(model, method, spikes.unpack().float()).mean(0)
        loss, hits = _score(logits, labels)
    if method == "sj_cupy" and not has_atgf(loss):
        raise RuntimeError("missing SJ CuPy autograd kernel")
    grads = _gradients(loss, params, scale)
    if opt is None:
        return grads, logits.detach()
    delta, grad_norm, update_norm = _update(opt, params, grads)
    return (dict(loss=loss.item(), accuracy=hits / len(labels), gradient_norm=grad_norm,
                 update_norm=update_norm), grads, delta, logits.detach())


def _configure(stack, cfg, models):
    for m, model in models.items():
        model.train()
        if m.startswith("sj_"):
            stack.enter_context(sj_convolution_policy(model, "pad_row"))
        if m == "sj_cupy" and cfg.neuron == "plif":
            stack.enter_context(rounded_cupy_plif(model, require_all=True))


def _trajectory(a, cfg, base, train, val, baseline, dtype, scale):
    methods = ["packed", *a.compare]
    evaluator = copy.deepcopy(base)
    initial = {k: p.detach() for k, p in base.named_parameters()}
    models = {m: (ordered_sj_model(base, m[3:]) if m.startswith("sj_") else copy.deepcopy(base))
              for m in methods}
    params = {m: _as_packed(dict(models[m].named_parameters()), initial, m) for m in methods}
    opts = {m: torch.optim.SGD(params[m].values(), lr=a.lr, momentum=a.momentum,
                               foreach=False) for m in methods}
    train_before = _evaluate(evaluator, base.state_dict(), train, dtype)
    history, anchor = [], None
    with ExitStack() as stack:
        _configure(stack, cfg, models)
        for i, (spikes, labels) in enumerate(train, 1):
            if a.check_last and a.compare and i == len(train):
                anchor = copy.deepcopy(models["packed"].state_dict())
            row = {}
            for m in methods:
                metrics, grads, delta, logits = _step(
                    m, models[m], params[m], opts[m], spikes, labels, dtype, scale)
                row[m] = metrics
                if m == "packed":
                    ref_grad, ref_delta, ref_logits = grads, delta, logits
                else:
                    metrics.update(
                        gradient_l2=_difference(ref_grad, grads)["relative_l2"],
                        update_l2=_difference(ref_delta, delta)["relative_l2"],
                        prediction_changes=(ref_logits.argmax(1) != logits.argmax(1)).sum().item())
            history.append(dict(step=i, methods=row))

    final = {}
    for m in methods:
        state = _as_packed(models[m].state_dict(), base.state_dict(), m)
        drift = {k: state[k] - value for k, value in initial.items()}
        if m == "packed":
            packed_drift = drift
        final[m] = dict(
            validation=_evaluate(evaluator, state, val, dtype),
            train=_evaluate(evaluator, state, train, dtype),
            weight_change_norm=_norm(drift),
            weight_change_l2=_difference(packed_drift, drift)["relative_l2"])
    # The independent endpoints have already been recorded. Reuse disposable
    # peers for a gradient-only replay, without another optimizer update.
    replay = {}
    if anchor is not None:
        with ExitStack() as stack:
            peers = {m: models[m] for m in a.compare}
            _configure(stack, cfg, peers)
            for m, peer in peers.items():
                state = ({sj_key(k): v for k, v in anchor.items()} if m.startswith("sj_") else anchor)
                peer.load_state_dict(state, strict=True)
                grads, logits = _step(m, peer, params[m], None, *train[-1], dtype, scale)
                replay[m] = dict(gradient_l2=_difference(ref_grad, grads)["relative_l2"],
                                 max_abs_logits=(ref_logits - logits).abs().max().item(),
                                 prediction_changes=(ref_logits.argmax(1) != logits.argmax(1)).sum().item())
    return dict(train_before=train_before, validation_before=baseline, final=final,
                history=history, shared_last=replay)


def _probe(a, cfg, saved):
    dtype = torch.float16 if a.amp == "fp16" else torch.bfloat16
    scale = 128. if dtype == torch.float16 else 1.
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unsupported")
    if cfg.fake or not cfg.val_size or cfg.test or cfg.profile != "full":
        raise ValueError("expected full-width, real CIFAR checkpoint with held-out validation")
    # Keep sample-level augmentation identical across loader implementations.
    cfg.cifar_loader = "torchvision"
    cfg.add_backend = "ordered" if cfg.model.startswith("sew") else "auto"
    train = train_cifar._loader(cfg, True, torch.Generator()).dataset
    valid = train_cifar._loader(cfg, False, train_cifar._eval_rng(cfg, loader=True)).dataset
    stop = a.val_offset + a.val_batches * a.batch_size
    if stop > len(valid):
        raise ValueError("requested validation range exceeds the split")
    if set(train.indices).intersection(valid.indices):
        raise ValueError("training and validation overlap")
    val, val_digest = _batches(cfg, Subset(valid, range(a.val_offset, stop)), a.val_batches)
    base = PackedResNet(**train_cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(saved["model"], strict=True)
    base.cuda().train()
    baseline = _evaluate(copy.deepcopy(base), base.state_dict(), val, dtype)
    runs = []
    for seed in a.seeds:
        data, digest = _batches(cfg, train, a.updates, seed)
        result = _trajectory(a, cfg, base, data, val, baseline, dtype, scale)
        runs.append(dict(seed=seed, train_digest=digest, **result))
    return dict(
        dataset=cfg.dataset, model=cfg.model, epoch=saved["epoch"], neuron=cfg.neuron,
        batch_size=cfg.batch_size, steps=cfg.steps, amp=a.amp, loss_scale=scale, updates=a.updates,
        lr=a.lr, momentum=a.momentum, backends=a.backends, add_backend=cfg.add_backend, bn_mode=cfg.bn_mode,
        encoding=cfg.encoding, cifar_loader=cfg.cifar_loader, validation_seed=cfg.validation_seed,
        val_offset=a.val_offset,
        validation_digest=val_digest, runs=runs, pytorch=str(torch.__version__),
        cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
        protocol="Independent SGD from common weights, fresh momentum, static loss scale, "
                 "paired examples and spikes. pad_row FP32 currents under AMP for dense controls, "
                 "local FP32 SJ CuPy PLIF charge. Endpoint metrics use each method's own weights "
                 "and BN buffers in the same packed evaluator. Relative L2 normalized by packed. "
                 "shared_last replays peer gradients on packed weights and buffers immediately "
                 "before the last update, without stepping. "
                 "Seed changes shuffle, augmentation and training encoding, not the checkpoint.")


def main(argv=None):
    a = _options(argv)
    flags = ["--resume", str(a.resume), "--eval-only", "--device", "cuda", "--amp", "off",
             "--batch-size", str(a.batch_size), "--bn-mode", "torch", "--workers", "0"]
    if a.data:
        flags.extend(["--data", str(a.data)])
    cfg, saved = train_cifar._arguments(flags)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                         allow_tf32=False):
            report = _probe(a, cfg, saved)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    text = json.dumps(report, allow_nan=False, indent=2)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    return report


if __name__ == "__main__":
    main()
