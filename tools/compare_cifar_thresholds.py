# SPDX-License-Identifier: Apache-2.0
"""Compare training spikes and derivatives against three independent dense backends.

python -m tools.compare_cifar_thresholds --resume best.pt --data data --bn-mode stats \
    --batch-size 16 --max-eval-batches 8 --output comparisons.json

Only the dense references change layout. Set --add-backend counted to
compare count arithmetic, or --add-backend ordered for repeated gates.
No packed decisions are inputs to any reference. Native cuDNN and stock SJ
settings are always measured separately. To check a particular configuration,
add --require-aligned 1e-5. The full comparison is written even on mismatch.
"""
import argparse
from contextlib import contextmanager
import hashlib
from itertools import islice
import json
from math import isfinite, prod

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet
from . import benchmark_cifar_training as training
from . import compare_cifar, diagnose_cifar, train_cifar
from .resnet_reference import (has_atgf, ordered_current, ordered_sj_model,
                               run, sj_key, sj_model, torch_resnet)


@contextmanager
def _compiler(ordered):
    from spikingjelly import configure
    previous = configure.cuda_compiler_options
    try:
        if ordered:
            # PLIF: round the product before the membrane update, like the
            # packed __fmul_rn and eager PyTorch code. Single-process probe.
            configure.cuda_compiler_options = ("--fmad=false",)
        yield
    finally:
        configure.cuda_compiler_options = previous


@contextmanager
def _sj_events(model, observe):
    from spikingjelly.activation_based import neuron
    hooks = []

    def capture(node, inputs, out):
        observe(node, out, None)

    try:
        for node in model.modules():
            if isinstance(node, neuron.BaseNode):
                hooks.append(node.register_forward_hook(capture))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def _reference(model, name, x, labels, packed, expected, keys, *, ordered):
    sj = name.startswith("sj_")
    changes = {}

    @torch.no_grad()
    def observe(cell, events, level):
        key = keys[cell]
        if key in changes or events.shape != expected[key].shape:
            raise RuntimeError(f"invalid firing trace for {key}")
        changes[key] = (expected[key] != events).sum()

    if sj:
        with _sj_events(model, observe):
            y = run(model, name, x).mean(0)
    else:
        direct = ordered_current(model) if ordered else False
        y = torch_resnet(model, x, observe, direct=direct).mean(0)
    if expected.keys() != changes.keys():
        raise RuntimeError("mismatched neuron traces")
    loss = cross_entropy(y, labels)
    if name == "sj_cupy" and not has_atgf(loss):
        raise AssertionError("SJ CuPy training ATGF missing")
    params = dict(model.named_parameters())
    grads = dict(zip(params, torch.autograd.grad(loss, tuple(params.values()))))
    buffers = dict(model.named_buffers())
    if sj:
        def restore(tensors, target):
            if {sj_key(k) for k in target} != tensors.keys():
                raise ValueError("incompatible SJ tensor names")
            return {k: tensors[sj_key(k)] for k in target}
        grads = restore(grads, packed[2])
        buffers = restore(buffers, packed[3])
    ref = y.detach(), loss.item(), grads, buffers
    counts = torch.stack([changes[k] for k in expected]).tolist()
    result = training._compare(ref, packed)
    return dict(flips=sum(counts), first=next((k for k, n in zip(expected, counts) if n), None),
                max_abs_logits=result["max_abs_logits"], changed=result["prediction_changes"],
                loss_delta=result["loss_delta"], grad_l2=result["gradients"]["relative_l2"],
                max_abs_grad=result["gradients"]["max_abs"],
                max_abs_bn=result["bn_buffers"]["max_abs"])


def _measure(model, models, spikes, labels, original, ablate):
    from spikingjelly.activation_based import functional

    @torch.no_grad()
    def reset(m):
        for k, v in m.named_buffers():
            v.copy_(original[k if m is model else reverse[k]])

    reverse = {sj_key(k): k for k in original}
    reset(model)
    with diagnose_cifar._capture(model) as events:
        packed = training._step(model, "scheduled", spikes, labels, retain=True)
    names = {cell: k for k, cell in model.named_modules()}
    expected = {names[c]: t.unpack() for c, t in events.items()}
    x = spikes.unpack().float()
    rows = {}
    options = [("native", False, False), ("ordered", True, True)]
    if ablate:
        options.extend((("layout_only", True, False), ("compiler_only", False, True)))
    for kind, aligned, precise in options:
        rows[kind] = {}
        methods = ("sj_cupy",) if aligned != precise else ("torch", "sj_torch", "sj_cupy")
        for backend in methods:
            ref = model if backend == "torch" else models[aligned, backend]
            reset(ref)
            keys = {ref.get_submodule(k if ref is model else sj_key(k + ".")[:-1]): k
                    for k in expected}
            with _compiler(precise and backend == "sj_cupy"):
                rows[kind][backend] = _reference(ref, backend, x, labels, packed, expected,
                                                 keys, ordered=aligned)
            if ref is not model:
                functional.reset_net(ref)
    return dict(decisions=sum(prod(t.shape) for t in expected.values()), **rows)


def _analyze(cfg, state, skip, ablate):
    model = PackedResNet(**train_cifar._model_config(cfg), backend="cuda")
    model.load_state_dict(state["model"], strict=True)
    model.cuda().train()
    models = {(kind, "sj_" + backend): make(model, backend)
              for kind, make in ((False, sj_model), (True, ordered_sj_model))
              for backend in ("torch", "cupy")}
    buffers = {k: b.detach().clone() for k, b in model.named_buffers()}
    loader = train_cifar._loader(cfg, False, train_cifar._eval_rng(cfg, loader=True))
    rng = train_cifar._eval_rng(cfg)
    digest, rows = hashlib.sha256(), []
    for i, (images, labels) in enumerate(islice(loader, cfg.max_eval_batches), 1):
        train_cifar._wait_for_cooling()
        spikes = train_cifar._encode(cfg, images.cuda(), rng)
        if i <= skip:
            continue
        digest.update(spikes.payload.cpu().numpy().tobytes())
        rows.append(dict(batch=i, samples=len(labels),
                         **_measure(model, models, spikes, labels.cuda(), buffers, ablate)))
    if len(rows) != cfg.max_eval_batches - skip:
        raise ValueError("requested range exceeds split")
    return dict(dataset=cfg.dataset, model=cfg.model, epoch=state["epoch"],
                bn_mode=cfg.bn_mode, add_backend=cfg.add_backend, seed=cfg.seed,
                steps=cfg.steps, batch_size=cfg.batch_size, validation_seed=cfg.validation_seed,
                dtype="float32", tf32=False,
                split="validation" if cfg.val_size and not cfg.test else "test",
                payload_sha256=digest.hexdigest(), samples=sum(r["samples"] for r in rows),
                decisions=sum(r["decisions"] for r in rows), batches=rows, optimizer_steps=0,
                sj_cupy_atgf_observed=True, cudnn=torch.backends.cudnn.version(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                protocol="Train-mode BN reset every pass, shared input, independent thresholds. "
                         "Grad L2 normalized by reference. Ordered uses interleaved width "
                         "on dense convolutions and --fmad=false for SJ CuPy.")


def _check(rows, max_l2):
    """Fail closed on an unverified aligned reference, retaining native controls."""
    if not rows or not isfinite(max_l2) or max_l2 < 0:
        raise ValueError("expected nonempty results and finite, nonnegative tolerance")
    for row in rows:
        for key in ("torch", "sj_torch", "sj_cupy"):
            result = row["ordered"][key]
            l2 = result["grad_l2"]
            if (result["flips"] or result["max_abs_logits"] or result["max_abs_bn"]
                    or l2 is None or not 0 <= l2 <= max_l2):
                raise AssertionError(f"aligned reference diverged at batch {row['batch']} / {key}")


def main(argv=None):
    import cupy
    from spikingjelly import configure
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--ablate-cupy", action="store_true",
                        help="also isolate SJ CuPy convolution layout and compiler options")
    parser.add_argument("--require-aligned", type=float, metavar="MAX_GRAD_L2",
                        help="require zero flips, exact logits/BN and bounded relative gradient L2")
    options, rest = parser.parse_known_args(argv)
    limit = options.require_aligned
    if limit is not None and (not isfinite(limit) or limit < 0):
        parser.error("expected a finite nonnegative relative gradient tolerance")
    args, cfg, state = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=8)
    if (not 0 <= options.skip < cfg.max_eval_batches or args.output.exists()
            or cfg.bn_mode not in ("torch", "stats") or cfg.add_backend not in (
                "auto", "ordered", "fused", "counted")
            or args.no_training_probe or args.output.suffix != ".json"):
        parser.error("expected a new JSON file, nonempty range, training, torch/stats BN and fused ADD")
    if (torch.cuda.current_stream() != torch.cuda.default_stream() or
            cupy.cuda.get_current_stream().ptr != torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("use a shared default CUDA stream")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            report = _analyze(cfg, state, options.skip, options.ablate_cupy)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    report["native_cupy_options"] = list(configure.cuda_compiler_options)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if limit is not None:
        _check(report["batches"], limit)
    return report


if __name__ == "__main__":
    main()
