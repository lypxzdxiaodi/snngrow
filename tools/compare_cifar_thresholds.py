# SPDX-License-Identifier: Apache-2.0
"""Compare training spikes and derivatives against three independent dense backends.

python -m tools.compare_cifar_thresholds --resume best.pt --data data --bn-mode stats \
    --batch-size 16 --max-eval-batches 8 --output comparisons.json

Only the dense references change layout. Set --add-backend counted to
compare count arithmetic, or --add-backend ordered for repeated gates.
No packed decisions are inputs to any reference. Native cuDNN and stock SJ
settings are always measured separately. To check a particular configuration,
add --require-aligned 1e-5. --amp fp16|bf16 enables CUDA autocast and
--loss-scale sets a static multiplier (default 128 for FP16, else 1).
The ordered references follow the packed gate's mixed precision policy.
Stock SJ CuPy cannot run BF16 neurons on some versions. Such cases are
recorded as unsupported and a separate FP32-neuron adapter is measured.
--fp32-readout uses the same FP32 output projection for every backend and
reports the isolated AMP head error on the same packed network's pooled
features. Native rows in this mode keep native convolutions and neurons.
--native-fp32 keeps unmodified native and ordered rows, adding FP32
accumulation, BN, neurons and dWeight without changing AMP gate rounding,
cuDNN geometry or the default SJ CuPy compiler flags. A dedicated separate
control disables CuPy contraction.
--probe-cudnn adds a small-map control with a zero row on the input
and filter, keeping cuDNN enabled. It requires --native-fp32.
--local-plif adds a model-local CuPy charge control with the original
compiler options, enabling --native-fp32 and --probe-cudnn. --require-local
also checks flips, logits, loss, gradient L2 and absolute BN error <= 1e-6.
--factorize adds independent controls for cell and BN precision, master
weights, gradient rounding, native convolution layout and SJ CuPy FMA.
It includes --ablate-cupy. --repeat-plif reruns the ordered SJ CuPy
backward with and without the fixed-order scalar reduction adapter. The full report is written even on mismatch.
"""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
from itertools import islice
import json
from math import isfinite, prod

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import FP32Readout, PackedPLIFCell, PackedResNet
from snngrow.experimental.amp import rounded_cupy_plif
from . import benchmark_cifar_training as training
from . import compare_cifar, diagnose_cifar, train_cifar
from .resnet_reference import (_fire, has_atgf, ordered_current, ordered_sj_model,
                               run, sj_convolution_policy, sj_fixed_decay, sj_key, sj_model,
                               torch_resnet)


@contextmanager
def _compiler(ordered, *, enable_fma=False):
    from spikingjelly import configure
    previous = configure.cuda_compiler_options
    try:
        if enable_fma:
            # Compare this to --fmad=false without changing other NVRTC
            # options. The native -use_fast_math also changes division etc.
            configure.cuda_compiler_options = ("--fmad=true",)
        elif ordered:
            # PLIF: round the product before the membrane update, like the
            # packed __fmul_rn and eager PyTorch code. Single-process probe.
            configure.cuda_compiler_options = ("--fmad=false",)
        yield
    finally:
        configure.cuda_compiler_options = previous


@contextmanager
def _sj_events(model, observe, fp32_cells):
    from spikingjelly.activation_based import neuron
    hooks = []

    def capture(node, inputs, out):
        observe(node, out, None)

    def promote(node, inputs):
        return (inputs[0].float(), *inputs[1:])

    try:
        for node in model.modules():
            if isinstance(node, neuron.BaseNode):
                if fp32_cells:
                    hooks.append(node.register_forward_pre_hook(promote))
                hooks.append(node.register_forward_hook(capture))
        yield
    finally:
        for hook in hooks:
            hook.remove()


@contextmanager
def _bn_inputs(model, promote):
    """Observe the effective BN inputs, optionally promoting just before BN."""
    hooks, dtypes = [], set()

    def probe(node, inputs):
        x = inputs[0].float() if promote else inputs[0]
        dtypes.add(str(x.dtype))
        if promote:
            return (x, *inputs[1:])

    try:
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                hooks.append(m.register_forward_pre_hook(probe))
        if not hooks:
            raise ValueError("missing reference BatchNorm2d")
        yield dtypes
    finally:
        for hook in hooks:
            hook.remove()


def _cases(ablate, factorize, mixed, multi):
    """Name, convolution policy, disable SJ CuPy contraction, CuPy only."""
    yield "native", None, False, False
    yield "ordered", "ordered", True, False
    if ablate or factorize:
        yield "layout_only", "ordered", False, True
        yield "compiler_only", None, True, True
    if not factorize:
        return
    yield "ordered_fma", "ordered", False, True
    if mixed:
        yield "cells", None, False, False
        yield "bn_cells", None, False, False
        yield "master", "master", True, False
        yield "cast", "cast", True, False
        yield "matched", "matched", True, False
        yield "matched_fastmath", "matched", False, True
    if multi:
        yield "single", "single", True, False
        yield "multi", "multi", True, False


def _fp32_fire(x, cell, observe):
    return _fire(x.float(), cell, observe)


def _gradients(loss, params, scale):
    # Static scale for a single diagnostic backward. No optimizer or scaler
    # updates and no autocast around the backward pass.
    values = torch.autograd.grad(loss if scale == 1 else loss * scale, tuple(params.values()))
    return {key: g if scale == 1 else g / scale for key, g in zip(params, values)}


def _autocast(dtype):
    return torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None)


def _readout_deltas(fc, features, labels, dtype, scale):
    """Independent dense oracle on fixed, detached rates. No new gate decisions."""
    if features.dtype != torch.float32 or not isinstance(fc, FP32Readout):
        raise ValueError("expected FP32 pooled features and classifier")
    rates = features.detach().requires_grad_()
    params = dict(rates=rates, weight=fc.weight, bias=fc.bias)

    def project(projection, enabled):
        with _autocast(dtype if enabled else None):
            scores = projection(rates).mean(0)
            loss = cross_entropy(scores, labels)
        return scores.detach(), _gradients(loss, params, scale)

    def direct(x):
        return torch.nn.functional.linear(x, fc.weight, fc.bias)

    ref, grads = project(direct, False)
    results = {}
    for key, op in (("autocast", direct), ("fp32", fc)):
        scores, actual = project(op, True)
        errors = {k: training._difference({k: grads[k]}, {k: actual[k]})["relative_l2"]
                  for k in params}
        results[key] = dict(logits_dtype=str(scores.dtype),
                            max_abs_logits=(scores - ref).abs().max().item(),
                            grad_l2=training._difference(grads, actual)["relative_l2"],
                            grad_l2_by_role=errors, exact=(
                                torch.equal(scores, ref) and all(torch.equal(grads[k], actual[k])
                                                                for k in params)))
    if not results["fp32"]["exact"]:
        raise AssertionError("FP32 head disagrees with independent projection")
    return results


def _gradient_roles(reference, packed):
    """Relative L2 per parameter family. Null denotes a zero reference norm."""
    groups = {}
    for k, value in reference.items():
        role = k.split(".")[-2]
        if role not in ("conv", "bn", "cell", "fc"):
            raise ValueError(f"unexpected ResNet parameter {k}")
        groups.setdefault(role, {})[k] = value
    return {role: training._difference(group, {k: packed[k] for k in group})["relative_l2"]
            for role, group in groups.items()}


def _cast_delta(matched, cast):
    """Measure the two independent runs directly, even if both diverge from packed."""
    delta = training._compare(matched, cast)
    return dict(max_abs_logits=delta["max_abs_logits"], loss_delta=delta["loss_delta"],
                max_abs_bn=delta["bn_buffers"]["max_abs"],
                grad_l2=delta["gradients"]["relative_l2"],
                grad_l2_by_role=_gradient_roles(matched[2], cast[2]))


def _reference(model, name, x, labels, packed, expected, keys, *, policy, dtype, scale,
               fp32_cells=False, fp32_bn=False, details=False, pair=None, cell_grads=None):
    sj = name.startswith("sj_")
    changes, event_dtypes = {}, set()

    @torch.no_grad()
    def observe(cell, events, level):
        key = keys[cell]
        if key in changes or events.shape != expected[key].shape:
            raise RuntimeError(f"invalid firing trace for {key}")
        event_dtypes.add(str(events.dtype))
        changes[key] = (expected[key] != events).sum()

    layout = sj_convolution_policy(model, policy) if sj and policy else nullcontext()
    with _autocast(dtype), layout, _bn_inputs(model, fp32_bn) as bn_dtypes:
        if sj:
            with _sj_events(model, observe, fp32_cells):
                y = run(model, name, x).mean(0)
        else:
            direct = ordered_current(model, policy=policy) if policy else False
            fire = _fp32_fire if fp32_cells else _fire
            y = torch_resnet(model, x, observe, direct=direct, fire=fire).mean(0)
        if expected.keys() != changes.keys():
            raise RuntimeError("mismatched neuron traces")
        loss = cross_entropy(y, labels)
    if name == "sj_cupy" and not has_atgf(loss):
        raise AssertionError("SJ CuPy training ATGF missing")
    params = dict(model.named_parameters())
    grads = _gradients(loss, params, scale)
    buffers = dict(model.named_buffers())
    if sj:
        def restore(tensors, target):
            if {sj_key(k) for k in target} != tensors.keys():
                raise ValueError("incompatible SJ tensor names")
            return {k: tensors[sj_key(k)] for k in target}
        grads = restore(grads, packed[2])
        buffers = restore(buffers, packed[3])
    if cell_grads is not None:
        cell_grads.update({k: g for k, g in grads.items() if k.endswith(".cell.w")})
        if not cell_grads:
            raise ValueError("--repeat-plif requires learnable PLIF neurons")
    ref = y.detach(), loss.item(), grads, buffers
    counts = torch.stack([changes[k] for k in expected]).tolist()
    result = training._compare(ref, packed)
    if not bn_dtypes:
        raise RuntimeError("reference did not execute batch normalization")
    report = dict(logits_dtype=str(y.dtype), spike_dtypes=sorted(event_dtypes), flips=sum(counts),
                  bn_input_dtypes=sorted(bn_dtypes),
                  first=next((k for k, n in zip(expected, counts) if n), None),
                  max_abs_logits=result["max_abs_logits"], changed=result["prediction_changes"],
                  loss_delta=result["loss_delta"], grad_l2=result["gradients"]["relative_l2"],
                  max_abs_grad=result["gradients"]["max_abs"],
                  max_abs_bn=result["bn_buffers"]["max_abs"])
    if details:
        report.update(flips_by_cell={k: n for k, n in zip(expected, counts) if n},
                      grad_l2_by_role=_gradient_roles(grads, packed[2]),
                      largest_abs_grad_delta_tensor=result["gradients"]["largest_tensor"])
    if pair is not None:
        if policy == "cast":
            # Buffer views would alias the next pass. Gradients come from
            # autograd.grad and have independent storage.
            pair[name] = (*ref[:3], {k: t.clone() for k, t in buffers.items()})
        elif policy == "matched":
            report["cast_vs_matched"] = _cast_delta(ref, pair.pop(name))
    return report


def _measure(model, models, spikes, labels, original, ablate, dtype, scale, factorize=False,
             repeat_plif=False, *, native_fp32=False, probe_small=False, probe_cudnn=False,
             local_plif=False):
    from spikingjelly.activation_based import functional

    @torch.no_grad()
    def reset(m):
        for k, v in m.named_buffers():
            v.copy_(original[k if m is model else reverse[k]])

    reverse = {sj_key(k): k for k in original}
    reset(model)
    with diagnose_cifar._capture(model) as events:
        rates = []
        probe = (model.fc.register_forward_pre_hook(
            lambda fc, args: rates.append(args[0].detach()))
            if isinstance(model.fc, FP32Readout) else None)
        try:
            with _autocast(dtype):
                logits = model(spikes)
                loss = cross_entropy(logits, labels)
        finally:
            if probe is not None:
                probe.remove()
        grads = _gradients(loss, dict(model.named_parameters()), scale)
        packed = (logits.detach(), loss.item(), grads,
                  {k: t.clone() for k, t in model.named_buffers()})
    names = {cell: k for k, cell in model.named_modules()}
    expected = {names[c]: t.unpack() for c, t in events.items()}
    x = spikes.unpack().float()
    rows, pair = {}, {}
    if rates:
        rows["readout"] = _readout_deltas(model.fc, rates[0], labels, dtype, scale)
    mixed = dtype is not None
    multi = model.sew == "ADD" and model.add_backend != "counted"
    cases = list(_cases(ablate, factorize, mixed, multi))
    if native_fp32:
        cases.extend([("native_fp32", "matched", False, False),
                      ("native_fp32_no_fma", "matched", True, True)])
    if probe_small:
        cases.extend([("probe_16", "probe16", True, False),
                      ("probe_8_16", "probe8_16", True, False)])
    if probe_cudnn:
        cases.extend([("cudnn_pad_row", "pad_row", False, False),
                      ("cudnn_pad_row_no_fma", "pad_row", True, True)])
    plif = isinstance(model.stem.cell, PackedPLIFCell)
    if local_plif and plif:
        cases.append(("local_plif", "pad_row", False, True))
    for kind, policy, precise, cupy_only in cases:
        rows[kind] = {}
        methods = ("sj_cupy",) if cupy_only else ("torch", "sj_torch", "sj_cupy")
        for backend in methods:
            if factorize:
                train_cifar._wait_for_cooling()
            ref = model if backend == "torch" else models[bool(policy), backend]
            keys = {ref.get_submodule(k if ref is model else sj_key(k + ".")[:-1]): k
                    for k in expected}

            def evaluate(fp32_cells=False, cell_grads=None):
                reset(ref)
                try:
                    local = kind == "local_plif"
                    scope = (rounded_cupy_plif(ref, require_all=True) if local else
                             _compiler(precise and backend == "sj_cupy", enable_fma=kind == "ordered_fma"))
                    with scope as cells:
                        result = _reference(ref, backend, x, labels, packed, expected, keys,
                                          policy=policy, dtype=dtype, scale=scale,
                                          fp32_cells=fp32_cells or kind in ("cells", "bn_cells"),
                                          fp32_bn=kind == "bn_cells", details=factorize or cell_grads is not None,
                                          cell_grads=cell_grads,
                                          pair=pair if kind in ("cast", "matched") else None)
                    if local:
                        result["rounded_cells"] = len(cells)
                    return result
                finally:
                    if ref is not model:
                        functional.reset_net(ref)

            if repeat_plif and kind == "ordered" and backend == "sj_cupy":
                # Compare repeats within each identical dense implementation.
                # Keep the adapter separate from the native and ordered probes.
                for group, fixed in ((kind, False), ("fixed_decay", True)):
                    first, second = {}, {}
                    with sj_fixed_decay(ref) if fixed else nullcontext():
                        report = evaluate(cell_grads=first)
                        other = evaluate(cell_grads=second)
                    row = rows.setdefault(group, {})
                    row[backend] = report
                    report["repeat_cell_grad"] = training._difference(first, second)
                    report["repeat_cell_grad"]["identical"] = all(
                        torch.equal(first[k].view(torch.int32), second[k].view(torch.int32))
                        for k in first)
                    report["repeat"] = {k: other[k] for k in
                                        ("flips", "max_abs_logits", "loss_delta", "max_abs_bn", "grad_l2")}
                continue
            try:
                rows[kind][backend] = evaluate()
            except NotImplementedError as error:
                if (backend != "sj_cupy" or kind not in ("native", "compiler_only")
                        or dtype != torch.bfloat16
                        or error.args != (torch.bfloat16,)):
                    raise
                rows[kind][backend] = dict(unsupported="SJ CuPy neuron rejects BF16")
            else:
                continue
            rows[kind]["sj_cupy_fp32_cells"] = evaluate(fp32_cells=True)
    if local_plif and not plif:
        # No PLIF charge to modify. Do not re-run the same IF network.
        rows["local_plif"] = {"sj_cupy": dict(rows["cudnn_pad_row"]["sj_cupy"],
                                              rounded_cells=0, reused_if=True)}
    if pair:
        raise RuntimeError("unpaired cast controls")
    return dict(packed_logits_dtype=str(logits.dtype),
                packed_payload_bytes=sum(t.payload.numel() for t in events.values()),
                decisions=sum(prod(t.shape) for t in expected.values()), **rows)


def _analyze(cfg, state, skip, ablate, dtype, scale, factorize=False, repeat_plif=False,
             native_fp32=False, probe_small=False, probe_cudnn=False, local_plif=False):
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
                         **_measure(model, models, spikes, labels.cuda(), buffers, ablate, dtype,
                                    scale, factorize, repeat_plif,
                                    native_fp32=native_fp32, probe_small=probe_small,
                                    probe_cudnn=probe_cudnn, local_plif=local_plif)))
    if len(rows) != cfg.max_eval_batches - skip:
        raise ValueError("requested range exceeds split")
    return dict(dataset=cfg.dataset, model=cfg.model, epoch=state["epoch"],
                bn_mode=cfg.bn_mode, add_backend=cfg.add_backend, seed=cfg.seed,
                steps=cfg.steps, batch_size=cfg.batch_size, validation_seed=cfg.validation_seed,
                dtype=str(dtype or torch.float32).split(".")[-1], tf32=False, loss_scale=scale,
                deterministic_cudnn=torch.backends.cudnn.deterministic,
                checkpoint_batch_limit=state["config"].get("max_train_batches"),
                split="validation" if cfg.val_size and not cfg.test else "test",
                payload_sha256=digest.hexdigest(), samples=sum(r["samples"] for r in rows),
                decisions=sum(r["decisions"] for r in rows), batches=rows, optimizer_steps=0,
                sj_cupy_atgf_observed=True, cudnn=torch.backends.cudnn.version(),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                protocol="Train-mode BN reset every pass, shared input, independent thresholds. "
                         "Grad L2 normalized by reference. Ordered uses interleaved width "
                         "or per-lane dense products and --fmad=false for SJ CuPy. Ordered AMP "
                         "rounds gate weights only, accumulating currents and dWeight in FP32. "
                         "sj_cupy_fp32_cells casts only SJ neuron inputs to FP32.")


def _check(rows, max_l2):
    """Fail closed on an unverified aligned reference, retaining native controls."""
    if not rows or not isfinite(max_l2) or max_l2 < 0:
        raise ValueError("expected nonempty results and finite, nonnegative tolerance")
    for row in rows:
        def check(key, result):
            l2 = result["grad_l2"]
            if (result["flips"] or result["max_abs_logits"] or result["max_abs_bn"]
                    or result.get("loss_delta", 0) or l2 is None or not 0 <= l2 <= max_l2):
                raise AssertionError(f"aligned reference diverged at batch {row['batch']} / {key}")

        for key in ("torch", "sj_torch", "sj_cupy"):
            report = row["ordered"][key]
            check(key, report)
            if "repeat" in report:
                check(key, report["repeat"])
        if "fixed_decay" in row:
            fixed = row["fixed_decay"]["sj_cupy"]
            check("fixed_decay", fixed)
            check("fixed_decay", fixed["repeat"])
            if not fixed["repeat_cell_grad"]["identical"]:
                raise AssertionError(f"fixed PLIF scalar gradients changed at batch {row['batch']}")


def check_local_alignment(rows, max_grad_l2, *, max_bn_abs=1e-6):
    """Check each local dense control against its own packed training pass."""
    if not rows or any(not isfinite(x) or x < 0 for x in (max_grad_l2, max_bn_abs)):
        raise ValueError("expected nonempty results and finite nonnegative tolerances")
    for row in rows:
        for backend in ("torch", "sj_torch", "sj_cupy"):
            key = "local_plif" if backend == "sj_cupy" else "cudnn_pad_row"
            result = row[key][backend]
            if backend == "sj_cupy":
                cells = result["rounded_cells"]
                if cells < 0 or (cells == 0) != result.get("reused_if", False):
                    raise ValueError("missing local PLIF charge evidence")
            grad = result["grad_l2"]
            if (result["flips"] or result["max_abs_logits"] or result["loss_delta"]
                    or not 0 <= result["max_abs_bn"] <= max_bn_abs
                    or grad is None or not 0 <= grad <= max_grad_l2):
                raise AssertionError(f"local control diverged at batch {row['batch']} / {backend}")


def main(argv=None):
    import cupy
    from spikingjelly import configure
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--amp", choices=("off", "fp16", "bf16"), default="off")
    parser.add_argument("--loss-scale", type=float)
    parser.add_argument("--fp32-readout", action=argparse.BooleanOptionalAction, default=None,
                        help="keep classifier FP32 on all backends, isolate AMP readout gradients")
    parser.add_argument("--local-plif", action="store_true",
                        help="use a separate local FP32 PLIF charge control with stock SJ options")
    parser.add_argument("--require-local", type=float, metavar="MAX_GRAD_L2",
                        help="check local controls for exact spikes/logits/loss and BN error <= 1e-6")
    parser.add_argument("--native-fp32", action="store_true",
                        help="also test FP32 accumulation and neurons on original cuDNN shapes")
    parser.add_argument("--probe-cudnn", action="store_true",
                        help="pad one row for small 3x3 stride-1 convolutions under --native-fp32")
    parser.add_argument("--probe-small", action="store_true",
                        help="compare bypassing cuDNN for 3x3 filters on 16x16 vs 16x16 and 8x8 "
                             "diagnostic, with CuPy neuron FMA disabled (requires --native-fp32)")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--repeat-plif", action="store_true",
                        help="repeat SJ CuPy PLIF backward with atomic and fixed block reductions")
    parser.add_argument("--factorize", action="store_true",
                        help="isolate convolution precision, layout, BN, neurons and CuPy FMA")
    parser.add_argument("--ablate-cupy", action="store_true",
                        help="also isolate SJ CuPy convolution layout and compiler options")
    parser.add_argument("--require-aligned", type=float, metavar="MAX_GRAD_L2",
                        help="require zero flips, exact logits/BN and bounded relative gradient L2")
    options, rest = parser.parse_known_args(argv)
    dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[options.amp]
    if options.require_local is not None:
        if not isfinite(options.require_local) or options.require_local < 0:
            parser.error("--require-local needs a finite nonnegative relative gradient tolerance")
        options.local_plif = True
    if options.local_plif:
        options.native_fp32 = options.probe_cudnn = True
    if options.probe_cudnn and not options.native_fp32:
        parser.error("--probe-cudnn requires --native-fp32")
    if options.probe_small and not options.native_fp32:
        parser.error("--probe-small requires --native-fp32")
    if options.native_fp32 and dtype is None:
        parser.error("--native-fp32 requires --amp fp16 or bf16")
    scale = options.loss_scale
    if scale is None:
        scale = 128. if dtype == torch.float16 else 1.
    if not isfinite(scale) or scale <= 0:
        parser.error("expected a finite positive loss scale")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        parser.error("BF16 unavailable on this device")
    limit = options.require_aligned
    if limit is not None and (not isfinite(limit) or limit < 0):
        parser.error("expected a finite nonnegative relative gradient tolerance")
    args, cfg, state = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=8)
    if options.fp32_readout is not None:
        cfg.fp32_readout = options.fp32_readout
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
            report = _analyze(cfg, state, options.skip, options.ablate_cupy, dtype, scale,
                              options.factorize, options.repeat_plif, options.native_fp32,
                              options.probe_small, options.probe_cudnn, options.local_plif)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    if options.native_fp32:
        report["native_fp32_protocol"] = (
            "Original cuDNN geometry. AMP gate rounding with FP32 accumulation, dWeight, "
            "BN and neurons. Original SJ CuPy compiler flags except native_fp32_no_fma. "
            "Unmodified native and aligned ordered controls retained. The strict alignment "
            "threshold applies only to ordered.")
    if options.probe_cudnn:
        report["cudnn_pad_row_protocol"] = (
            "As native_fp32, with cuDNN enabled. Add one trailing zero row to the input "
            "and filter for 3x3 stride-1 convolutions on 4x4, 8x8 and 16x16 inputs. No stream "
            "decomposition. cudnn_pad_row_no_fma additionally disables SJ CuPy contraction. "
            "Neither probe participates in the ordered alignment check.")
    if options.local_plif:
        report["local_plif_protocol"] = (
            "Use cudnn_pad_row for torch and SJ torch. SJ CuPy uses the same dense convolution "
            "and rounds the PLIF charge multiply locally. Keep original compiler flags and BPTT. "
            "Reuse the unmodified SJ CuPy padded run for IF-only models.")
    if options.probe_small:
        report["probe_16_protocol"] = (
            "Use native_fp32 for torch and SJ torch and native_fp32_no_fma for SJ CuPy. "
            "Only 3x3 convolutions on 16x16 inputs bypass cuDNN. Diagnostic only, excluded "
            "from the ordered alignment check.")
        report["probe_8_16_protocol"] = (
            "As probe_16, additionally bypass cuDNN for 3x3 convolutions on 8x8 inputs.")
    if getattr(cfg, "fp32_readout", False):
        report["readout_protocol"] = (
            "FP32 classifier on all backends. Compare autocast and FP32 heads against "
            "autocast-disabled linear on the same pooled packed-network rates. "
            "Head-only gradient L2 covers dRates, dWeight and dBias.")
    if options.repeat_plif:
        report["fixed_decay_protocol"] = (
            "Two passes per reduction with identical ordered convolutions, FP32 neurons "
            "and --fmad=false. Only fixed_decay replaces the CuPy atomic scalar sum with "
            "per-block partials and torch.sum. repeat_cell_grad compares PLIF gradients "
            "between repeats within that implementation.")
    report["native_cupy_options"] = list(configure.cuda_compiler_options)
    report["cupy"] = str(cupy.__version__)
    if options.factorize:
        policies = {
            "cells": "Native convolution and BN. Only cell inputs promoted to FP32.",
            "bn_cells": "Native convolution. BN and cell inputs promoted to FP32.",
            "master": "FP32 cuDNN with master weights, ordinary layout.",
            "cast": "FP32 cuDNN with rounded weights and rounded dWeight, ordinary layout.",
            "matched": "FP32 cuDNN with rounded weights, FP32 dWeight, ordinary layout.",
            "matched_fastmath": "Matched policy with original SJ CuPy compiler settings.",
            "single": "Ordered policy for one stream, matched policy for multi-stream.",
            "multi": "Ordered policy for multi-stream, matched policy for one stream.",
            "layout_only": "Ordered policy with original SJ CuPy compiler settings.",
            "compiler_only": "Native policy with --fmad=false for SJ CuPy.",
            "ordered_fma": "Ordered policy with --fmad=true as the only compiler flag.",
        }
        report["controls"] = {k: v for k, v in policies.items() if k in report["batches"][0]}
        report["controls"]["compiler"] = (
            "Default SJ options for native, cells, bn_cells, layout_only, matched_fastmath. "
            "Except ordered_fma, other SJ CuPy controls use --fmad=false. "
            "Each control compares to packed. cast_vs_matched compares dense cast directly "
            "to dense matched, normalized by the matched gradient norm.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    if limit is not None:
        _check(report["batches"], limit)
    if options.require_local is not None:
        check_local_alignment(report["batches"], options.require_local)
    return report


if __name__ == "__main__":
    main()
