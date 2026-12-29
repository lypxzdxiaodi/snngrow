# SPDX-License-Identifier: Apache-2.0
"""Bounded, opt-in training calibration. No timing or density readback in forward."""
import copy
from functools import partial
import math
import random
from statistics import median
from time import perf_counter_ns

import torch

from ._backend import cuda_extension, use_cuda
from .block import PackedConvBNNeuron
from .amp import FP32Readout
from .neurons import PackedPLIFCell
from .packed import PackedSpikes


def validate_options(memory, add):
    if memory is not True and memory is not False and memory != "auto":
        raise ValueError("memory_efficient must be True, False or 'auto'")
    if add not in ("auto", "fused", "separate", "counted", "ordered"):
        raise ValueError("add_backend must be auto, fused, counted, ordered or separate")


def _precision():
    return str(torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32)


def _signature(net):
    model = [list(net.layers), list(net.widths), net.in_channels, net.fc.out_features,
            net.small_stem, net.sew, type(net.stem.cell).__name__, net.stem.conv.backend,
            net.memory_efficient, net.add_backend, str(net.stem.conv.weight.dtype)]
    if isinstance(net.fc, FP32Readout):
        model.append("fp32_readout")
    if getattr(net, "fused_if_bn_backward", False):
        model.append("fused_if_bn_backward")
    return model if net.bn_mode == "fused" else model + [net.bn_mode]


def _candidates(net):
    modes = (["saved", "selective", "replay"] if net.memory_efficient == "auto"
             else ["replay" if net.memory_efficient else "saved"])
    # "auto" can fuse eligible layers and falls back for unsupported geometries.
    adds = (["auto", "separate"] if net.sew == "ADD" and net.add_backend == "auto"
            else [net.add_backend])
    return [(m, a) for m in modes for a in adds]


def _eligible_add(unit):
    conv = unit.conv
    return (hasattr(unit, "add_backend")
            and conv.in_channels % 32 == conv.out_channels % 8 == 0
            and conv.kernel_size in ((3, 3), (1, 1)) and conv.groups == 1
            and conv.dilation == (1, 1) and conv.stride in ((1, 1), (2, 2))
            and conv.padding == (conv.kernel_size[0] // 2,) * 2)


def _overlap(terms, counts):
    """Count positions with two or more active gates directly in packed bytes."""
    a, b = (t._data for t in terms[:2])
    pair = a & b
    if len(terms) == 3:
        pair |= (a | b) & terms[2]._data
    return counts[pair.long()].sum().item() / math.prod(terms[0].shape)


def _combine_profiles(profiles, alternative):
    """Prefer a measured win that survives the highest-overlap calibration batch.

    Equal weight per example. Require a 3% aggregate win, no regression on
    the most coincident case beyond 3% noise, and no outlier above 10%.
    This only happens on a disposable model, before capture or training.
    """
    if len(profiles) == 1:
        return profiles[0]
    merged = {}
    for name in profiles[0]:
        if any(name not in p for p in profiles):
            continue
        rows = [p[name] for p in profiles]
        us = {k: sum(r["median_us"][k] for r in rows) / len(rows)
              for k in ("auto", alternative)}
        overlap = [r["overlap"] for r in rows]
        use = (us[alternative] < .97 * us["auto"]
               and all(r["median_us"][alternative] <= r["median_us"]["auto"] *
                       (1.03 if r["overlap"] == max(overlap) else 1.10) for r in rows))
        info = dict(rows[0], sample_overlaps=overlap, max_overlap=max(overlap),
                    mean_median_us=us, sample_median_us=[r["median_us"] for r in rows])
        if "bitwise_equal" in info:
            info["bitwise_equal"] = all(r["bitwise_equal"] for r in rows)
            use &= info["bitwise_equal"]
        info.update(use_alternative=use, counted=alternative == "counted" and use)
        merged[name] = info
    return merged


def _profile_examples(net, x, guards, counts, alternative, *, verify=False):
    profiles = [_profile_add(net, sample, counts, alternative, verify=verify)
                for sample in (x, *guards)]
    return _combine_profiles(profiles, alternative)


@torch.no_grad()
def _profile_add(net, x, counts, alternative, *, verify=False):
    """Observe each real ADD input on a disposable copy or frozen snapshot.

    Only compare aligned spatial kernels. Never dispatch the generic
    counted fallback automatically or time anything in production forward.
    """
    if (net.sew != "ADD" or net.add_backend != "auto"
            or not hasattr(cuda_extension(), f"packed_{alternative}_cuda")):
        return {}
    from .terms import sum_current

    names = {u: name for name, u in net.named_modules()
             if isinstance(u, PackedConvBNNeuron) and _eligible_add(u)}
    if not names:
        return {}
    probes, handles = {}, []

    def capture(unit, args):
        terms = args[0]
        if not isinstance(terms, tuple) or len(terms) not in (2, 3):
            return
        t, n, _, h, w = terms[0].shape
        if (h != w or w not in (4, 8, 16, 32) or t * n > 65535
                or t * n * max(unit.conv.in_channels, unit.conv.out_channels) * h * w >= 2**31
                or any(a._data.data_ptr() % 4 for a in terms)):
            return
        probes[names[unit]] = (terms, unit.conv)

    try:
        for unit in names:
            handles.append(unit.register_forward_pre_hook(capture))
        net(x)
    finally:
        for handle in handles:
            handle.remove()

    report = {}
    for name, (terms, conv) in probes.items():
        samples = {"auto": [], alternative: []}
        if verify:
            # Inference preparation has no gradient probe. Check every
            # FP32 current bit, not only final predictions after the gate.
            original = sum_current(terms, conv, "auto")[0]
            trial = sum_current(terms, conv, alternative)[0]
            matches = torch.equal(original.view(torch.int32), trial.view(torch.int32))
            del original, trial
        else:
            for mode in samples:
                sum_current(terms, conv, mode)
        events = []
        for i in range(6):
            for mode in (samples if i % 2 == 0 else reversed(samples)):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(3):
                    sum_current(terms, conv, mode)
                end.record()
                events.append((mode, start, end))
        events[-1][2].synchronize()
        for mode, start, end in events:
            samples[mode].append(start.elapsed_time(end) * 1000 / 3)
        us = {k: median(v) for k, v in samples.items()}
        rates = [counts[t._data.long()].sum().item() / math.prod(t.shape) for t in terms]
        report[name] = dict(shape=list(terms[0].shape), rates=rates, median_us=us,
                            overlap=_overlap(terms, counts),
                            alternative=alternative, use_alternative=us[alternative] < .97 * us["auto"])
        if verify:
            report[name]["bitwise_equal"] = matches
            report[name]["use_alternative"] &= matches
        # Retain the old field for consumers of the v1 guarded report.
        report[name]["counted"] = alternative == "counted" and report[name]["use_alternative"]
    return report


def _configure(net, shape, mode, add, alternative="counted"):
    """Select replay independently by stage for the cold/partial schedule."""
    key = (tuple(shape), mode, add) + ((alternative,) if isinstance(add, tuple) else ())
    if net._active_schedule == key:
        return
    if isinstance(add, tuple):
        selected = {net.get_submodule(name) for name in add}
    t, n, _, h, w = shape
    if not net.small_stem:
        h, w = (h + 1) // 2, (w + 1) // 2
    maps = [net.stem] + [getattr(net, f"layer{i+1}") for i in range(len(net.layers))]
    for stage, parent in enumerate(maps):
        if stage > 1 or (stage == 1 and not net.small_stem):
            h, w = (h + 1) // 2, (w + 1) // 2
        for unit in parent.modules():
            if isinstance(unit, PackedConvBNNeuron):
                maps_saved = 3 if isinstance(unit.cell, PackedPLIFCell) else 2
                estimate = t * n * unit.conv.out_channels * h * w * 4 * maps_saved
                unit.memory_efficient = (mode == "replay" or
                                         (mode == "selective" and estimate >= 1 << 20))
                if hasattr(unit, "add_backend"):
                    if isinstance(add, tuple):
                        unit.add_backend = alternative if unit in selected else "auto"
                    else:
                        unit.add_backend = add
    net._active_schedule = key


def apply_schedule(net, x):
    choice = net._plans.get((x.shape, str(x.device), _precision()))
    if choice is None:
        fallback = ("selective" if net.memory_efficient == "auto"
                    else "replay" if net.memory_efficient else "saved")
        choice = (fallback, net.add_backend)
    _configure(net, x.shape, *choice)


def clear_schedule(net):
    net._plans.clear()
    for unit in net.modules():
        if isinstance(unit, PackedConvBNNeuron):
            unit.memory_efficient = net.memory_efficient is not False
            if hasattr(unit, "add_backend"):
                unit.add_backend = net.add_backend
    net._active_schedule = None
    return net


def _packed_trace(model, step):
    """Record immutable payloads on a throwaway copy, never in timed forwards."""
    trace, handles = {}, []

    def remember(module, inputs, result):
        trace[module] = result[0]._data

    try:
        for unit in model.modules():
            if isinstance(unit, PackedConvBNNeuron):
                handles.append(unit.register_forward_hook(remember))
        step()
    finally:
        for handle in handles:
            handle.remove()
    return trace


def _first_flip(reference, trial):
    if reference.keys() != trial.keys():
        raise RuntimeError("calibration observed different firing layers")
    for unit, expected in reference.items():
        if not torch.equal(expected, trial[unit]):
            return unit
    return None


def _guard_routes(probe, shape, mode, selected, checks, changes, alternative="counted"):
    # Undo the latest switch upstream of the first firing difference.
    # A change invisible at one BN output may still affect its reset later.
    names = {u: name for name, u in probe.named_modules()}
    while selected:
        _configure(probe, shape, mode, selected, alternative)
        # A rollback can expose a new mismatch on an earlier input.
        # Restart all checks after each removal. The set only shrinks.
        for batch, (step, reference) in enumerate(checks):
            flip = _first_flip(reference, _packed_trace(probe, step))
            if flip is not None:
                break
        else:
            break
        previous = []
        for unit in reference:
            if names[unit] in selected:
                previous.append(names[unit])
            if unit is flip:
                break
        if not previous:
            # A nondeterministic earlier operation already diverged.
            changes.append(dict(memory=mode, batch=batch, first=names[flip], removed=list(selected)))
            return ()
        changes.append(dict(memory=mode, batch=batch, first=names[flip], removed=[previous[-1]]))
        selected = tuple(name for name in selected if name != previous[-1])
    return selected


def _choose(rows, budget):
    """Fastest measured feasible plan. Break close ties in favor of memory."""
    feasible = [r for r in rows if budget is None or r["peak_bytes"] <= budget]
    if not feasible:
        return min(rows, key=lambda r: (r["peak_bytes"], r["median_us"])), False
    best = min(row["median_us"] for row in feasible)
    near = (r for r in feasible if r["median_us"] <= best * 1.03)
    return min(near, key=lambda r: (r["peak_bytes"], r["median_us"])), True


def restore_schedule(net, report):
    device = net.stem.conv.weight.device
    if (report.get("version") not in (1, 2) or report.get("model") != _signature(net)
            or device.type != "cuda" or report.get("gpu") != torch.cuda.get_device_name(device)):
        raise ValueError("schedule does not match model or GPU")
    row = report["chosen"]
    # Historical v1 reports keep their original counted/gated arithmetic.
    exact = report["version"] == 2
    if exact and (report.get("numeric_policy") != "exact" or row.get("counted_layers")
                  or (net.add_backend == "auto" and row["add"] != "auto")):
        raise ValueError("invalid exact schedule")
    if not exact and row.get("ordered_layers"):
        raise ValueError("ordered layers require a v2 schedule")
    alternative = "ordered" if exact else "counted"
    layers = row.get(alternative + "_layers", [])
    if not isinstance(layers, list) or not all(isinstance(n, str) for n in layers):
        raise ValueError(f"invalid {alternative} layers")
    if layers:
        units = dict(net.named_modules())
        if (row["add"] != "auto" or net.sew != "ADD" or len(layers) != len(set(layers))
                or not hasattr(cuda_extension(), f"packed_{alternative}_cuda")
                or any(not isinstance(units.get(n), PackedConvBNNeuron)
                       or not _eligible_add(units[n]) for n in layers)):
            raise ValueError(f"invalid {alternative} layers")
    choice = (row["memory"], row["add"])
    shape = tuple(report["shape"])
    if (len(shape) != 5 or min(shape) < 1 or shape[2] != net.in_channels
            or choice not in _candidates(net) or report["precision"] not in (
                "torch.float32", "torch.float16", "torch.bfloat16")):
        raise ValueError("invalid shape, precision or schedule choice")
    route = (choice[0], tuple(layers), alternative) if layers else choice
    net._plans[(shape, str(device), report["precision"])] = route
    net._active_schedule = None
    return net


@torch.enable_grad()
def calibrate(net, sample, memory_budget_bytes=None, repeats=3, *, guard_samples=(), numeric_policy="exact"):
    """Time complete forward plus parameter VJP with one fixed input.

    Call in training mode outside capture, under the desired autocast context.
    The budget refers to incremental PyTorch peak allocations for one step.
    Calibration itself needs headroom for a model copy and candidate trials.
    It resets the CUDA allocator's peak counters, never updates training BN
    statistics or .grad fields, and stores only the chosen policy in the model.
    On aligned ADD networks, time both packed routes on real internal spikes.
    Exclude switches that change firing decisions on the timing sample or
    additional same-shape guard_samples. These checks retain packed traces
    for each sample. Layer timings cover all samples and guard the highest
    overlap. Full-step timing still uses only the first batch.
    Under the default policy only tile sizes may change. Opting into
    guarded counted aggregation permits rounding changes on future batches.
    """
    if (not net.training or torch.is_inference_mode_enabled() or
            not use_cuda(net.stem.conv.weight, net.stem.conv.backend)):
        raise RuntimeError("calibration needs a training-mode CUDA network outside inference_mode")
    if numeric_policy not in ("exact", "guarded"):
        raise ValueError("numeric_policy must be exact or guarded")
    exact = numeric_policy == "exact"
    alternative = "ordered" if exact else "counted"
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be positive")
    if memory_budget_bytes is not None and (type(memory_budget_bytes) is not int or
                                           memory_budget_bytes < 0):
        raise ValueError("memory_budget_bytes must be a nonnegative integer")
    x = sample if isinstance(sample, PackedSpikes) else PackedSpikes.from_bool(sample)
    if (len(x.shape) != 5 or x.shape[2] != net.in_channels or min(x.shape) < 1
            or x.device != net.stem.conv.weight.device):
        raise ValueError("expected nonempty [T,N,C,H,W] spikes on the model GPU")
    x = x.detach()
    guards = []
    for item in guard_samples:
        item = item if isinstance(item, PackedSpikes) else PackedSpikes.from_bool(item)
        if item.shape != x.shape or item.device != x.device:
            raise ValueError("guard samples must match the shape and device of the timing sample")
        guards.append(item.detach())
    if guards and (net.sew != "ADD" or net.add_backend != "auto"):
        raise ValueError("guard samples require automatic ADD calibration")
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("calibrate outside CUDA Graph capture")
        # Each candidate builds an independent graph, even when the caller
        # keeps one autocast context open throughout calibration.
        with torch.random.fork_rng(devices=[x.device.index]), torch.autocast(
                "cuda", enabled=torch.is_autocast_enabled(), cache_enabled=False):
            probe = copy.deepcopy(net)
            clear_schedule(probe)
            # Freeze automatic reconfiguration on this private copy. Explicit
            # trials below still select different per-block policies.
            probe.memory_efficient = True
            probe._active_schedule = None
            params = tuple(p for p in probe.parameters() if p.requires_grad)
            if not params:
                raise ValueError("calibration requires trainable parameters")
            counts = torch.tensor([bin(i).count("1") for i in range(256)],
                                  device=x.device, dtype=torch.uint8)
            try:
                profiles = _profile_examples(probe, x, guards, counts, alternative, verify=exact)
            except torch.cuda.OutOfMemoryError:
                # Profiling holds references to several layer inputs. A
                # normal replay plan may still fit without this extra work.
                profiles = {}
            selected = tuple(name for name, row in profiles.items() if row["use_alternative"])
            candidates = _candidates(net)
            if exact and net.add_backend == "auto":
                # Separate GEMMs and coincident count FMAs have a different
                # reduction order, even when one calibration batch agrees.
                candidates = [(m, a) for m, a in candidates if a == "auto"]
            if selected:
                candidates += [(m, selected) for m, a in candidates if a == "auto"]
            timings, peaks, seen = {}, {}, set()
            for choice in candidates:
                _configure(probe, x.shape, *choice, alternative=alternative)
                layout = tuple(m.memory_efficient for m in probe.modules()
                               if isinstance(m, PackedConvBNNeuron))
                if (layout, choice[1]) in seen:
                    continue
                seen.add((layout, choice[1]))
                timings[choice] = []

            def step(sample=x):
                y = probe(sample)
                loss = y.float().square().mean()
                with torch.autocast("cuda", enabled=False):
                    torch.autograd.grad(loss, params)

            order, rejected, changes = [], [], []
            references = {}
            check_steps = [step] + [partial(step, item) for item in guards]
            guard_add = bool(profiles or guards)
            rng = random.Random(901)
            for key in list(timings):
                _configure(probe, x.shape, *key, alternative=alternative)
                try:
                    mode, add = key
                    if guard_add and add == "auto":
                        references[mode] = [(fn, _packed_trace(probe, fn)) for fn in check_steps]
                    elif guard_add:
                        if mode not in references:
                            rejected.append(dict(memory=mode, add=add, reason="no firing baseline"))
                            del timings[key]
                            continue
                        if isinstance(add, tuple):
                            safe = _guard_routes(probe, x.shape, mode, add, references[mode],
                                                 changes, alternative)
                            if safe != add:
                                del timings[key]
                                if not safe:
                                    rejected.append(dict(memory=mode, add=add, reason="firing mismatch"))
                                    continue
                                key = (mode, safe)
                                timings[key] = []
                        elif any(_first_flip(trace, _packed_trace(probe, fn)) is not None
                                 for fn, trace in references[mode]):
                            rejected.append(dict(memory=mode, add=add, reason="firing mismatch"))
                            del timings[key]
                            continue
                    else:
                        step()
                    torch.cuda.synchronize()
                    start_memory = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    step()
                    torch.cuda.synchronize()
                except torch.cuda.OutOfMemoryError:
                    rejected.append(dict(memory=key[0], add=key[1], reason="out of memory"))
                    del timings[key]
                    continue
                order.append(key)
                peaks[key] = torch.cuda.max_memory_allocated() - start_memory
            references.clear()
            if not order:
                raise torch.cuda.OutOfMemoryError("no calibration candidate fit alongside model copy")
            for _ in range(repeats):
                rng.shuffle(order)
                for key in order:
                    _configure(probe, x.shape, *key, alternative=alternative)
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    step()
                    torch.cuda.synchronize()
                    timings[key].append((perf_counter_ns() - start) / 1000)
            rows = [dict(memory=key[0], add="auto" if isinstance(key[1], tuple) else key[1],
                         **{alternative + "_layers": list(key[1]) if isinstance(key[1], tuple) else []},
                         median_us=median(samples),
                         peak_bytes=peaks[key], samples_us=samples)
                    for key, samples in timings.items()]
            chosen, fits = _choose(rows, memory_budget_bytes)
            rate = counts[x._data.long()].sum().item() / math.prod(x.shape)
            report = dict(version=2 if exact else 1, numeric_policy=numeric_policy,
                          model=_signature(net), gpu=torch.cuda.get_device_name(x.device),
                          shape=list(x.shape), precision=_precision(), rate=rate,
                          budget_bytes=memory_budget_bytes, fits_budget=fits,
                          chosen=chosen, candidates=rows, rejected=rejected,
                          add_profiles=profiles, firing_guard=changes,
                          guard_batches=len(check_steps) if guard_add else 0)
    restore_schedule(net, report)
    return report
