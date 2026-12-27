# SPDX-License-Identifier: Apache-2.0
"""Opt-in one-batch calibration of packed classification training on CUDA."""
import copy
import gc
import math
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import cross_entropy

from .resnet import PackedResNet
from .training_graph import (PackedTrainingGraph, _check_batch, _ClassifierAdapter,
                             _pool_key, _profile_id)


_POLICIES = ("eager", "graph", "sgd")
_WARMUPS = 2
_TIMED_STEPS = 5


def _probe_limit():
    # Trainer heuristic for *cold* probes only. Avoid spending at least
    # half the requested update count just warming and timing candidates.
    # This counts work, not wall time. It even ignores the extra captures.
    return 2 * len(_POLICIES) * (_WARMUPS + _TIMED_STEPS)


def _payback(report, selection_us, capture_us):
    """Project step savings against eager, charging this invocation's overhead.

    Once probes finish they are a sunk cost shared by all remaining choices.
    Ranking still uses only the future rebuild. Report the wider cost here
    so a measured replay gain cannot disguise an unprofitable short run.
    """
    row = report["chosen"]
    gain = 0. if row["policy"] == "eager" else row.get("gain_us")
    cost = selection_us + capture_us
    report.update(selection_us=selection_us, live_capture_us=capture_us,
                  total_break_even_steps=math.ceil(cost / gain) if gain and gain > 0 else None,
                  projected_savings_us=(gain * report["expected_steps"] - cost
                                        if gain is not None else None))


def _rebuild_us(row):
    """Estimate one more capture, not a second cold compact-pool search."""
    total = row["setup_us"]
    plan, stats = row.get("pool_plan"), row.get("reuse_stats")
    if not isinstance(plan, dict) or not isinstance(stats, dict):
        return total
    # A legacy report or a missing size hint cannot claim the saving.
    # Capture itself also checks the fingerprint and local allocation bounds.
    extra = stats.get("pool_search_us")
    seed, baseline = plan.get("seed_bytes"), plan.get("baseline_bytes")
    if (type(extra) not in (int, float) or not 0 < extra < total
            or type(seed) is not int or type(baseline) is not int or not 0 <= seed <= baseline
            or not isinstance(plan.get("profile"), str) or len(plan["profile"]) != 64
            or stats.get("pool_seed_bytes") != seed):
        return total
    try:
        sizes = dict(stats["pool_trials"])
        if sizes[0] == baseline and sizes[seed] == min(sizes.values()):
            return total - extra
    except (KeyError, TypeError, ValueError):
        pass
    return total


def _compare_eager(rows, expected_steps):
    """Estimate graph payback against the same rounds of eager SGD."""
    eager = next((r for r in rows if r["policy"] == "eager"), None)
    if eager is None:
        return
    for row in rows:
        if row is eager:
            continue
        paired = row["timing_group"] == eager["timing_group"]
        gain = eager["median_us"] - row["median_us"]
        spread = row["mad_us"] + eager["mad_us"]
        if paired:
            deltas = [a - b for a, b in zip(eager["samples_us"], row["samples_us"])]
            center = median(deltas)
            spread = median(abs(d - center) for d in deltas)
            # One anomalous round should not make an otherwise slower
            # candidate look profitable under either timing summary.
            gain = min(gain, center)
        # A heuristic margin for noisy GPU scheduling, not a confidence bound.
        margin = spread / math.sqrt(len(row["samples_us"]))
        setup = row.get("rebuild_us", row["setup_us"])
        net = gain - setup / expected_steps
        row.update(paired_eager=paired, gain_us=gain, gain_after_setup_us=net, noise_margin_us=margin,
                   break_even_steps=math.ceil(setup / gain) if gain > 0 else None,
                   reliable_gain=net > margin)


def _select(rows, budget):
    if not rows:
        raise RuntimeError("no training policy could be measured")
    feasible = [r for r in rows if budget is None or r["peak_bytes"] <= budget]
    if not feasible:
        return min(rows, key=lambda r: (r["peak_bytes"], r["estimated_step_us"])), False
    if any(r["policy"] == "eager" for r in feasible):
        feasible = [r for r in feasible if r.get("reliable_gain", True)]
    best = min(r["estimated_step_us"] for r in feasible)
    near = [r for r in feasible if r["estimated_step_us"] <= 1.02 * best]
    return min(near, key=lambda r: (r["peak_bytes"], r["estimated_step_us"])), True


def _execution_key(model, optimizer, x, amp_dtype, compact_pool):
    # LR changes at every epoch, but the ordinary scalar LR does not change
    # memory layout or kernel selection. Bind parameter groups by position.
    indices = {id(p): i for i, p in enumerate(model.parameters())}
    groups = []
    for group in optimizer.param_groups:
        if type(group["lr"]) not in (int, float):
            return None
        ids = tuple(indices.get(id(p)) for p in group["params"])
        if None in ids:
            return None
        opts = tuple((k, group.get(k)) for k in (
            "momentum", "weight_decay", "foreach", "dampening", "nesterov",
            "maximize", "differentiable", "fused"))
        groups.append((ids, opts))
    limit = torch.cuda.memory_stats(x.device).get("max_split_size")
    key = _pool_key(model, x.shape, amp_dtype, tuple(groups), limit)
    route = None if isinstance(model, _ClassifierAdapter) else model._plans.get(
        (x.shape, str(x.device), str(amp_dtype or torch.float32)))
    return _profile_id((key, compact_pool, route))


def _rescore(previous, key, expected_steps, repeats, budget):
    """Reuse complete, compatible timing samples. Always recompute the winner."""
    if (key is None or not isinstance(previous, dict) or previous.get("profile") != key
            or previous.get("budget_bytes") != budget or previous.get("rejected")
            or previous.get("version") != 1):
        return None
    try:
        rows = copy.deepcopy(previous["candidates"])
        groups = previous["timing_groups"]
        if (tuple(r["policy"] for r in rows) != _POLICIES
                or type(previous["repeats"]) is not int or previous["repeats"] < repeats
                or sorted(p for group in groups for p in group) != sorted(_POLICIES)):
            return None
        for r in rows:
            samples = r["samples_us"]
            setup = r["setup_us"]
            group = r["timing_group"]
            if (type(group) is not int or not 0 <= group < len(groups)
                    or len(samples) != previous["repeats"] or r["policy"] not in groups[group]
                    or type(r["peak_bytes"]) is not int or r["peak_bytes"] < 0
                    or type(setup) not in (int, float) or not math.isfinite(setup) or setup < 0
                    or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                           for t in samples)):
                return None
            mid = median(samples)
            r.pop("reliable_gain", None)
            rebuild = _rebuild_us(r)
            r.update(rebuild_us=rebuild, median_us=mid, mad_us=median(abs(t - mid) for t in samples),
                     estimated_step_us=mid + rebuild / expected_steps)
        _compare_eager(rows, expected_steps)
        chosen, fits = _select(rows, budget)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None
    result = dict(previous, expected_steps=expected_steps, candidates=rows,
                  chosen=chosen, fits_budget=fits, reused=True)
    # Training-only setup measurements belong to the previous invocation.
    for key in ("selection_us", "live_capture_us", "projected_savings_us", "total_break_even_steps"):
        result.pop(key, None)
    return result


def _reusable(previous, profile, expected_steps, repeats, budget):
    cached = _rescore(previous, profile, expected_steps, repeats, budget)
    # Re-score without binding any checkpoint pointers. Free memory on a
    # shared GPU can change even when the allocator and device match.
    if cached is not None and cached["chosen"]["peak_bytes"] <= torch.cuda.mem_get_info()[0]:
        return cached


def _reuse_or_defer(model, optimizer, x, dtype, compact_pool, previous, steps):
    """Use matching measurements even on short runs. Never profile a miss."""
    start = perf_counter_ns()
    if isinstance(previous, dict) and previous.get("profile"):
        with torch.cuda.device(x.device):
            profile = _execution_key(model, optimizer, x, dtype, compact_pool)
            cached = _reusable(previous, profile, steps, min(_TIMED_STEPS, max(2, steps)), None)
            if cached is not None:
                cached["calibration_us"] = (perf_counter_ns() - start) * .001
                return cached
    return dict(version=1, profile=None, reused=False, expected_steps=steps,
                budget_bytes=None, fits_budget=True, chosen=dict(policy="eager"),
                candidates=[], rejected=[], timing_groups=[], repeats=0,
                calibration_us=0., skipped="short_horizon", probe_limit=_probe_limit())


def _prepare(model, optimizer, x, y, policy, amp_dtype, compact_pool):
    # Copy jointly so the optimizer references the copied parameters and its
    # momentum reflects the checkpoint. No update is applied to the real model.
    net, opt = copy.deepcopy((model, optimizer))
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    alloc = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    runner = None
    setup_us = 0.
    if policy != "eager":
        start = perf_counter_ns()
        runner = PackedTrainingGraph(net, x, y, amp_dtype=amp_dtype, compact_pool=compact_pool,
                                     optimizer=opt if policy == "sgd" else None)
        torch.cuda.synchronize()
        setup_us = (perf_counter_ns() - start) * .001

    def step():
        if runner is None:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype):
                loss = cross_entropy(net(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite calibration loss")
            loss.backward()
            opt.step()
        else:
            loss, _ = runner(x, y)
            if not runner.captures_optimizer:
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite calibration loss")
                opt.step()

    for _ in range(_WARMUPS):
        step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - alloc
    peak_reserved = torch.cuda.max_memory_reserved() - reserved
    # Private-pool free blocks remain resident after capture. Charge them to
    # the budget, including setup, even if a replay allocates almost nothing.
    row = dict(policy=policy, samples_us=[], setup_us=setup_us,
               peak_allocated_bytes=peak, peak_reserved_bytes=peak_reserved,
               peak_bytes=max(peak, peak_reserved),
               pool_plan=runner.pool_plan if runner is not None else None,
               reuse_stats=runner.reuse_stats if runner is not None else {})
    return row, step


def _measure(probes, repeats, expected_steps, group):
    # Rotate the first policy every round. Preparations and both warmup
    # steps have finished before entering the synchronized timing loop.
    for i in range(repeats):
        first = i % len(probes)
        for row, step in probes[first:] + probes[:first]:
            start = perf_counter_ns()
            step()
            torch.cuda.synchronize()
            row["samples_us"].append((perf_counter_ns() - start) * .001)
    rows = []
    for row, _ in probes:
        times = row["samples_us"]
        mid = median(times)
        rebuild = _rebuild_us(row)
        row.update(timing_group=group, median_us=mid, rebuild_us=rebuild,
                   mad_us=median(abs(t - mid) for t in times),
                   estimated_step_us=mid + rebuild / expected_steps)
        rows.append(row)
    return rows


def _profile(model, optimizer, example, labels, amp_dtype, repeats, expected_steps,
             compact_pool, isolated):
    rows, rejected, groups, probes = [], [], [], []

    def flush():
        if probes:
            try:
                rows.extend(_measure(probes, repeats, expected_steps, len(groups)))
                groups.append([row["policy"] for row, _ in probes])
            except torch.cuda.OutOfMemoryError:
                if not isolated:
                    raise
                rejected.append(dict(policy=probes[0][0]["policy"],
                                     reason="out of memory timing an isolated probe"))
            probes.clear()
        gc.collect()
        torch.cuda.empty_cache()

    for policy in _POLICIES:
        if probes:
            # Budgeted and low-headroom probes run in isolation. A graph's
            # private pool cannot be reclaimed while its runner is alive.
            largest = max(r["peak_bytes"] for r, _ in probes)
            if isolated or torch.cuda.mem_get_info()[0] < max(512 << 20, 3 * largest):
                flush()
        try:
            probes.append(_prepare(model, optimizer, example, labels, policy,
                                   amp_dtype, compact_pool))
        except torch.cuda.OutOfMemoryError:
            if not isolated:
                raise
            rejected.append(dict(policy=policy, reason="out of memory on probe copy"))
        except (TypeError, ValueError) as error:
            if policy != "sgd":
                raise
            rejected.append(dict(policy=policy, reason=str(error)))
    flush()
    return rows, rejected, groups


@torch.enable_grad()
def calibrate_training_graph(model, optimizer, example, labels, *, amp_dtype=None,
                             expected_steps=1000, repeats=_TIMED_STEPS, memory_budget_bytes=None,
                             compact_pool=False, previous=None):
    """Estimate eager, graph and graph with SGD costs on independent copies.

    Run after choosing the activation-replay/ADD schedule. This synchronizes
    the device and resets allocator peak counters. The optional budget covers
    incremental allocated and reserved peaks above a copy of the model and
    optimizer. It is an estimate, not a CUDA memory limit. A caller must check
    fits_budget before applying the returned lowest-memory fallback.

    The incremental peaks cover setup and two full warmup steps. A budget
    requests isolated probes. With headroom, independent probe copies stay
    resident to time alternating updates. The selected graph must be rebuilt,
    so setup cost is amortized over the remaining full training steps.
    setup_us includes the full probe. rebuild_us estimates the next capture
    excluding any one-time pool size search. Supply the chosen candidate's
    pool_plan to PackedTrainingGraph when restoring from another process.
    Calling this function explicitly always probes on a cache miss. The
    Trainer can bypass cold probes for short runs. Its payback estimate
    also charges calibration and actual capture on the live model.
    Short runs use at most max(2, expected_steps) timed samples per policy.
    Pass a previous report to rescore matching measurements for a new
    horizon without profiling again. Omit it when GPU contention changes.
    """
    _check_batch(example, labels)
    device = example.device
    if (device.type != "cuda" or not isinstance(model, (PackedResNet, _ClassifierAdapter))
            or not all(m.training for m in model.modules()) or torch.is_inference_mode_enabled()
            or next(model.parameters()).device != device):
        raise ValueError("expected a training PackedResNet and inputs on one CUDA device")
    if type(optimizer) is not torch.optim.SGD:
        raise TypeError("expected torch.optim.SGD")
    if amp_dtype not in (None, torch.bfloat16):
        raise ValueError("expected FP32 or BF16")
    if any(type(v) is not int or v < 1 for v in (repeats, expected_steps)):
        raise ValueError("repeats and expected_steps must be positive integers")
    if memory_budget_bytes is not None and (type(memory_budget_bytes) is not int
                                            or memory_budget_bytes < 0):
        raise ValueError("memory_budget_bytes must be a nonnegative integer")
    repeats = min(repeats, max(2, expected_steps))
    start = perf_counter_ns()
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("calibrate outside CUDA capture")
        profile = _execution_key(model, optimizer, example, amp_dtype, compact_pool)
        cached = _reusable(previous, profile, expected_steps, repeats, memory_budget_bytes)
        if cached is not None:
            cached["calibration_us"] = (perf_counter_ns() - start) * .001
            return cached
        args = model, optimizer, example, labels, amp_dtype, repeats, expected_steps, compact_pool
        isolated = memory_budget_bytes is not None
        retry = False
        try:
            rows, rejected, groups = _profile(*args, isolated=isolated)
        except torch.cuda.OutOfMemoryError:
            if isolated:
                raise
            retry = True
        if retry:
            # Release the failed probe and its traceback before retrying.
            # Co-residency alone must not disqualify a viable strategy.
            gc.collect()
            torch.cuda.empty_cache()
            rows, rejected, groups = _profile(*args, isolated=True)
        if not rows and rejected:
            raise torch.cuda.OutOfMemoryError("no training probe fit alongside the live model")
        _compare_eager(rows, expected_steps)
        chosen, fits = _select(rows, memory_budget_bytes)
        return dict(version=1, profile=profile, reused=False,
                    gpu=torch.cuda.get_device_name(), shape=list(example.shape),
                    precision=str(amp_dtype or torch.float32), expected_steps=expected_steps,
                    budget_bytes=memory_budget_bytes, fits_budget=fits, chosen=chosen,
                    candidates=rows, rejected=rejected, timing_groups=groups, repeats=repeats,
                    retried_isolated=retry, calibration_us=(perf_counter_ns() - start) * .001)


class _ExecutionMonitor:
    """Epoch-boundary drift guard for already calibrated full-batch training.

    Collect two medians after the first update. CUDA events exclude loading,
    encoding, graph construction and evaluation. Read them only after the
    trainer's existing epoch metrics synchronization. A sustained slowdown
    can trigger one fresh calibration on copies per invocation. This cap
    bounds setup cost even if the GPU remains under external contention.
    """

    def __init__(self, expected_steps):
        self.remaining = expected_steps
        self.completed = 0
        self.events = []
        self.pending = False
        self.reprofiles = 0

    def start(self):
        self.completed += 1
        if self.reprofiles or not 2 <= self.completed <= 17:
            return None
        pair = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.events.append(pair)
        pair[0].record()
        return pair[1]

    def finish(self, report):
        samples = [a.elapsed_time(b) * 1000 for a, b in self.events]
        self.events.clear()
        return self._decide(report, samples)

    def _decide(self, report, samples):
        self.remaining = max(0, self.remaining - self.completed)
        self.completed = 0
        if len(samples) != 16 or self.reprofiles or self.pending:
            return
        chosen = report["chosen"]
        baseline = chosen["median_us"]
        observed = [median(samples[:8]), median(samples[8:])]
        drift = min(observed) - baseline
        # The excess runtime is an upper estimate of recoverable work.
        # Demand headroom for both the probe and a new capture. This is
        # intentionally a heuristic, not a promise of speedup.
        # A checkpoint rescore reports only cache lookup time. Include
        # the measured captures and repeated updates in that case.
        probes = sum(r["setup_us"] + (_WARMUPS + report["repeats"]) * r["median_us"]
                     for r in report["candidates"])
        cost = max(report["calibration_us"], probes) + max(r["setup_us"] for r in report["candidates"])
        self.pending = (drift > max(.25 * baseline, 4 * chosen["mad_us"])
                        and self.remaining >= 128 and self.remaining * drift > 2 * cost)
        return dict(policy=chosen["policy"], median_us=observed,
                    baseline_us=baseline, remaining_steps=self.remaining,
                    reprofile_next_epoch=self.pending)
