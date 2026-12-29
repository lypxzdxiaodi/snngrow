# SPDX-License-Identifier: Apache-2.0
"""Offline and online execution selection for matched, paced FP32 CIFAR benchmarks."""
from hashlib import sha256
import math
import random
from statistics import median
from typing import NamedTuple, Optional

from .registry import _BUILTINS


_POLICIES = ("saved", "replay", "graph_sgd")
_CHOICES = {
    "dataset": ("cifar10", "cifar100"), "model": _BUILTINS, "dtype": ("FP32",),
    "cifar_loader": ("batch", "torchvision"), "encoding": ("rate", "latency"),
    "bn_mode": ("torch", "fused", "stats"),
    "add_backend": ("auto", "counted", "ordered", "separate", "fused"),
}
# Reports before P12.9 have a checkpoint hash but not these model/split fields.
_ARCH = ("profile", "neuron", "cnf", "val_size")
_COUNTS = ("batch", "steps", "epochs")
_INDICES = ("source_epoch", "device_index", "workers", "seed", "validation_seed",
            "train_batches", "eval_batches")
_STRINGS = ("gpu", "torch", "cupy", "protocol")
_SETTINGS = (*_CHOICES, *_COUNTS, *_INDICES, *_STRINGS, "duty", "lr", "momentum",
             "weight_decay", "limited", "tf32", "source_sha256")


def _positive(x, zero=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (not zero and not x):
        raise ValueError("expected a finite measurement in range")
    return x


def _count(n, minimum=1):
    if type(n) is not int or n < minimum:
        raise ValueError("invalid integer counter")
    return n


def _fingerprint(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("missing or invalid workload digest")
    return value


def _settings(report):
    config = {k: report[k] for k in _SETTINGS}
    _fingerprint(config["source_sha256"])
    config["async_prefetch"] = report.get("async_prefetch", False)
    if type(config["async_prefetch"]) is not bool:
        raise ValueError("invalid async_prefetch")
    for key, values in _CHOICES.items():
        if config[key] not in values:
            raise ValueError(f"invalid benchmark setting {key}")
    for key in _COUNTS:
        _count(config[key])
    for key in _INDICES:
        _count(config[key], 0)
    _positive(config["lr"])
    _positive(config["momentum"], zero=True)
    _positive(config["weight_decay"], zero=True)
    if (not .1 <= _positive(config["duty"]) <= .75
            or config["tf32"] is not False
            or config["limited"] is not bool(config["train_batches"] or config["eval_batches"])
            or max(config["seed"], config["validation_seed"]) >= 2**32
            or any(not isinstance(config[k], str) or not config[k].strip() for k in _STRINGS)):
        raise ValueError("invalid benchmark configuration")
    # Legacy reports do not identify the actual batch implementation.
    # Keep the field absent so they never pool with explicit measurements.
    if "collation" in report:
        mode = report["collation"]
        if (mode not in ("native_pinned", "numpy", "torchvision")
                or (mode == "torchvision") != (config["cifar_loader"] == "torchvision")
                or (mode == "native_pinned" and config["workers"])):
            raise ValueError("inconsistent benchmark collation, loader or workers")
        config["collation"] = mode
    if any(k in report for k in _ARCH):
        config.update({k: report[k] for k in _ARCH})
        if (config["profile"] != "full" or config["neuron"] not in ("if", "plif")
                or config["cnf"] not in ("ADD", "AND", "IAND", "OR")
                or _count(config["val_size"]) >= 50000):
            raise ValueError("invalid benchmark architecture or split")
    return config


def _phase(config, row, train):
    batch = config["batch"]
    limit = config["train_batches" if train else "eval_batches"]
    n = _count(row["batches"])
    samples = _count(row["samples"])
    if "val_size" in config:
        size = 50000 - config["val_size"] if train else config["val_size"]
        if samples != min(size, limit * batch or size):
            raise ValueError("sample count disagrees with measured split or batch limit")
    if ((limit and n > limit) or _count(row["updates"], 0) != (n if train else 0)
            or (train and samples != batch * n)
            or not batch * (n - 1) < samples <= batch * n
            or _positive(row["active_seconds"]) > _positive(row["seconds"])
            or _positive(row["top1"], zero=True) > 100
            or _positive(row["peak_allocated_MiB"]) > _positive(row["peak_reserved_MiB"])):
        raise ValueError("invalid phase measurements or incomplete training batch")
    _positive(row["loss"], zero=True)
    _positive(row["energy_J"])
    return n, samples, _fingerprint(row["input_sha256"])


def _sample(config, name, rows, steps, validations):
    if not isinstance(rows, list) or len(rows) != config["epochs"]:
        raise ValueError("incomplete epoch sequence")
    graph = name == "graph_sgd"
    signature, timings = [], []
    joules = active = wall = peak = updates = 0
    for i, epoch in enumerate(rows):
        tr, val = epoch["train"], epoch["validation"]
        signature.append((_phase(config, tr, True), _phase(config, val, False)))
        if graph:
            _positive(tr["step_ms"])
            if "backward_ms" in tr or "update_ms" in tr:
                raise ValueError("graph replay must report one composite training time")
        else:
            _positive(tr["backward_ms"])
            _positive(tr["update_ms"])
        n = tr["updates"]
        if ((graph and (_count(tr["graph_updates"]) != n or _count(tr["eager_updates"], 0)))
                or (not graph and ("graph_updates" in tr or "eager_updates" in tr or "step_ms" in tr))
                or ("graph_setup" in tr) != (graph and i == 0)
                or not math.isclose(epoch["total_J"], tr["energy_J"] + val["energy_J"])):
            raise ValueError("invalid policy counters or epoch energy")
        timings.append((tr["seconds"], tr["active_seconds"], tr["energy_J"]))
        updates += n
        peak = max(peak, tr["peak_reserved_MiB"])
        joules += tr["energy_J"]
        active += tr["active_seconds"]
        wall += tr["seconds"]
    setup = rows[0]["train"].get("graph_setup")
    setup_time = _positive(setup["seconds"]) if graph else 0
    setup_j = _positive(setup["energy_J"]) if graph else 0
    capture = _positive(setup["peak_reserved_MiB"]) if graph else 0
    # Preserve within-launch covariance. Project one startup and repeated
    # validation windows before taking medians or enforcing worst-run caps.
    def project(train, startup, metric):
        total = train * steps / updates + startup
        if validations:
            total += sum(e["validation"][metric] for e in rows) * validations / len(rows)
        return _positive(total)

    val_peak = max(e["validation"]["peak_reserved_MiB"] for e in rows) if validations else 0
    estimates = (project(joules, setup_j, "energy_J"),
                 project(active, setup_time, "active_seconds"),
                 project(wall, setup_time, "seconds"), peak, capture, val_peak)
    load = None
    if all("load_ms" in e["train"] for e in rows):
        times = [_positive(e["train"]["load_ms"], zero=True) for e in rows]
        if any(ms > 1000 * e["train"]["active_seconds"] for ms, e in zip(times, rows)):
            raise ValueError("train.load_ms exceeds the active training window")
        load = _positive(sum(times) / updates, zero=True)
    return signature, tuple(timings), estimates, load


class _Probe(NamedTuple):
    load_ms: Optional[float]
    tie: bytes
    estimate: tuple


def _measurements(reports, workload, steps, validations):
    if workload is not None and (not isinstance(workload, dict) or not workload
                                 or workload.keys() - set(_SETTINGS + _ARCH + ("collation", "async_prefetch"))):
        raise ValueError("match a nonempty subset of benchmark workload fields")
    samples = {k: [] for k in _POLICIES}
    seen = set()
    settings = reference = None
    for report in reports:
        config = _settings(report)
        if workload and any(k not in config or type(config[k]) is not type(v) or config[k] != v
                            for k, v in workload.items()):
            continue
        if settings is not None and config != settings:
            changed = sorted(k for k in config.keys() | settings.keys()
                             if config.get(k) != settings.get(k))
            raise ValueError(f"ambiguous workload, refine match on {changed}")
        settings = config
        results = report["results"]
        if not results or not isinstance(results, dict) or results.keys() - samples.keys():
            raise ValueError("provide only saved, replay and graph_sgd measurements")
        if "methods" in report and (not isinstance(report["methods"], list)
                or sorted(report["methods"]) != sorted(results)):
            raise ValueError("recorded methods do not match measurements")
        for name, rows in results.items():
            signature, timings, estimates, load = _sample(config, name, rows, steps, validations)
            if reference is not None and reference != signature:
                raise ValueError("unmatched input streams")
            reference = signature
            # Detect copied measurements even if the file or metadata changed.
            if (name, timings) in seen:
                raise ValueError(f"duplicate {name} measurement")
            seen.add((name, timings))
            tie = sha256(repr(timings).encode()).digest()
            samples[name].append(_Probe(load, tie, estimates))
    if settings is None:
        raise ValueError("no matching workload")
    samples = {k: v for k, v in samples.items() if v}
    if "saved" not in samples or len(samples) < 2 or any(len(v) < 2 for v in samples.values()):
        raise ValueError("need saved and at least one alternative with >=2 trials each")
    batches, size = reference[0][1][:2]
    window = None
    if all(val[:2] == (batches, size) for _, val in reference):
        window = dict(batches=batches, samples=size,
                      full_split=size == settings["val_size"] if "val_size" in settings else None)
    elif validations:
        raise ValueError("inconsistent validation window sizes")
    return settings, samples, window


class _NoCoverage(ValueError):
    pass


class _NoPolicy(ValueError):
    pass


def _load_window(samples, target, tolerance):
    # Match complete independent launches. Keep every in-window launch for
    # budget checks even when median comparisons need a smaller balanced set.
    if target is None and len({len(v) for v in samples.values()}) != 1:
        raise ValueError("need equal trial counts without a load target")
    windows, profiles = {}, {}
    for name, trials in samples.items():
        loads = [t.load_ms for t in trials if t.load_ms is not None]
        observed = [min(loads), max(loads)] if len(loads) == len(trials) else None
        if target is None:
            window = trials
        else:
            if observed is None:
                raise ValueError(f"{name} needs train.load_ms for every epoch")
            if not observed[0] <= target <= observed[1]:
                raise _NoCoverage(f"target load {target} ms outside {name} range {observed} ms")
            # Account for roundoff at a decimal boundary (e.g. 0.8 - 0.7).
            window = [t for t in trials if abs(t.load_ms - target) <= tolerance
                      or math.isclose(abs(t.load_ms - target), tolerance, rel_tol=1e-12)]
            # The digest breaks equal-distance ties independently of input file order.
            window.sort(key=lambda t: (abs(t.load_ms - target), t.tie))
            if (len(window) < 2 or not any(t.load_ms <= target for t in window)
                    or not any(t.load_ms >= target for t in window)):
                raise _NoCoverage(f"{name} needs >=2 trials spanning {target} ms "
                                 f"within the load window +/-{tolerance} ms")
        windows[name] = window
        profiles[name] = dict(trials=len(trials), observed_range_ms=observed, in_window=len(window))

    count = min(map(len, windows.values()))
    balanced, support = {}, {}
    for name, window in windows.items():
        nearest = window[:count]
        if target is not None:
            # Retain a bracketing pair even when every nearest point lies
            # on one side. Exact target observations need no interpolation.
            if all(t.load_ms < target for t in nearest):
                nearest[-1] = next(t for t in window if t.load_ms >= target)
            elif all(t.load_ms > target for t in nearest):
                nearest[-1] = next(t for t in window if t.load_ms <= target)
        loads = [t.load_ms for t in nearest]
        complete = None not in loads
        profiles[name].update(matched_range_ms=[min(loads), max(loads)] if complete else None,
                              matched_median_ms=median(loads) if complete else None,
                              excluded=len(samples[name]) - count)
        balanced[name] = [t.estimate for t in nearest]
        support[name] = [t.estimate for t in window]
    ranges = [p["observed_range_ms"] for p in profiles.values()]
    common = None
    if all(ranges):
        low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
        if low <= high:
            common = [low, high]
    return balanced, support, count, dict(target_ms=target, tolerance_ms=tolerance,
                                          common_range_ms=common, policies=profiles)


def _choose(scores, slowdown):
    fastest = min(active for _, active in scores.values())
    close = [k for k, (_, active) in scores.items() if active <= fastest * (1 + slowdown)]
    return min(close, key=scores.get), close


def _stability(samples, eligible, slowdown, draws=256):
    # Resample whole launches, retaining time/energy covariance and observed
    # hard-budget exclusions. Use a local RNG so model training is unaffected.
    rng = random.Random(0)
    rows = {name: sorted(samples[name]) for name in eligible}
    wins = dict.fromkeys(eligible, 0)
    for _ in range(draws):
        scores = {}
        for name, trials in rows.items():
            sample = rng.choices(trials, k=len(trials))
            scores[name] = (median(t[0] for t in sample), median(t[1] for t in sample))
        best, _ = _choose(scores, slowdown)
        wins[best] += 1
    return dict(draws=draws, wins=wins, seed=0)


def _pareto(predictions, eligible):
    axes = ("energy_J", "active_seconds", "wall_seconds", "peak_mib")

    def dominates(a, b):
        return (all(a[k] <= b[k] for k in axes) and any(a[k] < b[k] for k in axes))

    return [k for k in eligible
            if not any(dominates(predictions[j], predictions[k]) for j in eligible)]


def plan_training_energy(reports, *, expected_steps, workload=None, max_slowdown=.03,
                         train_budget_mib=None, setup_budget_mib=None,
                         expected_validations=0, validation_budget_mib=None,
                         target_load_ms=None, load_tolerance_ms=None,
                         energy_budget_j=None, active_budget_s=None, wall_budget_s=None):
    """Choose packed SGD execution for one measured FP32 CIFAR workload.

    Match exact report fields, e.g. workload={"model": "sew_resnet18", "batch": 64}.
    Never interpolate. Supply independent reports from the same build, GPU and
    power settings, with >=2 trials each for saved and replay and/or graph_sgd.
    Reports must agree on collation, including whether it was recorded.
    Compare full training batches only. Include one cold setup per projection.
    Gross board energy and wall time include pacing. Active time includes
    blocking input loads and excludes pacing.
    Each expected validation repeats the measured window, even for a partial
    split. Average epochs within each launch. Zero omits validation costs.
    Validation input signatures must match in either case.

    target_load_ms matches blocking data-loader time per training update.
    Provide one independent launch per trial. Every policy must span the
    target with >=2 observations in the inclusive window (default +/-10%).
    Compare equal counts nearest the target while retaining coverage.
    Absolute budgets and energy ranges include all trials within the window.
    No energy correction is applied. Validation and capture costs stay paired
    with their measured launch. Omit the target to use all reports with
    equal trial counts. The shortlist meets both budgets and max_slowdown.

    Absolute budgets use the largest observed projection per policy, not a
    guarantee for future runs. Memory is PyTorch reserved MiB. Among feasible
    policies near the best median active time, minimize median joules. Apply
    options to a Trainer configured for the same measured_workload.

    Among policies within absolute budgets, pareto minimizes median energy,
    active and wall times, and maximum reserved memory across charged phases.
    energy_overlap flags other feasible policies whose observed projection
    ranges intersect the winner's. Stability counts bootstrap selections
    conditional on the matched launches and hard budget decisions. Treat
    counts as sensitivity diagnostics, especially with few observations.
    """
    _count(expected_steps)
    if target_load_ms is not None:
        _positive(target_load_ms, zero=True)
        if load_tolerance_ms is None:
            load_tolerance_ms = .1 * target_load_ms
        _positive(load_tolerance_ms, zero=True)
    elif load_tolerance_ms is not None:
        raise ValueError("load_tolerance_ms requires target_load_ms")
    _positive(max_slowdown, zero=True)
    limits = _limits(expected_validations, train_budget_mib, setup_budget_mib,
                     validation_budget_mib, energy_budget_j, active_budget_s, wall_budget_s)
    settings, raw, window = _calibrate(reports, workload, expected_steps, expected_validations)
    return _score(settings, raw, window, expected_steps, expected_validations, max_slowdown,
                  limits, target_load_ms, load_tolerance_ms, bootstrap=True)


def _limits(expected_validations, train_budget_mib=None, setup_budget_mib=None,
            validation_budget_mib=None, energy_budget_j=None, active_budget_s=None,
            wall_budget_s=None):
    _count(expected_validations, 0)
    if not expected_validations and validation_budget_mib is not None:
        raise ValueError("validation budget requires a positive expected_validations")
    limits = dict(energy_J=energy_budget_j, active_seconds=active_budget_s,
                  wall_seconds=wall_budget_s, train_mib=train_budget_mib, setup_mib=setup_budget_mib,
                  validation_mib=validation_budget_mib)
    for budget in limits.values():
        if budget is not None:
            _positive(budget)
    return limits


def _calibrate(reports, workload, expected_steps, expected_validations):
    try:
        return _measurements(reports, workload, expected_steps, expected_validations)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"incomplete or invalid benchmark reports: {exc}") from exc


def _options(policy, settings):
    graph = policy == "graph_sgd"
    options = dict(graph_policy="sgd" if graph else "eager", compact_pool=graph,
                   memory_efficient=policy == "replay", cifar_loader=settings["cifar_loader"])
    if settings["async_prefetch"]:
        options["async_prefetch"] = True
    return options


def _score(settings, raw, window, expected_steps, expected_validations, max_slowdown,
           limits, target, tolerance, *, bootstrap):
    samples, support, count, load = _load_window(raw, target, tolerance)
    predictions, eligible = {}, []
    for name, rows in samples.items():
        energy, active, wall, train, setup, validation = zip(*support[name])
        balanced_energy, balanced_active, balanced_wall, *_ = zip(*rows)
        maxima = dict(energy_J=max(energy), active_seconds=max(active), wall_seconds=max(wall),
                      train_mib=max(train), setup_mib=max(setup), validation_mib=max(validation))
        exceeded = [k for k, v in limits.items() if v is not None and maxima[k] > v]
        predictions[name] = dict(energy_J=median(balanced_energy),
                                 active_seconds=median(balanced_active),
                                 wall_seconds=median(balanced_wall), range_J=[min(energy), max(energy)],
                                 train_mib=max(train), setup_mib=max(setup),
                                 validation_mib=max(validation),
                                 peak_mib=max(max(train), max(setup), max(validation)),
                                 maxima=maxima, exceeded=exceeded)
        if not exceeded:
            eligible.append(name)
    if not eligible:
        violations = {k: p["exceeded"] for k, p in predictions.items()}
        raise _NoPolicy(f"no measured policy fits budgets: {violations}")
    scores = {k: (predictions[k]["energy_J"], predictions[k]["active_seconds"]) for k in eligible}
    best, shortlist = _choose(scores, max_slowdown)
    low, high = predictions[best]["range_J"]
    overlap = [k for k in eligible if k != best and predictions[k]["range_J"][0] <= high
               and predictions[k]["range_J"][1] >= low]
    return dict(chosen=best, trials=count, expected_steps=expected_steps, candidates=predictions,
                expected_validations=expected_validations, validation_window=window,
                pareto=_pareto(predictions, eligible), energy_overlap=overlap,
                load=load, shortlist=shortlist,
                stability=_stability(samples, eligible, max_slowdown) if bootstrap else None,
                measured_workload=settings, max_slowdown=max_slowdown, budgets=limits,
                options=_options(best, settings))


class OnlineEnergyScheduler:
    """Recommend Trainer options at boundaries between independent training runs.

    Calibrate once with the same reports and projection arguments as
    plan_training_energy (no target_load_ms). Pass actual, non-overlapping
    training windows to observe. Sum blocking loads in milliseconds, including
    only completed updates. Use a window representative of the probes.

    Recommendations price one cold start per run including graph setup.
    Callers start the next Trainer themselves and report the actual current
    policy on every observation. This does not switch a live optimizer, reuse
    graph pools, or model teardown costs. No bootstrap runs on this path.
    """

    def __init__(self, reports, *, expected_steps, workload=None, expected_validations=0,
                 load_tolerance_ms=None, max_slowdown=.03, confirmations=2, min_saving=.03,
                 **budgets):
        self._confirmations = _count(confirmations)
        if _positive(min_saving, zero=True) > 1:
            raise ValueError("min_saving must be a fraction in [0, 1]")
        self._saving = min_saving
        self._tolerance = (None if load_tolerance_ms is None
                           else _positive(load_tolerance_ms, zero=True))
        self._slowdown = _positive(max_slowdown, zero=True)
        self._limits = _limits(expected_validations, **budgets)
        self._steps = _count(expected_steps)
        self._validations = expected_validations
        self._settings, self._raw, self._window = _calibrate(
            reports, workload, expected_steps, expected_validations)
        if any(t.load_ms is None for trials in self._raw.values() for t in trials):
            raise ValueError("need train.load_ms for every epoch")
        self._pending = None
        self._count = 0

    @property
    def common_range_ms(self):
        """Outer support shared by all policies. Local gaps may remain."""
        ranges = [[t.load_ms for t in trials] for trials in self._raw.values()]
        lo, hi = max(map(min, ranges)), min(map(max, ranges))
        return [lo, hi] if lo <= hi else None

    def observe(self, *, current, load_ms, updates, **budgets):
        """Return a decision for one observation and optional tighter budgets.

        A cold start, hard budget violation, or speed violation skips hysteresis.
        Otherwise require consecutive votes and a minimum fractional energy
        saving. Pass current=None for a cold start. Unsupported loads and
        infeasible budgets reset votes and return chosen=None, options=None.
        Per-observation limits expire immediately and cannot relax global caps.
        """
        if current is not None and current not in self._raw:
            raise ValueError("current must identify a calibrated policy or be None")
        target = _positive(load_ms, zero=True) / _count(updates)
        radius = .1 * target if self._tolerance is None else self._tolerance
        limits = _limits(self._validations, **budgets)
        for key, cap in self._limits.items():
            if cap is not None:
                limits[key] = cap if limits[key] is None else min(cap, limits[key])
        event = dict(current=current, target_load_ms=target, load_tolerance_ms=radius,
                     budgets=limits, chosen=None, options=None, votes=0, preferred=None)
        try:
            plan = _score(self._settings, self._raw, self._window, self._steps, self._validations,
                          self._slowdown, limits, target, radius, bootstrap=False)
        except (_NoCoverage, _NoPolicy) as error:
            self._pending, self._count = None, 0
            return dict(event, reason="unmatched_load" if isinstance(error, _NoCoverage)
                        else "over_budget", detail=str(error))

        best, rows = plan["chosen"], plan["candidates"]
        event.update(preferred=best, trials=plan["trials"], shortlist=plan["shortlist"],
                     preferred_J=rows[best]["energy_J"])
        choice = best
        if current is None:
            reason = "initial"
        elif rows[current]["exceeded"]:
            reason = "budget"
        elif current not in plan["shortlist"]:
            reason = "slowdown"
        elif best == current:
            reason = "keep"
        elif rows[best]["energy_J"] > (1 - self._saving) * rows[current]["energy_J"]:
            reason, choice = "margin", current
        else:
            pair = (current, best)
            self._count = self._count + 1 if self._pending == pair else 1
            self._pending = pair
            event["votes"] = self._count
            if self._count < self._confirmations:
                reason, choice = "pending", current
            else:
                reason = "switch"
        if reason != "pending":
            self._pending, self._count = None, 0
        return dict(event, reason=reason, chosen=choice, projected_J=rows[choice]["energy_J"],
                    options=_options(choice, self._settings))
