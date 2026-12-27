# SPDX-License-Identifier: Apache-2.0
"""Offline execution selection for matched, paced FP32 CIFAR benchmarks."""
import math
from statistics import median


def _positive(x, zero=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (not zero and not x):
        raise ValueError("expected a finite measurement in range")
    return x


def _fingerprint(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("missing or invalid workload digest")
    return value


def _sample(report, name, steps):
    rows = report["results"][name]
    if (not rows or len(rows) != report["epochs"] or report["dtype"] != "FP32"
            or report["cifar_loader"] not in ("batch", "torchvision")
            or type(report["batch"]) is not int or report["batch"] < 1):
        raise ValueError("expected complete FP32 benchmark reports")
    graph = name == "graph_sgd"
    signature = []
    joules = active = peak = updates = 0
    for i, epoch in enumerate(rows):
        tr = epoch["train"]
        n = tr["updates"]
        if (not math.isfinite(tr["loss"]) or not 0 <= tr["top1"] <= 100
                or type(n) is not int or n <= 0 or n != tr["batches"]
                or tr["samples"] != report["batch"] * n
                or tr["active_seconds"] > _positive(tr["seconds"])
                or (graph and (tr["graph_updates"] != n or tr["eager_updates"]))
                or (not graph and tr.get("graph_updates"))
                or ("graph_setup" in tr) != (graph and i == 0)):
            raise ValueError("requires full training batches and matching update counters")
        signature.append((n, _fingerprint(tr["input_sha256"])))
        updates += n
        peak = max(peak, _positive(tr["peak_reserved_MiB"]))
        joules += _positive(tr["energy_J"])
        active += _positive(tr["active_seconds"])
    setup = rows[0]["train"].get("graph_setup")
    setup_time = _positive(setup["seconds"]) if graph else 0
    setup_j = _positive(setup["energy_J"]) if graph else 0
    capture = _positive(setup["peak_reserved_MiB"]) if graph else 0
    # Compute the total per run before reducing, so energy and startup
    # from different launches cannot be combined into a synthetic sample.
    return (signature, (joules * steps / updates + setup_j,
                        active * steps / updates + setup_time, peak, capture))


def plan_training_energy(reports, *, expected_steps, max_slowdown=.03,
                         train_budget_mib=None, setup_budget_mib=None):
    """Choose packed SGD execution from repeated benchmark_training_energy reports.

    Pass at least two matched independent measurements of both saved and
    graph_sgd. Use the same build, checkpoint, physical GPU and power settings.
    Only full-batch FP32 steps are modeled. Energy includes duty-cycle waits,
    active time excludes them, and each projection pays for one cold setup.
    Budgets constrain measured PyTorch reservations, not total device memory.
    Apply the returned options to Trainer with the same model and workload.
    """
    if type(expected_steps) is not int or expected_steps <= 0:
        raise ValueError("expected_steps must be a positive integer")
    _positive(max_slowdown, zero=True)
    for budget in (train_budget_mib, setup_budget_mib):
        if budget is not None:
            _positive(budget)
    samples = {"saved": [], "graph_sgd": []}
    reference = None
    for report in reports:
        if not report.get("source_sha256") or not report.get("cifar_loader"):
            raise ValueError("requires a new report with checkpoint digest and CIFAR loader")
        if not report["results"] or not report["results"].keys() <= samples.keys():
            raise ValueError("provide only saved and graph_sgd measurements")
        settings = {k: report[k] for k in (
            "dataset", "model", "source_epoch", "device_index", "duty", "epochs",
            "train_batches", "eval_batches", "lr", "seed", "validation_seed",
            "batch", "steps", "bn_mode", "add_backend", "momentum", "weight_decay",
            "encoding", "gpu", "torch", "dtype", "tf32", "cifar_loader", "workers", "protocol")}
        settings["source_sha256"] = _fingerprint(report.get("source_sha256"))
        for name in report["results"]:
            signature, row = _sample(report, name, expected_steps)
            key = settings, signature
            if reference is not None and reference != key:
                raise ValueError("unmatched workload, pacing or input stream")
            reference = key
            samples[name].append(row)
    count = len(samples["saved"])
    if count < 2 or len(samples["graph_sgd"]) != count:
        raise ValueError("need equally many trials per policy, at least two each")

    predictions = {}
    for name, rows in samples.items():
        energy, seconds, train, setup = zip(*rows)
        predictions[name] = dict(energy_J=median(energy), active_seconds=median(seconds),
                                 range_J=[min(energy), max(energy)], train_mib=max(train),
                                 setup_mib=max(setup))
    eligible = [k for k, v in predictions.items()
                if (train_budget_mib is None or v["train_mib"] <= train_budget_mib)
                and (setup_budget_mib is None or v["setup_mib"] <= setup_budget_mib)]
    if not eligible:
        raise ValueError("no measured policy fits both reservation budgets")
    fastest = min(predictions[k]["active_seconds"] for k in eligible)
    close = [k for k in eligible if predictions[k]["active_seconds"] <= fastest * (1 + max_slowdown)]
    best = min(close, key=lambda k: (predictions[k]["energy_J"], predictions[k]["active_seconds"]))
    graph = best == "graph_sgd"
    return dict(chosen=best, trials=count, expected_steps=expected_steps, candidates=predictions,
                measured_workload=settings, max_slowdown=max_slowdown,
                options=dict(graph_policy="sgd" if graph else "eager", compact_pool=graph,
                             memory_efficient=False, cifar_loader=settings["cifar_loader"]))
