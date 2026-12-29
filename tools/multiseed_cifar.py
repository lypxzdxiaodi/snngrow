# SPDX-License-Identifier: Apache-2.0
"""Run sequential pairs of exact CIFAR trainings and audit common evaluation inputs."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
import time

from . import paired_cifar
from .compare_cifar_runs import _read

DATASETS = ("cifar10", "cifar100")
BACKENDS = ("packed", "torch", "sj_torch", "sj_cupy")


def _summary(values):
    return dict(mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None)


def collect(root, seeds, validation_seed):
    """Reject incomplete, mixed-seed or unmatched trials before aggregation."""
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("expected unique training seeds")
    result = {}
    for name in DATASETS:
        runs, protocol = [], None
        for seed in seeds:
            trial = root / str(seed)
            path = trial / name
            report, rows = _read(trial, name)
            if (report["status"] != "complete" or not report["exact"]
                    or report["skipped_steps"] or report["optimizer_steps"] != 70400):
                raise ValueError(f"incomplete or non-exact trial {name}/{seed}")
            meta = json.loads((path / (name + "-test.json")).read_bytes())
            epoch_data = [json.loads(line) for line in
                          (path / name / "metrics.jsonl").read_bytes().splitlines()]
            if (len(epoch_data) != 100 or any(row["seed"] != seed or
                    row["validation_seed"] != validation_seed for row in [*epoch_data, meta])):
                raise ValueError("inconsistent validation or training seed")
            signature = (report["model"], meta["settings"], meta["dtype"], meta["encoding"],
                         meta["steps"], meta["batch_size"], meta["tf32"], meta["payload_sha256"],
                         [r["lr"] for r in rows])
            if not meta["payload_sha256"] or (protocol is not None and signature != protocol):
                raise ValueError(f"protocol or test payload mismatch for {name}")
            protocol = signature
            for backend, metrics in report["test"]["backends"].items():
                scores = meta["eval"][backend]
                for field in ("top5", "images_per_second", "peak_added_bytes"):
                    value = scores[field]
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("invalid test metric")
                    metrics[field] = value
            state = json.loads((path / "status.json").read_bytes())
            thermal = {k: state.get(k) for k in ("cooling_events", "max_temperature", "min_free_mib")}
            runs.append(dict(seed=seed, validation_seed=validation_seed, **report,
                             thermal=thermal,
                             graph_batches=sum(e["train"]["graph_batches"] for e in epoch_data),
                             captured_steps=sum(e["train"]["captured_optimizer_steps"]
                                                for e in epoch_data),
                             policies=sorted({e.get("graph_policy", "eager") for e in epoch_data}),
                             train_seconds=sum(e["train"]["seconds"] for e in epoch_data),
                             tail10=mean(r["top1"] for r in rows[-10:]),
                             series=[[e["epoch"], e["train"]["loss"], e["eval"]["top1"],
                                      e["eval"]["loss"]] for e in epoch_data]))
        summary = {k: _summary([r[k] for r in runs]) for k in ("best_top1", "tail10")}
        summary["test"] = {
            b: {k: _summary([r["test"]["backends"][b][k] for r in runs])
                for k in ("top1", "agreement_vs_torch_pct", "images_per_second", "peak_added_bytes")}
            for b in BACKENDS}
        result[name] = dict(runs=runs, summary=summary)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--device", type=int)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--validation-seed", type=int, default=2026)
    p.add_argument("--graph-policy", choices=("auto", "eager", "sgd", "graph"), default="auto")
    p.add_argument("--hours", type=int, default=24)
    p.add_argument("--run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)
    if (len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= i < 2**32 for i in [*args.seeds, args.validation_seed])):
        p.error("expected at least two distinct uint32 seeds and a uint32 validation seed")
    if not 1 <= args.hours <= 72:
        p.error("invalid time limit")
    root = args.runs.resolve()
    if args.report_only:
        if args.run:
            p.error("cannot run with --report-only")
        print(json.dumps(collect(root, args.seeds, args.validation_seed), allow_nan=False))
        return 0
    if (args.device is None or args.device < 0 or args.data is None or
            not all((args.data / x).is_dir() for x in ("cifar-10-batches-py", "cifar-100-python"))):
        p.error("supply a physical GPU index and a data directory containing both CIFAR datasets")
    if root.exists():
        p.error("choose a new output directory")
    if not args.run:
        print(paired_cifar.guard.snapshot([args.device])[0])
        return 0
    root.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.hours * 3600
    for i, seed in enumerate(args.seeds):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (root / "STOP").exists():
            return 1
        rc = paired_cifar.supervise(root / str(seed), args.data.resolve(), args.device,
                                    remaining / 3600, fresh=True, seed=seed,
                                    validation_seed=args.validation_seed,
                                    graph_policy=args.graph_policy)
        if rc:
            return rc
        report = collect(root, args.seeds[:i + 1], args.validation_seed)
        partial = root / "summary.tmp"
        partial.write_text(json.dumps(report, allow_nan=False) + "\n")
        partial.replace(root / "summary.json")
        print(json.dumps(dict(completed=args.seeds[:i + 1])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
