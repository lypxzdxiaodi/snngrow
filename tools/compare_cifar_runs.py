# SPDX-License-Identifier: Apache-2.0
"""Compare two 100-epoch CIFAR campaigns from JSON logs, without loading checkpoints.

Matched deltas are new minus baseline. Loss is training cross entropy, top1 is
validation accuracy in percentage points. Slopes use up to five recent epochs.
Equality of logged scores cannot establish parameter or prediction equality.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def _value(x, ceiling=math.inf):
    if type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= ceiling:
        raise ValueError("invalid CIFAR score")
    return x


def _test(path, name, model, best_epoch):
    data = json.loads(path.read_bytes())
    if (data["dataset"] != name or data["model"] != model or data["epoch"] != best_epoch
            or data["split"] != "test" or data["samples"] != 10000 or data["split_size"] != 10000
            or data.get("excluded_tail_samples", 0) or data["reference"] != "torch"):
        raise ValueError("expected complete test evaluation on best validation checkpoint")
    metrics = {}
    for backend in ("packed", "torch", "sj_torch", "sj_cupy"):
        if backend not in data["eval"]:
            raise ValueError(f"missing test backend {backend}")
        item = data["eval"][backend]
        metrics[backend] = dict(top1=_value(item["top1"], 100),
                                agreement_vs_torch_pct=_value(item["prediction_agreement_pct"], 100))
    return dict(epoch=best_epoch, payload_sha256=data["payload_sha256"], backends=metrics,
                cupy_eval_atgf_observed=data["eval"]["sj_cupy"].get("eval_atgf_observed"))


def _slope(values):
    if len(values) < 2:
        return None
    center = (len(values) - 1) / 2
    return sum((i - center) * v for i, v in enumerate(values)) / sum(
        (i - center) ** 2 for i in range(len(values)))


def _read(root, name):
    folder = root / name
    status = json.loads((folder / "status.json").read_bytes())
    rows, plans = [], []
    path = folder / name / "metrics.jsonl"
    complete = status["status"] == "complete"
    if path.is_file():
        with path.open("rb") as source:
            for i, line in enumerate(source, 1):
                if not line.endswith(b"\n"):
                    if complete:
                        raise ValueError("incomplete final line")
                    break  # Active writer has not committed this epoch.
                r = json.loads(line)
                if (r["dataset"] != name or r["epoch"] != i or i > 100 or
                        r["profile"] != "full" or r["eval_split"] != "validation" or
                        r["fake"] is not False or r["limited"] is not False):
                    raise ValueError(f"invalid or limited {name} epoch {i}")
                tr, val = r["train"], r["eval"]
                steps, skips = tr["optimizer_steps"], tr["skipped_steps"]
                if (tr["samples"] != 45000 or val["samples"] != 5000
                        or any(type(k) is not int or k < 0 for k in (steps, skips))
                        or steps + skips != tr["batches"] or tr["batches"] != 704):
                    raise ValueError(f"incomplete {name} epoch {i}")
                if rows and (r["model"], tr["batches"]) != rows[0]["signature"]:
                    raise ValueError("model or batch count changed during training")
                rows.append(dict(signature=(r["model"], tr["batches"]), lr=_value(r["lr"]),
                                 loss=_value(tr["loss"]), top1=_value(val["top1"], 100),
                                 skips=skips, steps=steps))
                if r.get("calibration"):
                    p = r["calibration"]
                    chosen = p["chosen"]
                    layers = chosen.get("ordered_layers", [])
                    exact = (p["version"] == 2 and p.get("numeric_policy") == "exact"
                             and chosen["add"] in ("auto", "ordered", "fused")
                             and not chosen.get("counted_layers"))
                    plans.append(dict(epoch=i, exact=exact, ordered_layers=len(layers),
                                      memory=chosen["memory"]))
    result = dict(status=status["status"], stage=status.get("stage"), epochs=len(rows),
                  optimizer_steps=sum(r["steps"] for r in rows), skipped_steps=sum(r["skips"] for r in rows),
                  exact=bool(plans and plans[0]["epoch"] == 1 and all(p["exact"] for p in plans)),
                  calibrations=plans)
    if rows:
        best = max(range(len(rows)), key=lambda i: rows[i]["top1"])
        result.update(model=rows[0]["signature"][0], best_epoch=best + 1, best_top1=rows[best]["top1"],
                      latest={k: rows[-1][k] for k in ("loss", "top1")},
                      recent_slope={k: _slope([r[k] for r in rows[-5:]]) for k in ("loss", "top1")})
    test = folder / (name + "-test.json")
    if complete or (test.is_file() and test.read_bytes().endswith(b"\n")):
        if len(rows) != 100 or not test.is_file():
            raise ValueError("incomplete campaign with final status or test")
        result["test"] = _test(test, name, result["model"], result["best_epoch"])
    return result, rows


def _compare(runs, baseline, name):
    new, a = _read(runs, name)
    old, b = _read(baseline, name)
    n = min(len(a), len(b))
    report = dict(new=new, baseline=old, matched_epochs=n)
    if not n:
        return report
    for x, y in zip(a, b):
        if x["signature"] != y["signature"] or not math.isclose(x["lr"], y["lr"], abs_tol=1e-12):
            raise ValueError(f"incompatible {name} models, batch counts or learning rates")
    deltas = {k: [x[k] - y[k] for x, y in zip(a, b)] for k in ("loss", "top1", "skips")}
    first = {k: next((i for i, v in enumerate(vs, 1) if v), None) for k, vs in deltas.items()}
    report.update(first_different_epoch=min((i for i in first.values() if i), default=None),
                  first_by_metric=first, latest_delta={k: vs[-1] for k, vs in deltas.items()},
                  mean_delta={k: mean(vs) for k, vs in deltas.items()},
                  max_abs_delta={k: max(map(abs, vs)) for k, vs in deltas.items()},
                  recent_delta_slope={k: _slope(vs[-5:]) for k, vs in deltas.items()})
    if "test" in new and "test" in old:
        if new["test"]["payload_sha256"] != old["test"]["payload_sha256"]:
            raise ValueError(f"unmatched {name} test payloads")
        report["test_top1_delta"] = {
            k: metrics["top1"] - old["test"]["backends"][k]["top1"]
            for k, metrics in new["test"]["backends"].items()}
    return report


def compare(runs, baseline):
    return {name: _compare(Path(runs), Path(baseline), name) for name in ("cifar10", "cifar100")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = json.dumps(compare(args.runs, args.baseline), allow_nan=False, separators=(",", ":"))
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
