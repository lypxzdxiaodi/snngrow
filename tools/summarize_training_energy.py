# SPDX-License-Identifier: Apache-2.0
"""Compare measured epochs, including reports collected in separate runs.

python -m tools.summarize_training_energy torch.json packed.json --output comparison.json

Use identical starting weights on the same physical GPU. Reports verify input
streams and recorded settings. Checkpoints and physical device identities must
also be checked independently when combining separate launches.
"""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path


_SETTINGS = ("dataset", "model", "source_epoch", "device_index", "duty", "epochs",
             "train_batches", "eval_batches", "lr", "limited", "seed", "validation_seed",
             "batch", "steps", "bn_mode", "add_backend", "momentum", "weight_decay",
             "encoding", "gpu", "torch", "cupy", "dtype", "tf32", "protocol")


def _verify(row, train, graph=False):
    keys = ["samples", "batches", "seconds", "active_seconds", "energy_J"]
    if train:
        keys.append("peak_allocated_MiB")
        if graph:
            keys.append("step_ms")
            if (row["graph_updates"] < 1 or row["eager_updates"] < 0
                    or row["graph_updates"] + row["eager_updates"] != row["updates"]
                    or "backward_ms" in row or "update_ms" in row):
                raise ValueError("invalid graph update counters")
        else:
            keys.extend(("backward_ms", "update_ms"))
    if any(not isfinite(row[k]) or row[k] <= 0 for k in keys):
        raise ValueError("invalid energy or timing counters")
    if (row["updates"] != (row["batches"] if train else 0)
            or row["active_seconds"] > row["seconds"]
            or not 0 <= row["top1"] <= 100 or not isfinite(row["loss"])):
        raise ValueError("invalid phase counters or scores")
    if "peak_reserved_MiB" in row:
        reserved = row["peak_reserved_MiB"]
        if not isfinite(reserved) or not 0 < row["peak_allocated_MiB"] <= reserved:
            raise ValueError("invalid reserved memory peak")
    digest = row["input_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("expected an input digest for every phase")
    return (row["samples"], row["batches"], digest)


def _totals(epochs, graph=False):
    tr = [e["train"] for e in epochs]
    val = [e["validation"] for e in epochs]
    samples = sum(x["samples"] for x in tr)
    active = sum(x["active_seconds"] for x in tr)
    elapsed = sum(x["seconds"] for x in tr)
    train_joules = sum(x["energy_J"] for x in tr)
    eval_joules = sum(x["energy_J"] for x in val)
    timing = {}
    if graph:
        setup = tr[0]["graph_setup"]
        if (any(not isfinite(setup[k]) or setup[k] < 0 for k in ("seconds", "energy_J"))
                or any("graph_setup" in row for row in tr[1:])):
            raise ValueError("invalid graph setup")
        timing = dict(graph_updates=sum(x["graph_updates"] for x in tr),
                      eager_updates=sum(x["eager_updates"] for x in tr), graph_setup=setup,
                      step_images_s=1000 * samples / sum(x["step_ms"] for x in tr))
    # Older reports lack allocator reservation data. Never substitute
    # active allocation peaks for the graph pool and allocator cache.
    if any("peak_reserved_MiB" in row for row in tr):
        if not all("peak_reserved_MiB" in row for row in tr):
            raise ValueError("incomplete training reservation measurements")
        timing["peak_reserved_MiB"] = max(row["peak_reserved_MiB"] for row in tr)
    if graph and "peak_reserved_MiB" in setup:
        peak = setup["peak_reserved_MiB"]
        if not isfinite(peak) or peak <= 0:
            raise ValueError("invalid capture reservation")
    return dict(train_samples=samples, updates=sum(x["updates"] for x in tr),
                train_active_images_s=samples / active, train_wall_images_s=samples / elapsed,
                active_fraction=active / elapsed,
                backward_images_s=None if graph else 1000 * samples / sum(x["backward_ms"] for x in tr),
                optimizer_ms_per_step=None if graph else sum(x["update_ms"] for x in tr) / sum(x["updates"] for x in tr),
                train_J=train_joules, train_mJ_per_image=1000 * train_joules / samples,
                validation_J=eval_joules, total_J=train_joules + eval_joules,
                peak_allocated_MiB=max(x["peak_allocated_MiB"] for x in tr),
                validation_top1=[x["top1"] for x in val],
                epoch_J=[x["total_J"] for x in epochs], **timing)


def summarize(reports):
    """Pool actual counts and durations, rejecting unmatched comparisons."""
    settings, expected, methods = None, None, {}
    for report in reports:
        config = {k: report[k] for k in _SETTINGS}
        if not isinstance(report.get("async_prefetch", False), bool):
            raise ValueError("invalid async_prefetch setting")
        if report.get("async_prefetch"):
            config["async_prefetch"] = True
        if "collation" in report:
            config["collation"] = report["collation"]
        if settings is None:
            settings = config
        if config != settings:
            changed = sorted(k for k in config.keys() | settings.keys()
                             if k not in config or k not in settings or config[k] != settings[k])
            raise ValueError(f"incompatible settings {changed}")
        if not report["results"]:
            raise ValueError("empty report")
        for name, rows in report["results"].items():
            if name in methods:
                raise ValueError(f"duplicate method {name}")
            if not rows or len(rows) != settings["epochs"]:
                raise ValueError("incomplete epoch sequence")
            signature = []
            for e in rows:
                signature.append((_verify(e["train"], True, name == "graph_sgd"), _verify(e["validation"], False)))
                if not isclose(e["total_J"], e["train"]["energy_J"] + e["validation"]["energy_J"]):
                    raise ValueError("energy total does not match phase counters")
            if expected is None:
                expected = signature
            if signature != expected:
                raise ValueError("unmatched input stream or batch sizes")
            methods[name] = _totals(rows, name == "graph_sgd")
    if not methods:
        raise ValueError("no measurements")
    return dict(settings=settings, results=methods)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    summary = summarize(json.loads(p.read_text(encoding="utf8")) for p in args.reports)
    content = json.dumps(summary, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(content + "\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
