# SPDX-License-Identifier: Apache-2.0
"""Read a guarded CIFAR campaign without loading a model or touching a GPU."""
import argparse
import json
from pathlib import Path
import time


def _dataset(folder, name):
    metrics = folder / name / "metrics.jsonl"
    test = folder / (name + "-test.json")
    rows = []
    if metrics.is_file():
        # An active trainer may still be writing its final line. A newline
        # marks a complete epoch record. Do not hide malformed complete rows.
        with metrics.open("rb") as source:
            for line in source:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                if row["dataset"] != name or row["epoch"] != len(rows) + 1:
                    raise ValueError(f"unexpected {name} epoch sequence")
                if row["limited"] or row["fake"]:
                    raise ValueError("expected full training, got limited or synthetic metrics")
                rows.append(row)
    result = dict(epoch=0, target_epochs=100, optimizer_steps=0, train_samples=0,
                  last_checkpoint=(folder / name / "last.pt").is_file())
    if rows:
        last = rows[-1]
        result.update(epoch=last["epoch"], last_loss=last["train"]["loss"],
                      optimizer_steps=sum(r["train"]["optimizer_steps"] for r in rows),
                      train_samples=sum(r["train"]["samples"] for r in rows),
                      skipped_steps=sum(r["train"]["skipped_steps"] for r in rows),
                      validation_top1=last["eval"]["top1"], best_validation_top1=last["best_top1"])
    if test.is_file():
        data = test.read_bytes()
        if data.endswith(b"\n"):
            report = json.loads(data)
            if (report["dataset"] != name or report["split"] != "test" or
                    report["samples"] != report["split_size"]):
                raise ValueError("expected complete test-set evaluation")
            result["test"] = {k: v["top1"] for k, v in report["eval"].items()}
    return result


def read_progress(folder, now=None):
    folder = Path(folder)
    status = json.loads((folder / "status.json").read_bytes())
    age = max(0., (time.time() if now is None else now) - status["time"])
    # Do not mistake an abandoned status file for an active training job.
    active = status["status"] in ("waiting", "started", "running", "finished")
    result = dict(status=status["status"], stage=status.get("stage"),
                  heartbeat_age_s=round(age, 1), stale=active and age > 90)
    for key in ("reason", "error", "cards", "card", "code", "cooling", "cooling_events"):
        if key in status:
            result[key] = status[key]
    for name in ("cifar10", "cifar100"):
        result[name] = _dataset(folder, name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--watch", type=int, metavar="SECONDS", help="repeat until stopped or stale")
    args = parser.parse_args()
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be positive")
    while True:
        row = read_progress(args.folder)
        print(json.dumps(row, allow_nan=False), flush=True)
        if (not args.watch or row["stale"] or
                row["status"] not in ("waiting", "started", "running", "finished")):
            return
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
