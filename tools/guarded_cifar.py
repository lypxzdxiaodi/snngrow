# SPDX-License-Identifier: Apache-2.0
"""One bounded, single-GPU CIFAR campaign on a shared Linux server.

No CUDA context while waiting. The default command prints a preflight snapshot
only. --run starts a foreground supervisor. Create OUTPUT/STOP to cancel it.
Only its own child process group can be stopped. No changes to GPU settings.
For parallel runs, start one supervisor per dataset with distinct --devices
and --output paths. Without --dataset both datasets run sequentially.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


@dataclass(frozen=True)
class Card:
    index: int
    temperature: int
    free_mib: int
    utilization: int
    processes: int

    def idle(self):
        return (self.processes == 0 and self.utilization <= 10 and
                self.temperature <= 65 and self.free_mib >= 20480)

    def interrupt(self):
        if self.temperature >= 82:
            return "thermal"
        if self.free_mib < 3072:
            return "low_memory"
        if self.processes > 1:
            return "other_compute_process"
        return None


def _query(option):
    return subprocess.check_output(["nvidia-smi", option, "--format=csv,noheader,nounits"],
                                   text=True, timeout=8).strip().splitlines()


def snapshot(indices):
    rows = _query("--query-gpu=index,uuid,temperature.gpu,memory.free,utilization.gpu")
    jobs = _query("--query-compute-apps=gpu_uuid")
    cards = []
    for row in rows:
        idx, uid, temp, free, util = (part.strip() for part in row.split(","))
        if int(idx) in indices:
            cards.append(Card(int(idx), int(temp), int(free), int(util), jobs.count(uid)))
    if {c.index for c in cards} != set(indices):
        raise RuntimeError("requested GPU missing")
    return cards


def device_uuid(index):
    # Use the physical UUID so CUDA enumeration order cannot redirect a job
    # to a different device than the one observed by nvidia-smi.
    for row in _query("--query-gpu=index,uuid"):
        idx, uid = row.split(",")
        if int(idx) == index and uid.strip().startswith("GPU-"):
            return uid.strip()
    raise RuntimeError("GPU identity unavailable")


def pick_idle(cards, since, now, dwell=300):
    for c in cards:
        if c.idle():
            since.setdefault(c.index, now)
        else:
            since.pop(c.index, None)
    ready = [c for c in cards if c.index in since and now - since[c.index] >= dwell]
    return min(ready, key=lambda c: (c.temperature, -c.free_mib, c.index), default=None)


def plan(args):
    for dataset, model, neuron in (
            ("cifar10", "sew_resnet18", "if"),
            ("cifar100", "spiking_resnet18", "plif")):
        if getattr(args, "dataset", None) not in (None, dataset):
            continue
        root = getattr(args, dataset)
        run = args.output / dataset
        report = args.output / (dataset + "-test.json")
        cmd = [sys.executable, "-m", "tools.train_cifar", "--dataset", dataset,
               "--data", str(root), "--model", model, "--cnf", "ADD", "--neuron", neuron,
               "--bn-mode", "torch", "--steps", "4", "--batch-size", "64", "--amp", "bf16",
               "--epochs", "100", "--lr", "0.05", "--workers", "2", "--val-size", "5000",
               "--memory-efficient", "auto", "--memory-budget-mib", "5500",
               "--output", str(run)]
        if getattr(args, "resume", False):
            cmd += ["--resume", str(run / "last.pt")]
        yield dataset + "-train", cmd
        yield dataset + "-test", [sys.executable, "-m", "tools.compare_cifar",
                                  "--resume", str(run / "best.pt"), "--workers", "2",
                                  "--batch-size", "32", "--max-eval-batches", "313",
                                  "--test", "--output", str(report)]


def _shutdown(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=12)
    except ProcessLookupError:
        child.wait()
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def _verify_resume(root, dataset):
    """Only resume a stopped single-dataset run at a consistent epoch boundary."""
    from .cifar_progress import _dataset
    state = json.loads((root / "status.json").read_text())
    if state["status"] != "interrupted" or state["stage"] != dataset + "-train":
        raise ValueError("resume requires an interrupted training stage")
    run = root / dataset
    if any(p.is_symlink() or not p.is_file() for p in
           (run / "last.pt", run / "best.pt", run / "metrics.jsonl")):
        raise ValueError("missing regular checkpoints or metrics")
    summary = _dataset(root, dataset)
    if not 0 < summary["epoch"] < 100 or not (run / "metrics.jsonl").read_bytes().endswith(b"\n"):
        raise ValueError("expected complete epoch records before resuming")
    import torch
    last = torch.load(run / "last.pt", map_location="meta", weights_only=True)
    config = last["config"]
    if (last["epoch"] != summary["epoch"] or config["dataset"] != dataset or
            config["fake"] or config["epochs"] != 100 or config["max_train_batches"] or
            config["max_eval_batches"]):
        raise ValueError("checkpoint does not match full campaign metrics")


def _cooling(marker, threshold, temperature):
    """Tell the trainer to wait at its next batch boundary, keeping optimizer state."""
    if threshold is None:
        return False
    if temperature >= threshold:
        marker.touch()
    elif temperature <= threshold - 6:
        marker.unlink(missing_ok=True)
    return marker.exists()


def supervise(args):
    import fcntl

    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    resume = getattr(args, "resume", False)
    threshold = getattr(args, "cool_at", None)
    if resume:
        _verify_resume(root, args.dataset)
    elif (root / "status.json").exists() or any((root / name).exists()
                                               for name in ("cifar10", "cifar100")):
        raise FileExistsError("use a new campaign directory")
    deadline = time.monotonic() + 3600 * args.hours
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def record(status, **extra):
        item = dict(status=status, time=time.time(), supervisor_pid=os.getpid(), **extra)
        tmp = root / ".status.tmp"
        tmp.write_text(json.dumps(item) + "\n", encoding="utf8")
        tmp.replace(root / "status.json")
        if status not in ("waiting", "running"):
            print(json.dumps(item), flush=True)

    def cancel():
        if stopping or (root / "STOP").exists():
            return "cancelled"
        if time.monotonic() >= deadline:
            return "deadline"
        return None

    def wait_for_card(stage):
        since = {}
        dwell = getattr(args, "dwell_seconds", 300)
        while not cancel():
            cards = snapshot(args.devices)
            now = time.monotonic()
            chosen = pick_idle(cards, since, now, dwell)
            if chosen is not None:
                return chosen
            record("waiting", stage=stage, cards=[asdict(c) for c in cards])
            # A short dwell can finish before the next regular poll. Busy
            # cards still wait 20 seconds even with a zero-second dwell.
            time.sleep(min(20, max(0, dwell - (now - min(since.values())))) if since else 20)
        return None

    try:
        for stage, cmd in plan(args):
            card = wait_for_card(stage)
            if card is None or cancel():
                record(cancel() or "cancelled", stage=stage)
                return 1
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device_uuid(card.index),
                       PYTHONUNBUFFERED="1")
            # Check the device once more after the dwell and before allocating.
            if cancel() or not snapshot([card.index])[0].idle():
                record("occupied_before_launch", stage=stage)
                return 1
            filename = stage + (f"-resume-{time.time_ns()}" if resume else "") + ".log"
            with (root / filename).open("x", encoding="utf8") as log, \
                    tempfile.TemporaryDirectory(dir=root) as tmp:
                marker = Path(tmp).resolve() / "cool"
                if threshold is not None:
                    env["SNNGROW_COOL_MARKER"] = str(marker)
                child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                try:
                    record("started", stage=stage, card=asdict(card), child=child.pid)
                    pauses = 0
                    paused = False
                    while child.poll() is None:
                        current = snapshot([card.index])[0]
                        reason = cancel() or current.interrupt()
                        if reason:
                            record("interrupted", reason=reason, stage=stage, card=asdict(current))
                            return 1
                        cooling = _cooling(marker, threshold, current.temperature)
                        pauses += int(cooling and not paused)
                        paused = cooling
                        record("running", stage=stage, card=asdict(current), child=child.pid,
                               cooling=cooling, cooling_events=pauses)
                        try:
                            child.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    _shutdown(child)
            if child.returncode:
                record("failed", stage=stage, code=child.returncode)
                return 1
            record("finished", stage=stage)
        record("complete")
        return 0
    except Exception as e:
        record("error", error=str(e))
        raise
    finally:
        lock.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("cifar10", "cifar100"),
                   help="run one dataset only (default: both in sequence)")
    p.add_argument("--cifar10", type=Path)
    p.add_argument("--cifar100", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    p.add_argument("--hours", type=int, default=48, choices=range(1, 73), metavar="HOURS")
    p.add_argument("--dwell-seconds", type=float, default=300,
                   help="continuous idle time before each stage (default: 300)")
    p.add_argument("--run", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="resume an interrupted single-dataset campaign from last.pt")
    p.add_argument("--cool-at", type=int, choices=range(70, 79), metavar="C",
                   help="pause between batches at 70-78 C, resume 6 C below that")
    args = p.parse_args(argv)
    if args.resume and args.dataset is None:
        p.error("--resume needs one --dataset")
    if not math.isfinite(args.dwell_seconds) or args.dwell_seconds < 0:
        p.error("--dwell-seconds must be finite and nonnegative")
    for name, folder in (("cifar10", "cifar-10-batches-py"), ("cifar100", "cifar-100-python")):
        if args.dataset in (None, name):
            root = getattr(args, name)
            if root is None or not (root / folder).is_dir():
                p.error(f"supply an existing torchvision dataset root for --{name}")
    cards = snapshot(args.devices)
    print(json.dumps([asdict(c) for c in cards]), flush=True)
    return supervise(args) if args.run else 0


if __name__ == "__main__":
    raise SystemExit(main())
