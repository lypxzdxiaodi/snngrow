# SPDX-License-Identifier: Apache-2.0
"""Run both CIFAR jobs on one GPU, resuming by default or starting a fresh exact pair."""
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from . import guarded_cifar as guard


_JOB_MIB = 7168


def compute_pids(uuid):
    result = set()
    for line in guard._query("--query-compute-apps=gpu_uuid,pid"):
        device, pid = map(str.strip, line.split(","))
        if device == uuid:
            result.add(int(pid))
    return result


def reason(card, observed, children):
    if card.temperature >= 82:
        return "thermal"
    if card.free_mib < 3072:
        return "low_memory"
    if observed - children:
        return "other_compute_process"
    return None


class Run:
    def __init__(self, root, dataset, data, stack, *, fresh=False, seed=None, validation_seed=None,
                 graph_policy=None):
        import fcntl
        self.root = root / dataset
        self.dataset = dataset
        if fresh:
            self.root.mkdir()
        lock = stack.enter_context((self.root / "lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (self.root / "STOP").exists():
            raise RuntimeError(f"STOP marker present for {dataset}, refusing paired startup")
        if not fresh:
            guard._verify_resume(self.root, dataset)
        args = Namespace(dataset=dataset, output=self.root, resume=not fresh, **{dataset: data})
        self.pending = list(guard.plan(args))
        if fresh:
            for stage, cmd in self.pending:
                if stage.endswith("-train"):
                    cmd.extend(["--add-backend", "auto", "--numeric-policy", "exact", "--calibrate"])
                    if seed is not None:
                        cmd.extend(["--seed", str(seed)])
                    if validation_seed is not None:
                        cmd.extend(["--validation-seed", str(validation_seed)])
                    if graph_policy is not None:
                        cmd.extend(["--graph-policy", graph_policy])
                        if graph_policy != "eager":
                            cmd.append("--compact-pool")
        self.stage = self.pending[0][0]
        self.marker = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=self.root))) / "cool"
        self.child = None
        self.cooling = False
        self.pauses = 0
        self.high_temperature = 0
        self.min_free_mib = None

    def record(self, status, card, **extra):
        self.high_temperature = max(self.high_temperature, card.temperature)
        if self.min_free_mib is None or card.free_mib < self.min_free_mib:
            self.min_free_mib = card.free_mib
        entry = dict(status=status, stage=self.stage, time=time.time(), supervisor_pid=os.getpid(),
                     child=self.child.pid if self.child else None, card=asdict(card), paired=True,
                     max_temperature=self.high_temperature, min_free_mib=self.min_free_mib,
                     cooling=self.cooling, cooling_events=self.pauses, **extra)
        path = self.root / ".status.tmp"
        path.write_text(json.dumps(entry) + "\n")
        path.replace(self.root / "status.json")
        if status != "running":
            print(json.dumps(entry), flush=True)

    def start(self, uuid, card):
        self.stage, cmd = self.pending.pop(0)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONUNBUFFERED="1",
                   SNNGROW_COOL_MARKER=str(self.marker))
        filename = f"{self.stage}-paired-{time.time_ns()}.log"
        with (self.root / filename).open("x") as stream:
            self.child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                          env=env, start_new_session=True)
        self.record("started", card)

    def update(self, card):
        cool = guard._cooling(self.marker, 80, card.temperature)
        self.pauses += int(cool and not self.cooling)
        self.cooling = cool
        self.record("running", card)


def _interrupt_all(jobs, card, reason, primary):
    """Attempt every shutdown before writing status, even if one action fails."""
    failures, unconfirmed = [], set()
    for job in jobs:
        if job.child:
            try:
                guard._shutdown(job.child)
            except Exception as exc:
                unconfirmed.add(job.dataset)
                failures.append((f"{job.dataset} shutdown", exc))
    for job in jobs:
        try:
            job.record("interrupted", card, reason=reason, shutdown_failed=job.dataset in unconfirmed)
        except Exception as exc:
            failures.append((f"{job.dataset} status", exc))
    if failures:
        message = "Paired cleanup failed. " + ", ".join(
            f"{action} ({type(exc).__name__})" for action, exc in failures)
        if primary is None:
            raise RuntimeError(message) from failures[0][1]
        if hasattr(primary, "add_note"):
            primary.add_note(message)
        else:
            print(message, file=sys.stderr)


def supervise(root, data, device, hours, *, fresh=False, seed=None, validation_seed=None,
              graph_policy=None):
    if not fresh and any(x is not None for x in (seed, validation_seed, graph_policy)):
        raise ValueError("resume uses checkpoint seeds and execution policy")
    if any(x is not None and (type(x) is not int or not 0 <= x < 2**32)
           for x in (seed, validation_seed)):
        raise ValueError("expected uint32 seeds")
    uuid = guard.device_uuid(device)
    card = guard.snapshot([device])[0]
    if (card.temperature >= 80 or card.free_mib < 2 * _JOB_MIB or card.processes
            or compute_pids(uuid)):
        raise RuntimeError("paired resume requires a free device below 80 C with 14 GiB free")
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    deadline = time.monotonic() + 3600 * hours
    with ExitStack() as stack:
        if fresh:
            # Exclusive creation also prevents two supervisors from racing to start.
            root.mkdir(parents=True, exist_ok=False)
        jobs = [Run(root, d, data, stack, fresh=fresh, seed=seed, validation_seed=validation_seed,
                    graph_policy=graph_policy) for d in ("cifar100", "cifar10")]
        for sig in (signal.SIGTERM, signal.SIGINT):
            stack.callback(signal.signal, sig, signal.signal(sig, cancel))
        failure = "supervisor_error"
        primary = None
        result = 0
        try:
            while jobs:
                card = guard.snapshot([device])[0]
                known = {j.child.pid for j in jobs if j.child is not None}
                observed = compute_pids(uuid)
                problem = reason(card, observed, known)
                if cancelled or time.monotonic() >= deadline or problem:
                    failure = problem or ("cancelled" if cancelled else "deadline")
                    return 1
                # A new process may not have opened its CUDA context yet.
                # Reserve its launch allowance across polls, and never spend
                # the same free-memory sample on two starts.
                remaining = card.free_mib - _JOB_MIB * len(known - observed)
                for job in jobs[:]:
                    if (job.root / "STOP").exists():
                        if job.child:
                            guard._shutdown(job.child)
                        job.record("interrupted", card, reason="cancelled")
                        jobs.remove(job)
                        result = 1
                        continue
                    if job.child is not None:
                        code = job.child.poll()
                        if code is None:
                            job.update(card)
                            continue
                        if code or not job.pending:
                            job.record("failed" if code else "complete", card, code=code)
                            jobs.remove(job)
                            result |= int(bool(code))
                            continue
                        job.child = None
                    if card.temperature < 80 and remaining >= _JOB_MIB:
                        job.start(uuid, card)
                        remaining -= _JOB_MIB
                    else:
                        job.record("waiting", card)
                if jobs:
                    time.sleep(1)
            return result
        except BaseException as exc:
            primary = exc
            raise
        finally:
            _interrupt_all(jobs, card, failure, primary)


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--hours", type=int, choices=range(1, 73), default=48, metavar="HOURS")
    p.add_argument("--fresh", action="store_true",
                   help="create a new runs directory and start both full exact campaigns")
    p.add_argument("--seed", type=int)
    p.add_argument("--validation-seed", type=int)
    p.add_argument("--graph-policy", choices=("auto", "eager", "graph", "sgd"))
    p.add_argument("--run", action="store_true")
    a = p.parse_args(argv)
    if not all((a.data / d).is_dir() for d in ("cifar-10-batches-py", "cifar-100-python")):
        p.error("expected both CIFAR datasets")
    if not a.run:
        print(asdict(guard.snapshot([a.device])[0]))
        return 0
    return supervise(a.runs.resolve(), a.data.resolve(), a.device, a.hours, fresh=a.fresh,
                     seed=a.seed, validation_seed=a.validation_seed, graph_policy=a.graph_policy)


if __name__ == "__main__":
    raise SystemExit(main())
