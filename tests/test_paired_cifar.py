# SPDX-License-Identifier: Apache-2.0
"""Exercise the paired supervisor without POSIX signals, subprocesses or a GPU."""
from dataclasses import replace
from itertools import count
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import paired_cifar as paired


class TestPairedCifar(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.datasets = ("cifar100", "cifar10")
        for name in self.datasets:
            (self.root / name).mkdir()
        self.initial = self.card = paired.guard.Card(0, 55, 22000, 0, 0)
        self.started, self.stopped, self.markers = [], [], []
        self.live, self.hidden, self.foreign = set(), set(), set()
        self.polls = {}
        self.step = 0
        self.tick = lambda: None
        self.handlers = {2: None, 15: None}
        self.launch = Mock(side_effect=self._launch)
        self.shutdown = Mock(side_effect=self._stop)
        self.query = Mock(side_effect=self._query)
        self.snapshot = Mock(side_effect=lambda indices: [
            self.initial if self.snapshot.call_count == 1 else self.card])
        mocks = [
            patch.dict(sys.modules, fcntl=SimpleNamespace(flock=Mock(), LOCK_EX=2, LOCK_NB=4)),
            patch.object(paired, "signal", SimpleNamespace(
                SIGTERM=15, SIGINT=2, signal=self._handler)),
            patch.object(paired, "time", SimpleNamespace(
                monotonic=lambda: self.step, sleep=self._sleep,
                time=lambda: self.step, time_ns=count().__next__)),
            patch.object(paired, "subprocess", SimpleNamespace(Popen=self.launch, STDOUT=-2)),
            patch.multiple(paired.guard, snapshot=self.snapshot, _shutdown=self.shutdown,
                           device_uuid=Mock(return_value="GPU-ours"), _query=self.query,
                           _verify_resume=Mock()),
        ]
        for item in mocks:
            item.start()
            self.addCleanup(item.stop)

    def _handler(self, sig, handler):
        previous = self.handlers[sig]
        self.handlers[sig] = handler
        return previous

    def _query(self, option):
        self.assertEqual(option, "--query-compute-apps=gpu_uuid,pid")
        return ["GPU-other, 9999"] + [
            f"GPU-ours, {pid}" for pid in (self.live - self.hidden) | self.foreign]

    def _launch(self, cmd, *, stdout, stderr, env, start_new_session):
        self.assertTrue(start_new_session)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-ours")
        self.markers.append(Path(env["SNNGROW_COOL_MARKER"]))
        if "--resume" in cmd:
            checkpoint = Path(cmd[cmd.index("--resume") + 1])
            stage = checkpoint.parent.name + ("-train" if cmd[2] == "tools.train_cifar" else "-test")
        else:
            stage = cmd[cmd.index("--dataset") + 1] + "-train"
        pid = 101 + len(self.started)
        self.started.append((self.step, stage))
        self.live.add(pid)
        script = iter(self.polls.get(stage, [0]))

        def poll():
            code = next(script)
            if code is not None:
                self.live.remove(pid)
            return code

        return SimpleNamespace(pid=pid, poll=poll)

    def _stop(self, child):
        self.stopped.append(child.pid)
        self.live.remove(child.pid)

    def _sleep(self, seconds):
        self.step += seconds
        self.assertLess(self.step, 20, "supervisor failed to terminate")
        self.tick()

    def supervise(self):
        try:
            return paired.supervise(self.root, self.root, 0, 1)
        finally:
            self.assertEqual(self.handlers, {2: None, 15: None})
            self.assertFalse(any(m.parent.exists() for m in self.markers))

    def status(self, name):
        return json.loads((self.root / name / "status.json").read_text())

    def test_fresh_exact_pair_never_reuses_output(self):
        root = self.root / "new"
        self.assertEqual(paired.supervise(root, self.root, 0, 1, fresh=True), 0)
        for dataset in self.datasets:
            value = json.loads((root / dataset / "status.json").read_text())
            self.assertEqual(value["max_temperature"], 55)
            self.assertEqual(value["min_free_mib"], 22000)
        commands = [c.args[0] for c in self.launch.call_args_list]
        self.assertEqual(len(commands), 4)
        for cmd in commands:
            if cmd[2] == "tools.train_cifar":
                self.assertNotIn("--resume", cmd)
                self.assertIn("--calibrate", cmd)
                self.assertEqual(cmd[cmd.index("--numeric-policy") + 1], "exact")
                self.assertEqual(cmd[cmd.index("--epochs") + 1], "100")
            else:
                self.assertTrue(cmd[cmd.index("--resume") + 1].endswith("best.pt"))
        with self.assertRaises(FileExistsError):
            paired.supervise(root, self.root, 0, 1, fresh=True)
        self.assertEqual(self.launch.call_count, 4)

    def test_multi_seed_options_travel_only_to_training(self):
        root = self.root / "round"
        self.assertEqual(paired.supervise(root, self.root, 1, 1, fresh=True, seed=81,
                                          validation_seed=19, graph_policy="auto"), 0)
        for call in self.launch.call_args_list:
            cmd = call.args[0]
            if cmd[2] == "tools.train_cifar":
                self.assertEqual(cmd[cmd.index("--seed") + 1], "81")
                self.assertEqual(cmd[cmd.index("--validation-seed") + 1], "19")
                self.assertEqual(cmd[cmd.index("--graph-policy") + 1], "auto")
                self.assertIn("--compact-pool", cmd)
            else:
                self.assertNotIn("--seed", cmd)
        with self.assertRaises(ValueError):
            paired.supervise(root, self.root, 1, 1, seed=83)

    def test_pid_filter_and_limits(self):
        self.query.side_effect = None
        self.query.return_value = ["GPU-other, 99", " GPU-ours , 10 ", "GPU-ours,10"]
        self.assertEqual(paired.compute_pids("GPU-ours"), {10})
        self.query.return_value = ["GPU-ours, unknown"]
        with self.assertRaises(ValueError):
            paired.compute_pids("GPU-ours")
        safe = replace(self.card, temperature=81, free_mib=3072, processes=2)
        for observed in (set(), {10}, {10, 11}):
            self.assertIsNone(paired.reason(safe, observed, {10, 11}))
        self.assertEqual(paired.reason(safe, {10, 12}, {10, 11}), "other_compute_process")
        self.assertEqual(paired.reason(replace(safe, free_mib=3071), set(), set()), "low_memory")
        self.assertEqual(paired.reason(replace(safe, temperature=82), set(), set()), "thermal")

    def test_preflight(self):
        for changes in (dict(temperature=80), dict(free_mib=14335), dict(processes=1), {}):
            self.initial = replace(self.card, **changes)
            self.snapshot.reset_mock()
            if not changes:
                self.foreign.add(999)
            with self.assertRaisesRegex(RuntimeError, "free device"):
                self.supervise()
        self.launch.assert_not_called()

    def test_stop_before_start_blocks_both_jobs(self):
        for name in self.datasets:
            marker = self.root / name / "STOP"
            marker.touch()
            with self.assertRaisesRegex(RuntimeError, f"STOP.*{name}"):
                self.supervise()
            marker.unlink()
        self.launch.assert_not_called()
        self.shutdown.assert_not_called()

    def test_one_completes_and_other_runs_on(self):
        self.card = replace(self.card, free_mib=14336)
        self.polls["cifar10-train"] = [None, None, 0]
        self.assertEqual(self.supervise(), 0)
        self.assertEqual(self.started, [(0, "cifar100-train"), (0, "cifar10-train"),
                                        (1, "cifar100-test"), (3, "cifar10-test")])
        for name in self.datasets:
            self.assertEqual(self.status(name)["status"], "complete")
        self.shutdown.assert_not_called()

    def test_one_stopped_and_other_runs_on(self):
        self.tick = lambda: (self.root / "cifar100" / "STOP").touch()
        self.assertEqual(self.supervise(), 1)
        self.assertEqual(self.stopped, [101])
        self.assertEqual(self.status("cifar100")["reason"], "cancelled")
        self.assertEqual(self.status("cifar10")["status"], "complete")

    def test_failed_train_skips_its_test_only(self):
        self.polls["cifar10-train"] = [9]
        self.assertEqual(self.supervise(), 1)
        self.assertEqual(self.status("cifar10")["status"], "failed")
        self.assertEqual(self.status("cifar10")["code"], 9)
        self.assertEqual(self.status("cifar100")["status"], "complete")
        self.assertEqual(len(self.started), 3)
        self.shutdown.assert_not_called()

    def test_reserve_launch_budget_until_cuda_context_appears(self):
        self.card = replace(self.card, free_mib=10000)
        self.polls["cifar100-train"] = [None, None, 0]
        self.hidden.add(101)

        def advance():
            if self.step == 2:
                self.assertEqual(self.status("cifar10")["status"], "waiting")
                self.hidden.clear()
                self.card = self.initial

        self.tick = advance
        self.assertEqual(self.supervise(), 0)
        self.assertEqual(self.started[:2], [(0, "cifar100-train"), (2, "cifar10-train")])

    def test_foreign_pid_interrupts_our_children_only(self):
        self.tick = lambda: self.foreign.add(999)
        self.assertEqual(self.supervise(), 1)
        self.assertEqual(self.stopped, [101, 102])
        for name in self.datasets:
            self.assertEqual(self.status(name)["reason"], "other_compute_process")

    def test_signal_interrupts_both(self):
        self.tick = lambda: self.handlers[15](15, None)
        self.assertEqual(self.supervise(), 1)
        self.assertEqual(self.stopped, [101, 102])
        for name in self.datasets:
            self.assertEqual(self.status(name)["reason"], "cancelled")

    def test_second_launch_failure_interrupts_first(self):
        def launch(*args, **kwargs):
            if self.started:
                raise OSError("spawn error")
            return self._launch(*args, **kwargs)

        self.launch.side_effect = launch
        with self.assertRaisesRegex(OSError, "spawn error"):
            self.supervise()
        self.assertEqual(self.stopped, [101])
        for name in self.datasets:
            self.assertEqual(self.status(name)["reason"], "supervisor_error")

    def test_shutdown_failure_preserves_monitor_error_and_stops_peer(self):
        def stop(child):
            if child.pid == 101:
                raise OSError("shutdown error")
            self._stop(child)

        self.shutdown.side_effect = stop
        self.tick = lambda: setattr(self.query, "side_effect", ValueError("monitor error"))
        with self.assertRaisesRegex(ValueError, "monitor error"):
            self.supervise()
        self.assertEqual(self.stopped, [102])
        self.assertTrue(self.status("cifar100")["shutdown_failed"])
        self.assertFalse(self.status("cifar10")["shutdown_failed"])

    def test_status_failure_does_not_hide_peer_status(self):
        record = paired.Run.record

        def fail_one(job, status, *args, **kwargs):
            if status == "interrupted" and job.dataset == "cifar100":
                raise OSError("disk error")
            return record(job, status, *args, **kwargs)

        self.tick = lambda: setattr(self, "card", replace(self.card, temperature=82))
        with patch.object(paired.Run, "record", fail_one):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed.*cifar100 status"):
                self.supervise()
        self.assertEqual(self.stopped, [101, 102])
        self.assertEqual(self.status("cifar10")["reason"], "thermal")
