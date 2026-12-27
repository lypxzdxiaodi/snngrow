# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import guarded_cifar as guard


def test_dwell_must_be_continuous():
    since = {}
    ready = guard.Card(2, 52, 23000, 1, 0)
    busy = guard.Card(2, 52, 23000, 1, 1)
    assert guard.pick_idle([ready], since, 0) is None
    assert guard.pick_idle([busy], since, 295) is None and not since
    assert guard.pick_idle([ready], since, 300) is None
    assert guard.pick_idle([ready], since, 599) is None
    assert guard.pick_idle([ready], since, 600) == ready
    assert guard.Card(1, 82, 23000, 0, 0).interrupt() == "thermal"
    assert guard.Card(1, 70, 2500, 90, 1).interrupt() == "low_memory"
    assert guard.Card(1, 75, 21000, 100, 2).interrupt() == "other_compute_process"
    assert guard.Card(1, 75, 21000, 100, 1).interrupt() is None


def test_zero_dwell_preserves_idle_checks():
    ready = guard.Card(1, 65, 20480, 10, 0)
    assert guard.pick_idle([ready], {}, 0, 0) == ready
    for card in (guard.Card(1, 66, 20480, 10, 0), guard.Card(1, 65, 20479, 10, 0),
                 guard.Card(1, 65, 20480, 11, 0), guard.Card(1, 65, 20480, 10, 1)):
        assert guard.pick_idle([card], {}, 0, 0) is None


def test_independent_dataset_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "snapshot", lambda indices: [guard.Card(indices[0], 45, 22000, 0, 0)])
    launch = Mock(return_value=0)
    monkeypatch.setattr(guard, "supervise", launch)
    for gpu, dataset, folder in [(0, "cifar10", "cifar-10-batches-py"),
                                 (1, "cifar100", "cifar-100-python")]:
        (tmp_path / folder).mkdir()
        root = tmp_path / f"job{gpu}"
        assert guard.main(["--dataset", dataset, "--" + dataset, str(tmp_path), "--output",
                           str(root), "--devices", str(gpu), "--hours", "72",
                           "--dwell-seconds", "0", "--run"]) == 0
        args = launch.call_args.args[0]
        assert args.devices == [gpu] and args.output == root and args.dwell_seconds == 0
        stages = list(guard.plan(args))
        assert [name for name, _ in stages] == [dataset + "-train", dataset + "-test"]
        for _, cmd in stages:
            assert str(root) in cmd[cmd.index("--output") + 1]
    common = ["--output", str(tmp_path / "both"), "--devices", "0", "--run"]
    with pytest.raises(SystemExit):
        guard.main(common + ["--cifar10", str(tmp_path)])
    both = common + ["--cifar10", str(tmp_path), "--cifar100", str(tmp_path)]
    assert guard.main(both) == 0
    assert launch.call_args.args[0].dwell_seconds == 300
    assert len(list(guard.plan(launch.call_args.args[0]))) == 4
    for opt in (["--hours", "73"], ["--dwell-seconds", "-1"],
                ["--dwell-seconds", "nan"], ["--dwell-seconds", "inf"]):
        with pytest.raises(SystemExit):
            guard.main(both + opt)
    assert launch.call_count == 3


def test_thermal_hysteresis_and_batch_wait(monkeypatch, tmp_path):
    from tools import train_cifar
    marker = tmp_path / "cool"
    assert not guard._cooling(marker, None, 81)
    assert not guard._cooling(marker, 76, 75)
    assert guard._cooling(marker, 76, 76)
    assert guard._cooling(marker, 76, 71)
    monkeypatch.setenv("SNNGROW_COOL_MARKER", str(marker))
    times = []

    def cool(seconds):
        times.append(seconds)
        assert not guard._cooling(marker, 76, 70)

    monkeypatch.setattr(train_cifar.time, "sleep", cool)
    train_cifar._wait_for_cooling()
    train_cifar._wait_for_cooling()
    assert times == [.25]
    marker.touch()
    ticks = iter((0, 301))
    monkeypatch.setattr(train_cifar.time, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError):
        train_cifar._wait_for_cooling()


def test_resume_matches_complete_epoch_only(tmp_path):
    import torch
    state = tmp_path / "status.json"
    status = dict(status="interrupted", stage="cifar10-train")
    state.write_text(json.dumps(status))
    run = tmp_path / "cifar10"
    run.mkdir()
    row = dict(epoch=1, fake=False, limited=False, dataset="cifar10", best_top1=30,
               train=dict(loss=2., optimizer_steps=704, skipped_steps=0, samples=45000),
               eval=dict(top1=30))
    metrics = run / "metrics.jsonl"
    metrics.write_text(json.dumps(row) + "\n")
    args = SimpleNamespace(cifar10=tmp_path, output=tmp_path, dataset="cifar10", resume=True)
    assert next(guard.plan(args))[1][-2:] == ["--resume", str(run / "last.pt")]
    cfg = dict(dataset="cifar10", epochs=100, fake=False, max_train_batches=None,
               max_eval_batches=None)
    for name in ("last.pt", "best.pt"):
        torch.save(dict(epoch=1, config=cfg), run / name)
    guard._verify_resume(tmp_path, "cifar10")
    state.write_text(json.dumps(dict(status, status="running")))
    with pytest.raises(ValueError, match="interrupted"):
        guard._verify_resume(tmp_path, "cifar10")
    state.write_text(json.dumps(status))
    with metrics.open("a") as f:
        f.write(json.dumps(dict(row, epoch=2)) + "\n")
    with pytest.raises(ValueError, match="checkpoint"):
        guard._verify_resume(tmp_path, "cifar10")


def test_snapshot_does_not_mix_card_ids(monkeypatch):
    data = [["0, GPU-a, 59, 21900, 0", "2, GPU-b, 54, 21800, 7"],
            ["GPU-a", "GPU-a"], ["0, GPU-a", "2, GPU-b"]]
    monkeypatch.setattr(guard, "_query", lambda _: data.pop(0))
    a, b = guard.snapshot([0, 2])
    assert not a.idle() and b.idle() and guard.device_uuid(b.index) == "GPU-b"


def test_training_plan_uses_full_data(tmp_path):
    args = SimpleNamespace(cifar10=tmp_path, cifar100=tmp_path, output=tmp_path)
    stages = list(guard.plan(args))
    assert [name for name, _ in stages] == ["cifar10-train", "cifar10-test",
                                             "cifar100-train", "cifar100-test"]
    for name, cmd in stages:
        assert "--fake" not in cmd and "--download" not in cmd
        if name.endswith("train"):
            assert "--max-train-batches" not in cmd and "--max-eval-batches" not in cmd
            assert cmd[cmd.index("--epochs") + 1] == "100"
        else:
            assert "--test" in cmd
            assert int(cmd[cmd.index("--max-eval-batches") + 1]) * int(
                cmd[cmd.index("--batch-size") + 1]) >= 10000


@pytest.mark.skipif(not hasattr(guard.os, "killpg"), reason="requires a POSIX process group")
def test_stop_without_launch_and_interrupt_own_child(monkeypatch, tmp_path):
    args = SimpleNamespace(cifar10=tmp_path, cifar100=tmp_path, output=tmp_path, devices=[2], hours=1)
    monkeypatch.setattr(guard.signal, "signal", lambda *_: None)
    launch = Mock()
    monkeypatch.setattr(guard.subprocess, "Popen", launch)
    (tmp_path / "STOP").touch()
    assert guard.supervise(args) == 1
    launch.assert_not_called()
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "cancelled"
    args.output = tmp_path / "second"
    ready = guard.Card(2, 52, 22000, 1, 0)
    hot = guard.Card(2, 82, 19000, 80, 1)
    snapshots = iter([[ready], [ready], [hot]])
    monkeypatch.setattr(guard, "snapshot", lambda _: next(snapshots))
    monkeypatch.setattr(guard, "pick_idle", lambda *_: ready)
    monkeypatch.setattr(guard, "device_uuid", lambda _: "GPU-b")
    child = launch.return_value
    child.poll.return_value = None
    child.pid = 1234
    kill = Mock()
    monkeypatch.setattr(guard.os, "killpg", kill)
    assert guard.supervise(args) == 1
    kill.assert_called_once_with(1234, guard.signal.SIGTERM)
    assert json.loads((args.output / "status.json").read_text())["reason"] == "thermal"
