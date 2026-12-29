# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tools.cifar_progress import read_progress


def test_waiting_heartbeat_and_completed_epochs(tmp_path):
    status = tmp_path / "status.json"
    status.write_text(json.dumps(dict(status="waiting", time=1, cards=[])))
    data = read_progress(tmp_path, now=10)
    assert data["cifar10"]["epoch"] == data["cifar100"]["optimizer_steps"] == 0
    assert not data["stale"] and read_progress(tmp_path, now=110)["stale"]

    status.write_text(json.dumps(dict(status="running", time=2, stage="cifar10-train")))
    run = tmp_path / "cifar10"
    run.mkdir()
    row = dict(epoch=1, dataset="cifar10", fake=False, limited=False, best_top1=30.,
               train=dict(loss=2., samples=45000, optimizer_steps=704, skipped_steps=0),
               eval=dict(top1=30.))
    path = run / "metrics.jsonl"
    path.write_text(json.dumps(row) + "\n" + '{"epoch": 2')
    assert read_progress(tmp_path, now=4)["cifar10"]["train_samples"] == 45000
    path.write_text(json.dumps(dict(row, limited=True)) + "\n")
    with pytest.raises(ValueError, match="limited"):
        read_progress(tmp_path)


def test_testset_and_interruption(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps(dict(status="interrupted",
                                                           time=1, reason="thermal")))
    report = dict(dataset="cifar100", split="test", samples=10000, split_size=10000,
                  eval=dict(packed=dict(top1=70.)))
    path = tmp_path / "cifar100-test.json"
    path.write_text(json.dumps(report) + "\n")
    out = read_progress(tmp_path, now=500)
    assert out["reason"] == "thermal" and not out["stale"]
    assert out["cifar100"]["test"]["packed"] == 70.
    path.write_text(json.dumps(dict(report, samples=512)) + "\n")
    with pytest.raises(ValueError, match="complete test"):
        read_progress(tmp_path)
