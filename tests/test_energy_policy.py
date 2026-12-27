# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from snngrow.training import CIFARData, Trainer, plan_training_energy
from tools.plan_training_energy import main
from tools.summarize_training_energy import _SETTINGS


def _trial(kind):
    tr = dict(samples=16, batches=4, updates=4, seconds=6., active_seconds=4.,
              energy_J=20., peak_allocated_MiB=8., peak_reserved_MiB=16.,
              input_sha256="a"*64, top1=40., loss=2.)
    val = dict(tr, updates=0, input_sha256="b"*64, energy_J=1.)
    if kind == "saved":
        tr.update(backward_ms=5., update_ms=1.)
    else:
        tr.update(step_ms=9., graph_updates=4, eager_updates=0, energy_J=16.,
                  active_seconds=3., peak_reserved_MiB=12.,
                  graph_setup=dict(energy_J=8., seconds=2., peak_reserved_MiB=32.))
    return dict(dict.fromkeys(_SETTINGS, 1), dtype="FP32", epochs=1, batch=4,
                source_sha256="c"*64, workers=0, cifar_loader="batch",
                results={kind: [dict(train=tr, validation=val, total_J=tr["energy_J"]+1)]})


def _runs():
    return [_trial(k) for k in ("saved", "graph_sgd") for _ in range(3)]


def test_energy_plan_amortizes_and_separates_peak_budgets(tmp_path):
    runs = _runs()
    assert plan_training_energy(runs, expected_steps=4)["chosen"] == "saved"
    cfg = plan_training_energy(runs, expected_steps=40)
    assert cfg["chosen"] == "graph_sgd"
    assert cfg["candidates"]["graph_sgd"]["energy_J"] == 168.
    assert cfg["options"]["graph_policy"] == "sgd"
    Trainer(**cfg["options"])
    Trainer(data=CIFARData(), **plan_training_energy(runs, expected_steps=4)["options"])
    with pytest.raises(TypeError, match="cifar_loader"):
        Trainer(data=CIFARData(cifar_loader="torchvision"), **cfg["options"])
    assert plan_training_energy(runs, expected_steps=40, setup_budget_mib=20)["chosen"] == "saved"
    assert plan_training_energy(runs, expected_steps=4, train_budget_mib=14)["chosen"] == "graph_sgd"
    with pytest.raises(ValueError, match="budgets"):
        plan_training_energy(runs, expected_steps=40, train_budget_mib=14, setup_budget_mib=20)
    files = []
    for i, run in enumerate(runs):
        f = tmp_path / f"{i}.json"
        f.write_text(json.dumps(run))
        files.append(str(f))
    out = tmp_path / "plan.json"
    main([*files, "--expected-steps", "40", "--output", str(out)])
    assert json.loads(out.read_text()) == cfg
    with pytest.raises(SystemExit):
        main([*files, files[0], "--expected-steps", "40"])


def test_noisy_energy_and_speed_floor():
    rows = _runs()
    rows[-1]["results"]["graph_sgd"][0]["train"]["energy_J"] = 10000
    assert plan_training_energy(rows, expected_steps=40)["chosen"] == "graph_sgd"
    for r in rows[3:]:
        r["results"]["graph_sgd"][0]["train"]["active_seconds"] = 4.05
    assert plan_training_energy(rows, expected_steps=40)["chosen"] == "saved"
    assert plan_training_energy(rows, expected_steps=40, max_slowdown=.10)["chosen"] == "graph_sgd"


@pytest.mark.parametrize("change", ["loader", "hash", "count", "tail", "nan", "steps", "seed",
                                    "unbalanced", "trace", "setup", "budget"])
def test_reject_unmatched_or_corrupt_probes(change):
    rows = _runs()
    r = rows[-1]
    tr = r["results"]["graph_sgd"][0]["train"]
    if change == "loader":
        r["cifar_loader"] = "torchvision"
    if change == "hash":
        tr["input_sha256"] = "b"*64
    if change == "count":
        tr["updates"] = 1
    if change == "tail":
        tr["samples"] -= 1
    if change == "nan":
        tr["energy_J"] = float("nan")
    if change == "seed":
        r["seed"] += 1
    if change == "trace":
        r["source_sha256"] = "d"*64
    if change == "unbalanced":
        rows.pop()
    if change == "setup":
        tr["graph_setup"]["energy_J"] = -1.
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=0 if change == "steps" else 100,
                             train_budget_mib=0 if change == "budget" else None)
