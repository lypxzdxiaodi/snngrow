# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json

import pytest

from snngrow.training import CIFARData, Trainer, plan_training_energy
from tools.plan_training_energy import main


def _trial(kind, index=0):
    tr = dict(samples=16, batches=4, updates=4, seconds=6. + index / 1000, active_seconds=4.,
              energy_J=20., peak_allocated_MiB=8., peak_reserved_MiB=16.,
              input_sha256="a"*64, top1=40., loss=2.)
    val = dict(tr, updates=0, input_sha256="b"*64, energy_J=1.)
    if kind == "replay":
        tr.update(energy_J=15., peak_reserved_MiB=9., active_seconds=4.03)
    if kind != "graph_sgd":
        tr.update(backward_ms=5., update_ms=1.)
    else:
        tr.update(step_ms=9., graph_updates=4, eager_updates=0, energy_J=16.,
                  active_seconds=3., peak_reserved_MiB=12.,
                  graph_setup=dict(energy_J=8., seconds=2., peak_reserved_MiB=32.))
    return dict(dtype="FP32", epochs=1, batch=4, dataset="cifar10", model="sew_resnet18",
                source_epoch=8, device_index=0, duty=.55, train_batches=4, eval_batches=4,
                lr=.001, limited=True, seed=123, validation_seed=123, steps=4,
                bn_mode="torch", add_backend="ordered", momentum=.9, weight_decay=.0005,
                encoding="rate", gpu="device", torch="2.6", cupy="13", tf32=False,
                protocol="paced", profile="full", neuron="if", cnf="ADD", val_size=5000,
                source_sha256="c"*64, workers=0, cifar_loader="batch", methods=[kind],
                results={kind: [dict(train=tr, validation=val, total_J=tr["energy_J"]+1)]})


def _runs(kinds=("saved", "graph_sgd")):
    return [_trial(k, i) for k in kinds for i in range(3)]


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
    rows[-1]["results"]["graph_sgd"][0]["total_J"] = 10001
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


def test_select_only_a_unique_measured_workload(tmp_path):
    first = _runs()
    second = _runs(("saved", "replay", "graph_sgd"))
    for r in second:
        r.update(dataset="cifar100", model="spiking_resnet34", batch=8, source_sha256="e"*64)
        row, = next(iter(r["results"].values()))
        row["train"]["samples"] = row["validation"]["samples"] = 32
    all_rows = first + second
    target = dict(dataset="cifar100", model="spiking_resnet34", batch=8,
                  profile="full", neuron="if", cnf="ADD", val_size=5000)
    plan = plan_training_energy(all_rows, workload=target, expected_steps=40, train_budget_mib=10)
    assert plan["chosen"] == "replay" and plan["trials"] == 3
    assert plan["measured_workload"]["source_sha256"] == "e"*64
    assert plan["options"] == dict(memory_efficient=True, graph_policy="eager",
                                  compact_pool=False, cifar_loader="batch")
    Trainer(data=CIFARData(dataset="cifar100", batch_size=8), model="spiking_resnet34",
            **plan["options"])
    assert plan_training_energy(all_rows, workload={"batch": 4}, expected_steps=40)["chosen"] == "graph_sgd"
    for invalid in (None, {"neuron": "if"}, {"model": "sew_resnet34"}, {"batch": 8.},
                    {"device_index": False}, {"batch_size": 4}, {"dataset": "cifar10", "batch": 8}):
        with pytest.raises(ValueError):
            plan_training_energy(all_rows, workload=invalid, expected_steps=40)
    files = []
    for i, r in enumerate(all_rows):
        name = tmp_path / f"run{i}.json"
        name.write_text(json.dumps(r))
        files.append(str(name))
    options = ["--expected-steps", "40", "--train-budget-mib", "10"]
    for key, value in target.items():
        options.extend(("--match", f"{key}={value}"))
    out = tmp_path / "selected.json"
    main([*files, *options, "--output", str(out)])
    assert json.loads(out.read_text()) == plan
    with pytest.raises(SystemExit):
        main([*files, *options, "--match", "batch=4"])


def test_energy_and_duration_limits_include_setup_and_slowest_observation():
    rows = _runs()
    plan = plan_training_energy(rows, expected_steps=4, active_budget_s=4, wall_budget_s=6.01,
                                energy_budget_j=20)
    assert plan["chosen"] == "saved"
    assert plan["candidates"]["graph_sgd"]["wall_seconds"] == pytest.approx(8.001)
    for limit in (dict(energy_budget_j=19), dict(active_budget_s=3.99), dict(wall_budget_s=6.001),
                  dict(active_budget_s=True), dict(energy_budget_j=float("inf")),
                  dict(wall_budget_s=0)):
        with pytest.raises(ValueError):
            plan_training_energy(rows, expected_steps=4, **limit)
    rows[-1]["results"]["graph_sgd"][0]["train"]["graph_setup"]["energy_J"] = 100.
    assert plan_training_energy(rows, expected_steps=40, energy_budget_j=210)["chosen"] == "saved"


def test_disallow_duplicate_trials_even_with_renamed_reports():
    rows = _runs()
    rows[-1] = json.loads(json.dumps(rows[-2]))
    rows[-1]["description"] = "new filename"
    with pytest.raises(ValueError, match="duplicate"):
        plan_training_energy(rows, expected_steps=40)


def test_legacy_report_is_not_a_match_for_unknown_neuron():
    rows = _runs(("saved", "replay"))
    for r in rows:
        for key in ("profile", "neuron", "cnf", "val_size"):
            del r[key]
    assert plan_training_energy(rows, expected_steps=40)["chosen"] == "replay"
    with pytest.raises(ValueError):
        plan_training_energy(rows, workload={"neuron": "if"}, expected_steps=40)


@pytest.mark.parametrize("key,value", [
    ("batch", 0), ("epochs", True), ("bn_mode", "invalid"), ("model", "sew_resnet19"),
    ("tf32", True), ("steps", False), ("duty", float("nan")), ("neuron", "unknown"),
    ("dataset", "unknown"), ("val_size", 50000), ("train_batches", 2),
])
def test_reject_even_identically_invalid_workload(key, value):
    rows = _runs()
    for r in rows:
        r[key] = value
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=2)


def test_check_validation_digest_and_peak_reserved():
    rows = _runs(("saved", "replay", "graph_sgd"))
    run = rows[3]["results"]["replay"][0]
    run["validation"]["input_sha256"] = "d"*64
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=2)
    run["validation"]["input_sha256"] = "b"*64
    run["train"]["peak_reserved_MiB"] = 2.
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=2)


def test_setup_is_charged_once_across_epochs_and_per_launch():
    rows = _runs()
    for report in rows:
        report["epochs"] = 2
        epochs, = report["results"].values()
        second = deepcopy(epochs[0])
        second["train"].pop("graph_setup", None)
        second["train"]["input_sha256"] = "e"*64
        epochs.append(second)
    plan = plan_training_energy(rows, expected_steps=8)
    graph = plan["candidates"]["graph_sgd"]
    assert graph["energy_J"] == 2 * 16 + 8
    assert graph["active_seconds"] == 2 * 3 + 2
    assert graph["wall_seconds"] == pytest.approx(2 * 6.001 + 2)
    assert not graph["exceeded"]
    epochs[-1]["train"]["graph_setup"] = epochs[0]["train"]["graph_setup"]
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=8)


@pytest.mark.parametrize("change", ["method", "phase", "mixed", "missing", "short"])
def test_reject_incomplete_and_inconsistent_reports(change):
    rows = _runs()
    for report in rows:
        epoch, = next(iter(report["results"].values()))
        if change == "method":
            report["methods"] = ["replay"]
        if change == "phase":
            epoch["validation"]["active_seconds"] = float("nan")
        if change == "mixed":
            epoch["train"]["backward_ms"] = 5.
        if change == "missing":
            del report["profile"]
        if change == "short":
            report["train_batches"] += 1
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=8)
