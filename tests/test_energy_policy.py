# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import json
import random

import pytest

from snngrow.training import CIFARData, OnlineEnergyScheduler, Trainer, plan_training_energy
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


def test_measured_validation_changes_cost_and_policy(tmp_path):
    rows = _runs()
    for r in rows[3:]:
        epoch, = r["results"]["graph_sgd"]
        epoch["validation"].update(energy_J=30., peak_reserved_MiB=48.)
        epoch["total_J"] = 46.
    base = plan_training_energy(rows, expected_steps=40)
    assert base["chosen"] == "graph_sgd"
    assert base == plan_training_energy(rows, expected_steps=40, expected_validations=0)
    assert base["candidates"]["graph_sgd"]["validation_mib"] == 0
    plan = plan_training_energy(rows, expected_steps=40, expected_validations=2, max_slowdown=.5)
    assert plan["chosen"] == "saved"
    assert plan["validation_window"] == dict(batches=4, samples=16, full_split=False)
    graph = plan["candidates"]["graph_sgd"]
    assert graph["energy_J"] == 16 * 10 + 8 + 2 * 30
    assert graph["active_seconds"] == 3 * 10 + 2 + 2 * 4
    assert graph["wall_seconds"] == pytest.approx(6.001 * 12 + 2)
    assert graph["peak_mib"] == graph["validation_mib"] == 48.
    assert graph["train_mib"] == 12 and graph["setup_mib"] == 32
    files = []
    for i, row in enumerate(rows):
        f = tmp_path / f"run{i}.json"
        f.write_text(json.dumps(row))
        files.append(str(f))
    output = tmp_path / "plan.json"
    main([*files, "--expected-steps", "40", "--expected-validations", "2",
          "--validation-budget-mib", "47", "--output", str(output)])
    limited = json.loads(output.read_text())
    assert limited["chosen"] == "saved" and limited["pareto"] == ["saved"]
    assert limited["candidates"]["graph_sgd"]["exceeded"] == ["validation_mib"]


def test_full_validation_with_tail_and_legacy_unknown_split():
    rows = _runs()
    for report in rows:
        report.update(val_size=15, eval_batches=0)
        epoch, = next(iter(report["results"].values()))
        epoch["validation"]["samples"] = 15
    opts = dict(expected_steps=4, expected_validations=3)
    plan = plan_training_energy(rows, **opts)
    assert plan["validation_window"] == dict(batches=4, samples=15, full_split=True)
    assert plan["candidates"]["saved"]["energy_J"] == 23
    for report in rows:
        for field in ("profile", "neuron", "cnf", "val_size"):
            del report[field]
    assert plan_training_energy(rows, **opts)["validation_window"]["full_split"] is None
    for report in rows:
        report["epochs"] = 2
        epochs, = report["results"].values()
        epochs.append(deepcopy(epochs[0]))
        epochs[1]["train"].pop("graph_setup", None)
        epochs[1]["validation"]["samples"] = 16
    assert plan_training_energy(rows, expected_steps=4)["validation_window"] is None
    with pytest.raises(ValueError, match="inconsistent validation window"):
        plan_training_energy(rows, **opts)


def test_validation_projection_uses_each_launch_before_reducing():
    rows = _runs()
    for i, report in enumerate(rows):
        report["epochs"] = 2
        epochs, = report["results"].values()
        epochs.append(deepcopy(epochs[0]))
        epochs[1]["train"].pop("graph_setup", None)
        for j, epoch in enumerate(epochs):
            tr, val = epoch["train"], epoch["validation"]
            tr["energy_J"] = (10., 100., 30.)[i % 3]
            val["energy_J"] = (100., 10., 30.)[i % 3] + 2 * j
            val["peak_reserved_MiB"] = 64 if i == 2 and j else 16
            epoch["total_J"] = tr["energy_J"] + val["energy_J"]
    cfg = dict(expected_steps=8, expected_validations=2)
    plan = plan_training_energy(rows, **cfg)
    saved, graph = (plan["candidates"][name] for name in ("saved", "graph_sgd"))
    assert saved["range_J"] == [122., 222.]
    assert saved["energy_J"] == 222. and graph["energy_J"] == 230.
    assert saved["maxima"]["validation_mib"] == saved["peak_mib"] == 64
    assert graph["active_seconds"] == 2 * 3 + 2 + 2 * 4
    assert plan_training_energy(rows, **cfg, validation_budget_mib=32)["chosen"] == "graph_sgd"
    for limit in (dict(energy_budget_j=221), dict(active_budget_s=15.9),
                  dict(wall_budget_s=24), dict(validation_budget_mib=15)):
        with pytest.raises(ValueError, match="no measured"):
            plan_training_energy(rows, **cfg, **limit)


def test_pareto_and_overlap_only_for_feasible_candidates():
    rows = _runs(("saved", "replay", "graph_sgd"))
    for report in rows[3:6]:
        tr = report["results"]["replay"][0]["train"]
        tr["active_seconds"] = 3.9
    rows[3]["results"]["replay"][0]["train"]["energy_J"] = 20.
    rows[3]["results"]["replay"][0]["total_J"] = 21.
    p = plan_training_energy(rows, expected_steps=4)
    assert p["chosen"] == "replay"
    assert p["energy_overlap"] == ["saved"]
    assert p["pareto"] == ["replay"]
    p = plan_training_energy(rows, expected_steps=4, train_budget_mib=9)
    assert p["energy_overlap"] == []
    assert p["pareto"] == ["replay"]
    p = plan_training_energy(rows, expected_steps=40)
    assert p["pareto"] == ["replay", "graph_sgd"]


@pytest.mark.parametrize("n,budget", [(True, None), (1.5, None), (-1, None), (0, 12),
                                       (1, float("inf")), (1, -2), (1, False)])
def test_invalid_validation_projection(n, budget):
    with pytest.raises(ValueError):
        plan_training_energy(_runs(), expected_steps=8, expected_validations=n,
                             validation_budget_mib=budget)


def _load_runs(saved=(.7, .95, 1., 1.05), replay=(.94, .98, 1.07, 1.08)):
    reports = []
    for name, loads in (("saved", saved), ("replay", replay)):
        for i, ms in enumerate(loads):
            r = _trial(name, i)
            r["results"][name][0]["train"]["load_ms"] = 4 * ms
            reports.append(r)
    return reports


def test_match_training_load_and_cli(tmp_path):
    rows = _load_runs()
    for report in rows:
        report["collation"] = "native_pinned"
    for report in rows[4:7]:
        epoch, = report["results"]["replay"]
        epoch["train"]["energy_J"] = 26
        epoch["total_J"] = 27
    base = plan_training_energy(rows, expected_steps=4)
    assert base["trials"] == 4
    assert base["load"]["common_range_ms"] == [.94, 1.05]
    p = plan_training_energy(rows, expected_steps=4, target_load_ms=1, expected_validations=2)
    assert p["trials"] == 3 and p["chosen"] == "saved"
    assert p["load"]["tolerance_ms"] == .1
    assert p["load"]["policies"]["replay"]["matched_range_ms"] == [.94, 1.07]
    assert p["load"]["policies"]["replay"]["in_window"] == 4
    assert p["load"]["policies"]["saved"]["in_window"] == 3
    assert p["candidates"]["replay"]["energy_J"] == 28
    assert p["stability"]["wins"] == {"saved": p["stability"]["draws"], "replay": 0}
    files = []
    for i, report in enumerate(rows):
        f = tmp_path / f"trial{i}.json"
        f.write_text(json.dumps(report))
        files.append(str(f))
    out = tmp_path / "plan.json"
    main([*reversed(files), "--match", "collation=native_pinned",
          "--expected-steps", "4", "--target-load-ms", "1",
          "--load-tolerance-ms", ".1", "--expected-validations", "2", "--output", str(out)])
    assert json.loads(out.read_text()) == p


def test_match_keeps_bracketing_trials_and_window_caps():
    rows = _load_runs((.90, 1.03, 1.4, 1.5), (.90, 1.01, 1.02, 1.03))
    epoch, = rows[-1]["results"]["replay"]
    epoch["train"]["energy_J"] = 200.
    epoch["total_J"] = 201.
    p = plan_training_energy(rows, expected_steps=4, target_load_ms=1., energy_budget_j=35.)
    replay = p["load"]["policies"]["replay"]
    assert replay["matched_range_ms"] == [.9, 1.01] and p["trials"] == 2
    assert p["chosen"] == "saved"
    assert p["candidates"]["replay"]["energy_J"] == 15.
    assert p["candidates"]["replay"]["maxima"]["energy_J"] == 200.
    assert p["stability"]["wins"] == {"saved": p["stability"]["draws"]}


def test_load_matching_preserves_graph_startup_and_validation_caps():
    rows = _runs()
    for r, load in zip(rows, (.9, 1.02, 1.3, .9, 1.01, 1.1)):
        epoch, = next(iter(r["results"].values()))
        epoch["train"]["load_ms"] = 4 * load
    rows[-1]["results"]["graph_sgd"][0]["validation"]["peak_reserved_MiB"] = 80.
    opts = dict(expected_steps=40, expected_validations=3, target_load_ms=1.)
    state = random.getstate()
    p = plan_training_energy(rows, **opts)
    assert state == random.getstate()
    assert p["shortlist"] == ["graph_sgd"]
    assert p["candidates"]["graph_sgd"]["energy_J"] == 16 * 10 + 8 + 3
    assert p["candidates"]["graph_sgd"]["active_seconds"] == 3 * 10 + 2 + 3 * 4
    capped = plan_training_energy(rows, **opts, validation_budget_mib=64)
    assert capped["shortlist"] == ["saved"]
    assert capped["candidates"]["graph_sgd"]["exceeded"] == ["validation_mib"]


def test_load_matching_balances_unequal_trials_and_inclusive_decimal_radius():
    rows = _load_runs((.7, .82), (.79, .84, .81))
    with pytest.raises(ValueError, match="equal"):
        plan_training_energy(rows, expected_steps=4)
    p = plan_training_energy(rows, expected_steps=4, target_load_ms=.8, load_tolerance_ms=.1)
    assert p["trials"] == 2
    assert p["load"]["policies"]["replay"]["matched_range_ms"] == [.79, .81]
    assert p["load"]["policies"]["replay"]["excluded"] == 1
    assert p["shortlist"] == ["saved", "replay"]
    assert p["chosen"] == "replay"


def test_zero_load_and_out_of_window_integrity():
    rows = _load_runs((0., 0., 1.), (0., 0., .5))
    args = dict(expected_steps=4, target_load_ms=0.)
    p = plan_training_energy(rows, **args)
    assert p["trials"] == 2 and p["load"]["tolerance_ms"] == 0.
    rows[-1]["results"]["replay"][0]["train"]["input_sha256"] = "f"*64
    with pytest.raises(ValueError, match="input streams"):
        plan_training_energy(rows, **args)


def test_load_across_epochs_and_uncertain_selection():
    rows = _load_runs((1., 1., 1.), (1., 1., 1.))
    for i, report in enumerate(rows):
        report["epochs"] = 2
        epochs, = report["results"].values()
        epochs.append(deepcopy(epochs[0]))
        for j, epoch in enumerate(epochs):
            tr = epoch["train"]
            tr["load_ms"] = 2 + 4 * j
            if i < 3:
                tr["energy_J"] = (4., 13., 22.)[i]
                epoch["total_J"] = tr["energy_J"] + 1.
            epoch["validation"]["load_ms"] = 80
    args = dict(expected_steps=4, target_load_ms=1., load_tolerance_ms=0.)
    p = plan_training_energy(rows, **args)
    assert p == plan_training_energy(rows[::-1], **args)
    assert p["chosen"] == "saved" and p["load"]["common_range_ms"] == [1., 1.]
    assert min(p["stability"]["wins"].values()) > 0
    assert sum(p["stability"]["wins"].values()) == p["stability"]["draws"]


def test_load_unavailable_or_no_common_support():
    old = _runs()
    assert plan_training_energy(old, expected_steps=4)["load"]["common_range_ms"] is None
    with pytest.raises(ValueError, match="load_ms"):
        plan_training_energy(old, expected_steps=4, target_load_ms=.5)
    rows = _load_runs((1., 1.1), (1.2, 1.3))
    assert plan_training_energy(rows, expected_steps=4)["load"]["common_range_ms"] is None
    with pytest.raises(ValueError, match="range"):
        plan_training_energy(rows, expected_steps=4, target_load_ms=1.2, load_tolerance_ms=.5)
    with pytest.raises(ValueError, match="window"):
        plan_training_energy(_load_runs(), expected_steps=4, target_load_ms=1, load_tolerance_ms=.04)
    with pytest.raises(ValueError, match="window"):
        plan_training_energy(_load_runs(), expected_steps=4, target_load_ms=.99, load_tolerance_ms=.06)


@pytest.mark.parametrize("x,r", [(False, .1), (-1, .1), (float("nan"), 0.), (1, -1),
                                (1, True), (1, float("inf")), (None, .1)])
def test_invalid_load_request(x, r):
    with pytest.raises(ValueError):
        plan_training_energy(_load_runs(), expected_steps=4, target_load_ms=x, load_tolerance_ms=r)


@pytest.mark.parametrize("x", [True, float("nan"), -1., "4", 4001])
def test_invalid_train_load_cost(x):
    rows = _load_runs()
    rows[0]["results"]["saved"][0]["train"]["load_ms"] = x
    with pytest.raises(ValueError):
        plan_training_energy(rows, expected_steps=4, target_load_ms=1.)


def test_distinguish_legacy_and_current_collation():
    old = _load_runs()
    numpy = [dict(r, collation="numpy") for r in old]
    native = [dict(r, collation="native_pinned") for r in old]
    for reports in (old + native, numpy + native):
        with pytest.raises(ValueError, match="collation"):
            plan_training_energy(reports, expected_steps=4, target_load_ms=1.)
    p = plan_training_energy(old + numpy + native, expected_steps=4, target_load_ms=1.,
                             workload={"collation": "native_pinned"})
    assert p["trials"] == 3 and p["measured_workload"]["collation"] == "native_pinned"
    with pytest.raises(ValueError, match="no matching"):
        plan_training_energy(old, expected_steps=4, workload={"collation": "numpy"})
    tv = [dict(r, cifar_loader="torchvision", collation="torchvision") for r in old]
    assert plan_training_energy(tv, expected_steps=4)["options"]["cifar_loader"] == "torchvision"


@pytest.mark.parametrize("collation,loader,workers", [
    ("unknown", "batch", 0), ("native_pinned", "batch", 2), (None, "batch", 0),
    ("torchvision", "batch", 0), ("native_pinned", "torchvision", 0), ("numpy", "torchvision", 0),
])
def test_collation_consistency(collation, loader, workers):
    rows = [dict(r, collation=collation, cifar_loader=loader, workers=workers) for r in _load_runs()]
    with pytest.raises(ValueError, match="collation"):
        plan_training_energy(rows, expected_steps=4)


def test_online_hysteresis_preference_and_actual_current(monkeypatch):
    import snngrow.training.energy as energy

    rows = _load_runs((.9, 1., 1.1), (.9, 1., 1.1))
    request = dict(current="saved", load_ms=48., updates=48)
    plan = plan_training_energy(rows, expected_steps=4, target_load_ms=1.)
    assert plan["chosen"] == "replay"
    # No per-window bootstrap, report reparsing or mutation of calibration data.
    scheduler = OnlineEnergyScheduler(rows, expected_steps=4, min_saving=.25)
    margin = OnlineEnergyScheduler(rows, expected_steps=4, min_saving=.26)
    monkeypatch.setattr(energy, "_stability", lambda *a: pytest.fail("bootstrap"))
    monkeypatch.setattr(energy, "_measurements", lambda *a: pytest.fail("reparse"))
    rows.clear()
    assert scheduler.common_range_ms == [.9, 1.1]
    initial = scheduler.observe(**dict(request, current=None))
    assert initial["chosen"] == plan["chosen"] and initial["options"] == plan["options"]
    assert initial["reason"] == "initial"
    first = scheduler.observe(**request)
    assert first["reason"] == "pending" and first["preferred"] == "replay"
    assert first["chosen"] == "saved" and not first["options"]["memory_efficient"]
    second = scheduler.observe(**request)
    assert second["reason"] == "switch" and second["votes"] == 2
    assert second["options"] == plan["options"]
    assert scheduler.observe(**request)["reason"] == "pending"  # switch not applied
    assert scheduler.observe(**dict(request, current="replay"))["reason"] == "keep"
    assert scheduler.observe(**request)["votes"] == 1
    assert margin.observe(**request)["reason"] == "margin"


def test_online_missing_measurement_or_infeasible_budget_resets_votes():
    rows = _load_runs((1., 1.1), (1., 1.1))
    schedule = OnlineEnergyScheduler(rows, expected_steps=4)
    event = dict(current="saved", load_ms=4, updates=4)
    for extra, reason in ((dict(load_ms=4.8), "unmatched_load"),
                          (dict(train_budget_mib=7), "over_budget")):
        assert schedule.observe(**event)["reason"] == "pending"
        decision = schedule.observe(**dict(event, **extra))
        assert decision["reason"] == reason and decision["chosen"] is decision["options"] is None
    assert schedule.observe(**event)["reason"] == "pending"
    assert schedule.observe(**event, train_budget_mib=10)["reason"] == "budget"
    assert schedule.observe(**event)["reason"] == "pending"
    no_overlap = OnlineEnergyScheduler(_load_runs((1., 1.1), (1.2, 1.3)), expected_steps=4)
    assert no_overlap.common_range_ms is None
    assert no_overlap.observe(**event)["reason"] == "unmatched_load"


def test_online_graph_caps_and_immediate_slowdown():
    rows = _runs()
    for report in rows:
        next(iter(report["results"].values()))[0]["train"]["load_ms"] = 4.
    load = dict(load_ms=4, updates=4)
    scheduler = OnlineEnergyScheduler(rows, expected_steps=40, confirmations=8,
                                      setup_budget_mib=32, min_saving=.9)
    speed = scheduler.observe(**load, current="saved")
    assert speed["reason"] == "slowdown" and speed["chosen"] == "graph_sgd"
    assert speed["projected_J"] == 168.
    assert scheduler.observe(**load, current="graph_sgd", setup_budget_mib=30)["chosen"] == "saved"
    tight = OnlineEnergyScheduler(rows, expected_steps=40, setup_budget_mib=31)
    assert tight.observe(**load, current="graph_sgd", setup_budget_mib=40)["reason"] == "budget"
    with pytest.raises(ValueError):
        scheduler.observe(**load, current="saved", validation_budget_mib=10)


@pytest.mark.parametrize("args", [
    dict(confirmations=False), dict(confirmations=0), dict(min_saving=-1),
    dict(min_saving=1.01), dict(min_saving=float("nan")), dict(load_tolerance_ms=-1),
])
def test_invalid_online_calibration(args):
    with pytest.raises(ValueError):
        OnlineEnergyScheduler(_load_runs(), expected_steps=4, **args)


def test_invalid_online_load():
    with pytest.raises(ValueError, match="load_ms"):
        OnlineEnergyScheduler(_runs(), expected_steps=4)
    schedule = OnlineEnergyScheduler(_load_runs(), expected_steps=4)
    for invalid in (dict(load_ms=float("inf")), dict(load_ms=-1), dict(updates=0),
                    dict(updates=True), dict(current="graph_sgd")):
        with pytest.raises(ValueError):
            schedule.observe(**dict(dict(load_ms=4, updates=4, current="saved"), **invalid))


def test_online_cli_and_prefetch(tmp_path):
    rows = _load_runs((.95, 1.05), (.95, 1.05))
    async_rows = [dict(r, async_prefetch=True) for r in rows]
    with pytest.raises(ValueError, match="async_prefetch"):
        OnlineEnergyScheduler(rows + async_rows, expected_steps=4)
    with pytest.raises(ValueError, match="async_prefetch"):
        plan_training_energy([dict(r, async_prefetch=1) for r in rows], expected_steps=4)
    files = []
    for i, report in enumerate(rows + async_rows):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(report))
        files.append(str(path))
    opts = [*files, "--expected-steps", "4"]
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps([dict(current="saved", updates=4, load_ms=4)] * 3))
    replay = ["--online-trace", str(trace), "--confirmations", "3", "--min-saving", ".04"]
    out = tmp_path / "result.json"
    main([*opts, "--match", "async_prefetch=true", *replay, "--output", str(out)])
    result = json.loads(out.read_text())
    assert result["common_range_ms"] == [.95, 1.05]
    assert [d["reason"] for d in result["decisions"]] == ["pending", "pending", "switch"]
    assert all(d["options"]["async_prefetch"] for d in result["decisions"])
    for invalid in (["--confirmations", "1"], [*replay, "--target-load-ms", "1"]):
        with pytest.raises(SystemExit):
            main([*opts, *invalid])
