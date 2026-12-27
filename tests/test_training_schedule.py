# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes, calibrate_training_graph
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.training_schedule import _compare_eager, _measure, _rescore, _select
from snngrow.training import cifar as train_cifar


def test_short_runs_skip_only_cold_unbudgeted_probes():
    from snngrow.experimental.training_schedule import _probe_limit

    for policy in ("auto", "dynamic"):
        for steps in (1, _probe_limit()):
            runner = train_cifar._GraphRunner(object(), "off", policy, expected_steps=steps)
            assert not runner.prepare(None, None, None)
            assert runner.policy == "eager" and runner.monitor is None
            assert runner.report["skipped"] == "short_horizon"
            assert runner.report["repeats"] == 0 and not runner.report["candidates"]
            assert runner.report["expected_steps"] == steps
            assert not runner.prepare(None, None, None)
        for kwargs in ({"force_profile": True}, {"budget": 8192}):
            assert not train_cifar._GraphRunner(object(), "off", policy, 1, **kwargs).defer
        assert not train_cifar._GraphRunner(object(), "off", policy, _probe_limit() + 1).defer


def test_payback_includes_selection_and_live_capture():
    from snngrow.experimental.training_schedule import _payback

    row = dict(policy="graph", gain_us=40.)
    report = dict(chosen=row, expected_steps=10)
    _payback(report, selection_us=800., capture_us=200.)
    assert report["projected_savings_us"] == -600.
    assert report["total_break_even_steps"] == 25
    _payback(report, selection_us=10., capture_us=200.)
    assert report["projected_savings_us"] == 190.
    assert report["total_break_even_steps"] == 6
    row["gain_us"] = -1.
    _payback(report, selection_us=20., capture_us=200.)
    assert report["total_break_even_steps"] is None


def test_short_resume_recomputes_winner_and_checks_free_memory(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from snngrow.experimental import training_schedule as schedule

    rows = [dict(policy=k, samples_us=[t] * 5, setup_us=setup, peak_bytes=m, timing_group=0)
            for k, t, setup, m in (("eager", 100, 0, 500), ("graph", 50, 250, 600),
                                    ("sgd", 60, 250, 550))]
    report = dict(profile="key", version=1, candidates=rows, repeats=5, budget_bytes=None,
                  timing_groups=[["eager", "graph", "sgd"]], chosen=rows[2])
    monkeypatch.setattr(schedule, "_execution_key", lambda *args: "key")
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1024, 2048))

    def run(prior, steps=20):
        return schedule._reuse_or_defer(None, None, SimpleNamespace(device=0),
                                        None, False, prior, steps)

    assert run(report)["chosen"]["policy"] == "graph"
    assert run(report, 1)["chosen"]["policy"] == "eager"
    assert run(report, 1)["reused"]
    for invalid in (dict(report, profile="different"), dict(report, budget_bytes=1),
                    dict(report, timing_groups=[["eager", "graph", "sgd", "eager"]])):
        assert run(invalid)["skipped"] == "short_horizon"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (599, 2048))
    assert not run(report)["reused"]
    assert run(report)["candidates"] == []


def test_graph_budget_and_setup_cost():
    rows = [dict(policy=k, peak_bytes=m, estimated_step_us=t)
            for k, m, t in (("graph", 240, 47), ("sgd", 280, 46.5), ("eager", 150, 60))]
    assert _select(rows, None) == (rows[0], True)
    assert _select(rows, 239) == (rows[2], True)
    assert _select(rows, 0) == (rows[2], False)
    with pytest.raises(RuntimeError):
        _select([], None)


def test_short_horizon_and_unstable_speedup():
    def compare(samples, setup, expected, paired=True):
        base = dict(policy="eager", peak_bytes=500, median_us=100, samples_us=[100] * 5,
                    setup_us=0, estimated_step_us=100, timing_group=0, mad_us=0)
        graph = dict(policy="graph", peak_bytes=400, median_us=sorted(samples)[2],
                     samples_us=samples, setup_us=setup, timing_group=int(not paired), mad_us=20)
        graph["estimated_step_us"] = graph["median_us"] + setup / expected
        _compare_eager([base, graph], expected)
        return base, graph

    short = compare([65, 67, 66, 70, 71], 330, 3)
    long = compare([65, 67, 66, 70, 71], 330, 300)
    assert short[1]["break_even_steps"] == long[1]["break_even_steps"] == 10
    assert _select(short, None) == (short[0], True)
    assert _select(long, None) == (long[1], True)
    noisy = compare([60, 75, 96, 110, 150], 1, 100)
    assert noisy[1]["paired_eager"] and not noisy[1]["reliable_gain"]
    assert _select(noisy, None) == (noisy[0], True)
    # Do not reject the only graph that fits a hard memory constraint.
    assert _select(noisy, 450) == (noisy[1], True)
    slower = compare([102] * 5, 1, 100, paired=False)
    assert not slower[1]["paired_eager"] and slower[1]["break_even_steps"] is None
    assert _select(slower, None) == (slower[0], True)


def test_rescore_reuses_samples_not_the_old_winner():
    rows = [dict(policy=k, samples_us=[t] * 5, setup_us=setup, peak_bytes=m, timing_group=0)
            for k, t, setup, m in (("eager", 100, 0, 500), ("graph", 80, 1000, 400),
                                    ("sgd", 81, 1000, 600))]
    report = dict(profile="key", version=1, candidates=rows, repeats=5, budget_bytes=None,
                  timing_groups=[["eager", "graph", "sgd"]], chosen=rows[2])
    saved = copy.deepcopy(report)
    long = _rescore(report, "key", 500, 5, None)
    assert long["reused"] and long["chosen"]["policy"] == "graph"
    assert long["chosen"]["estimated_step_us"] == 82
    short = _rescore(long, "key", 20, 5, None)
    assert short["chosen"]["policy"] == "eager"
    assert report == saved
    for changed in (None, {}, dict(report, version=0), dict(report, profile="different"),
                    dict(report, candidates=rows[:2]), dict(report, rejected=["sgd"]),
                    dict(report, repeats=2)):
        assert _rescore(changed, "key", 500, 5, None) is None
    assert _rescore(report, "key", 500, 5, 400) is None
    rows[2]["samples_us"][0] = float("nan")
    assert _rescore(report, "key", 500, 5, None) is None


def test_compact_pool_rebuild_excludes_search_only_with_an_applicable_plan():
    # The full search was paid for in disposable probes. On a 320-step
    # horizon charging it again can hide an otherwise profitable graph.
    rows = [dict(policy=k, samples_us=[t] * 5, setup_us=setup, peak_bytes=m << 20, timing_group=0)
            for k, t, setup, m in (("eager", 29502, 0, 500), ("graph", 27596, 513399, 550),
                                    ("sgd", 28016, 517004, 600))]
    report = dict(profile="key", version=1, candidates=rows, repeats=5, budget_bytes=None,
                  timing_groups=[["eager", "graph", "sgd"]], chosen=rows[0])
    legacy = _rescore(report, "key", 320, 5, None)
    assert legacy["chosen"]["policy"] == "eager"
    hint = dict(profile="a" * 64, seed_bytes=40 << 20, baseline_bytes=48 << 20)
    rows[1].update(pool_plan=hint, reuse_stats=dict(pool_search_us=310000,
                   pool_seed_bytes=40 << 20, pool_trials=[[0, 48 << 20], [40 << 20, 44 << 20]]))
    saved = copy.deepcopy(report)
    reused = _rescore(report, "key", 320, 5, None)
    assert reused["chosen"]["policy"] == "graph"
    assert reused["chosen"]["setup_us"] == 513399
    assert reused["chosen"]["rebuild_us"] == 203399
    assert reused["chosen"]["estimated_step_us"] == 27596 + 203399 / 320
    assert reused["chosen"]["break_even_steps"] == 107
    assert _rescore(reused, "key", 40, 5, None)["chosen"]["policy"] == "eager"
    assert report == saved
    for invalid in (None, {}, dict(hint, seed_bytes=-5), dict(hint, baseline_bytes=1)):
        rows[1]["pool_plan"] = invalid
        assert _rescore(report, "key", 320, 5, None)["chosen"]["policy"] == "eager"
    rows[1]["pool_plan"] = hint
    for invalid in (-1, True, float("nan"), 600000):
        rows[1]["reuse_stats"]["pool_search_us"] = invalid
        assert _rescore(report, "key", 320, 5, None)["chosen"]["policy"] == "eager"


@pytest.mark.parametrize("hint", [None, {"profile": "sgd"}])
def test_runner_uses_the_new_candidate_pool_plan(monkeypatch, hint):
    previous = {"profile": "graph"}
    actions = []
    chosen = {"policy": "sgd"}
    if hint is not None:
        chosen["pool_plan"] = hint
    monkeypatch.setattr(train_cifar, "calibrate_training_graph",
                        lambda *a, **k: dict(chosen=chosen, fits_budget=True))
    monkeypatch.setattr(train_cifar, "PackedTrainingGraph",
                        lambda *a, **k: actions.append(k) or object())
    runner = train_cifar._GraphRunner(object(), "bf16", policy="auto", compact_pool=True,
                                      pool_plan=previous)
    opt = object()
    assert runner.prepare(opt, None, None) and runner.prepare(opt, None, None)
    assert actions == [dict(amp_dtype=torch.bfloat16, optimizer=opt,
                            compact_pool=True, pool_plan=hint or previous)]


def test_probe_rotation_and_amortization(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    probes = [(dict(policy=k, samples_us=[], setup_us=120), lambda k=k: calls.append(k))
              for k in ("eager", "graph", "sgd")]
    rows = _measure(probes, 3, 12, 0)
    assert calls == ["eager", "graph", "sgd",
                     "graph", "sgd", "eager",
                     "sgd", "eager", "graph"]
    for row in rows:
        assert row["timing_group"] == 0 and len(row["samples_us"]) == 3
        assert row["estimated_step_us"] == row["median_us"] + 10


def test_policy_cli_flags(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for switches, expected in (([], "eager"), (["--training-graph"], "graph"),
                               (["--graph-policy", "auto"], "auto"),
                               (["--graph-policy", "sgd"], "sgd")):
        args, _ = train_cifar._arguments(switches)
        assert args.graph_policy == expected
        assert args.training_graph == (expected != "eager")
    for flags in (["--device", "cpu"], ["--amp", "fp16"], ["--training-graph"]):
        with pytest.raises(SystemExit):
            train_cifar._arguments(["--graph-policy", "sgd", *flags])


gpu = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                         reason="packed CUDA graph calibration required")


@gpu
def test_calibration_preserves_live_training_state():
    with torch.cuda.stream(torch.cuda.Stream()):
        model = PackedResNet((1, 1), widths=(8, 16), small_stem=True, sew="ADD",
                             device="cuda", num_classes=10)
        opt = torch.optim.SGD(model.parameters(), lr=.003, momentum=.9)
        x = PackedSpikes.from_bool(torch.rand(2, 3, 3, 8, 8, device="cuda") < .4)
        y = torch.arange(3, device="cuda")
        model(x).sum().backward()
        opt.step()
        saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
        grads = [p.grad.clone() for p in model.parameters()]
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        report = calibrate_training_graph(model, opt, x, y, expected_steps=1, repeats=5)
        assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
        assert {r["policy"] for r in report["candidates"]} == {"graph", "sgd", "eager"}
        assert report["repeats"] == 2 and report["calibration_us"] > 0
        assert not report["reused"]
        prior = copy.deepcopy(report)
        reused = calibrate_training_graph(model, opt, x, y, expected_steps=2,
                                          repeats=2, previous=prior)
        assert reused["reused"] and reused["expected_steps"] == 2 and prior == report
        assert reused["profile"] == report["profile"]
        assert [r["samples_us"] for r in reused["candidates"]] == [
            r["samples_us"] for r in report["candidates"]]
        assert sorted(p for group in report["timing_groups"] for p in group) == ["eager", "graph", "sgd"]
        for row in report["candidates"]:
            assert len(row["samples_us"]) == 2 and row["mad_us"] >= 0
            assert row["policy"] in report["timing_groups"][row["timing_group"]]
            assert row["estimated_step_us"] == row["median_us"] + row["setup_us"]
            assert row["peak_bytes"] >= row["peak_allocated_bytes"] > 0
        torch.testing.assert_close((model.state_dict(), opt.state_dict()), saved, atol=0, rtol=0)
        torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=0, rtol=0)


@gpu
@pytest.mark.parametrize("policy", ["auto", "sgd"])
def test_execution_resume_keeps_tail_and_scheduler(tmp_path, policy):
    pytest.importorskip("torchvision")
    flags = ["--fake", "--device", "cuda", "--profile", "tiny", "--deterministic-cudnn",
             "--val-size", "59", "--batch-size", "2", "--steps", "2", "--epochs", "2",
             "--max-eval-batches", "1", "--seed", "214", "--lr", ".004"]
    train_cifar.main([*flags, "--output", str(tmp_path / "ref")])
    out = tmp_path / policy
    force = ["--reprofile-execution"] if policy == "auto" else []
    first = train_cifar.main([*flags, *force, "--graph-policy", policy, "--output", str(out),
                              "--stop-after", "1"])
    second = train_cifar.main(["--resume", str(out / "last.pt")])
    if policy == "auto":
        assert not first["execution_calibration"]["reused"]
        assert second["execution_calibration"]["reused"]
    for result in (first, second):
        stats = result["train"]
        assert stats["optimizer_steps"] == 3 and stats["skipped_steps"] == 0
        assert stats["samples"] == 5 and result["eval"]["graph_batches"] == 0
        if policy == "auto":
            assert result["execution_calibration"]["expected_steps"] == 2
        else:
            assert stats["captured_optimizer_steps"] == stats["graph_batches"] == 2
            assert stats["eager_batches"] == 1
    ref, actual = [torch.load(p / "last.pt", map_location="cpu", weights_only=True)
                   for p in (tmp_path / "ref", out)]
    assert actual["config"]["graph_policy"] == policy
    for key in ("model", "optimizer", "scheduler"):
        torch.testing.assert_close(actual[key], ref[key], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("steps,windows,mad,should_retry", [
    (1000, (135., 136.), 2., True),
    (1000, (135., 120.), 2., False),
    (1000, (135., 136.), 10., False),
    (120, (500., 500.), 2., False),
    (200, (126., 127.), 1., False),
])
def test_dynamic_monitor_requires_sustained_profitable_drift(steps, windows, mad, should_retry):
    from snngrow.experimental.training_schedule import _ExecutionMonitor

    monitor = _ExecutionMonitor(steps)
    row = dict(policy="graph", median_us=100., mad_us=mad, setup_us=2000.)
    report = dict(chosen=row, calibration_us=5000., candidates=[row], repeats=5)
    monitor.completed = 17
    observed = monitor._decide(report, [windows[0]] * 8 + [windows[1]] * 8)
    assert observed["median_us"] == list(windows)
    assert observed["remaining_steps"] == steps - 17
    assert observed["reprofile_next_epoch"] is should_retry
    assert monitor.pending is should_retry


@pytest.mark.parametrize("oom", [False, True])
def test_dynamic_reprofile_once_drops_borrowed_gradients(monkeypatch, oom):
    calls = []
    model = torch.nn.Linear(2, 3)
    opt = torch.optim.SGD(model.parameters(), lr=.1)

    def calibrate(*args, **kwargs):
        calls.append(kwargs)
        assert all(p.grad is None for p in model.parameters())
        if len(calls) > 1 and oom:
            raise torch.cuda.OutOfMemoryError("no room for disposable model")
        return dict(chosen=dict(policy="graph" if len(calls) == 1 else "eager"), fits_budget=True)

    monkeypatch.setattr(train_cifar, "calibrate_training_graph", calibrate)
    monkeypatch.setattr(train_cifar, "PackedTrainingGraph", lambda *a, **k: object())
    runner = train_cifar._GraphRunner(model, "off", policy="dynamic", previous={"from": "checkpoint"})
    assert runner.prepare(opt, None, None)
    previous = runner.graph
    runner.monitor.remaining = 600
    runner.monitor.pending = True
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    if oom:
        with pytest.warns(RuntimeWarning, match="Keeping the previous policy"):
            assert runner.prepare(opt, None, None)
    else:
        assert not runner.prepare(opt, None, None)
    assert runner.graph is not previous
    assert runner.policy == ("graph" if oom else "eager")
    assert runner.prepare(opt, None, None) is oom
    assert len(calls) == 2 and calls[0]["previous"] is not None and calls[1]["previous"] is None
    assert calls[1]["expected_steps"] == 600 and runner.monitor.reprofiles == 1
    assert runner.monitor.start() is None


@gpu
def test_dynamic_full_windows_and_eager_tail(tmp_path):
    pytest.importorskip("torchvision")
    flags = ["--fake", "--device", "cuda", "--profile", "tiny", "--deterministic-cudnn",
             "--val-size", "29", "--batch-size", "2", "--steps", "2", "--epochs", "1",
             "--max-eval-batches", "1", "--seed", "216", "--lr", ".004",
             "--graph-policy", "dynamic", "--reprofile-execution", "--output", str(tmp_path / "dynamic")]
    result = train_cifar.main(flags)
    metrics = result["train"]
    assert metrics["optimizer_steps"] == 18 and metrics["samples"] == 35
    assert metrics["eager_batches"] >= 1
    window = metrics["execution_monitor"]
    assert window["policy"] == result["graph_policy"]
    assert len(window["median_us"]) == 2 and min(window["median_us"]) > 0
    assert window["remaining_steps"] == 0 and not window["reprofile_next_epoch"]
    assert "execution_monitor" not in result["eval"]
