# SPDX-License-Identifier: Apache-2.0
"""Board telemetry is exercised without CUDA by a deterministic clock."""
from types import SimpleNamespace

import pytest
import torch

from tools import _board_energy as power
from tools.benchmark_cifar_energy import _order
from tools.benchmark_tile_energy import main, overlap_stats


def test_energy_identities_use_pooled_measurements():
    # Deliberately unequal calls and durations. The median of ratios is not
    # in general the ratio of the total counters.
    a = power.summary([power.record(20, .1, .2, 10000), power.record(5, .2, .6, 45000)], 4)
    b = power.summary([power.record(30, .2, .5, 21000)], 4)
    assert a["pooled"]["mJ_per_call"] == 2200.
    assert a["median_mJ_per_sample"] == 1187.5
    assert a["pooled"]["mean_W"] == pytest.approx(68.75)
    factors = power.ratio(a, b)
    assert factors["energy"] == pytest.approx(2200 / 700)
    assert factors["energy"] == pytest.approx(
        factors["power"] * factors["active_time"] * factors["inverse_duty"])


@pytest.mark.parametrize("values", [(0, .1, .2, 10), (3, 0, .2, 10), (1, .3, .2, 10),
                                     (4, .1, .2, 0), (4, .1, float("inf"), 10)])
def test_bad_interval(values):
    with pytest.raises(RuntimeError):
        power.record(*values)


def test_board_window_counts_inner_graph_repeats(monkeypatch):
    state = SimpleNamespace(t=0., ticks=0)
    def step(dt):
        state.t += dt

    def replay():
        step(.002)
        state.ticks += 1

    clock = SimpleNamespace(perf_counter=lambda: state.t, sleep=step)
    board = SimpleNamespace(sample=lambda: 50, energy=lambda: round(state.t * 100000))
    monkeypatch.setattr(power, "time", clock)
    row = power.measure(board, replay, .6, calls=8, sync=lambda: None)
    # One probe + ten warmups of five replays each are excluded.
    assert row["calls"] == (state.ticks - 51) * 8
    assert row["duty"] == pytest.approx(1/3)
    assert row["active_us"] == pytest.approx(250)
    assert row["gross_us"] == pytest.approx(750)
    assert row["mean_W"] == pytest.approx(100)
    assert row["mJ_per_call"] == pytest.approx(75)


def test_rotating_network_windows_balance_order():
    names = ["torch", "sj_torch", "sj_cupy", "packed", "graph", "tuned"]
    for cycle in range(2):
        slots = [_order(names, i + cycle * 6) for i in range(6)]
        assert all(set(column) == set(names) for column in zip(*slots))


@pytest.mark.parametrize("terms,groups", [(2, 8), (3, 4)])
def test_four_row_warp_geometry(terms, groups):
    counts = torch.zeros(1, 1, 32, 32)
    counts[:, :, -1, -1] = 2
    s = overlap_stats(counts, terms)
    assert s["overlap"] == 1/1024
    assert s["no_overlap_four_rows"] == (groups - 1) / groups
    counts.fill_(1)
    assert overlap_stats(counts, terms)["no_overlap_four_rows"] == 1
    counts.fill_(terms)
    assert overlap_stats(counts, terms)["no_overlap_four_rows"] == 0


@pytest.mark.parametrize("arg", [["--duty", ".8"], ["--pairs", "3"],
                                  ["--rate", "nan"], ["--batches", "0"]])
def test_reject_invalid_conditions_before_opening_board(arg, tmp_path):
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "test.json"), *arg])


def test_dense_reference_capture_rejects_cupy():
    from tools.benchmark_cifar_energy import _DenseGraph
    with pytest.raises(ValueError, match="pure torch"):
        _DenseGraph("sj_cupy", None, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph test")
def test_dense_graph_replay_copies_inputs_and_owns_outputs(monkeypatch):
    from tools import benchmark_cifar_energy as bench
    monkeypatch.setattr(bench.compare_cifar, "_forward",
                        lambda name, model, packed, dense: dense.square().sum(-1))
    x = torch.randn(4, 32, device="cuda")
    runner = bench._DenseGraph("torch", None, x)
    first = runner(x)
    second = runner(x + 1)
    assert torch.equal(first, x.square().sum(-1))
    assert torch.equal(second, (x + 1).square().sum(-1))
    with pytest.raises(ValueError, match="shape"):
        runner(x[:1])
