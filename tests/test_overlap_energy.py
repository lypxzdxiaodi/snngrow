# SPDX-License-Identifier: Apache-2.0
import json
import pytest
import torch

from snngrow.experimental import PackedInference, PackedResNet, PackedSpikes
from snngrow.experimental.schedule import _combine_profiles, _overlap
from tools import benchmark_training_energy as bench


@pytest.mark.parametrize("streams", [2, 3])
@pytest.mark.parametrize("kind", ["empty", "full", "coincident", "independent"])
def test_packed_overlap_preserves_bytes_and_ignores_padding(streams, kind):
    rng = torch.Generator().manual_seed(916)
    xs = torch.rand(streams, 5, 43, generator=rng) < .37
    if kind == "empty":
        xs.zero_()
    if kind == "full":
        xs.fill_(True)
    if kind == "coincident":
        xs = xs[:1].expand_as(xs)
    terms = [PackedSpikes.from_bool(x) for x in xs]
    counts = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.uint8)
    observed = _overlap(terms, counts)
    assert observed == (xs.sum(0) >= 2).sum().item() / xs[0].numel()
    for term, expected in zip(terms, xs):
        assert torch.equal(term.unpack(), expected)


def test_high_overlap_batch_can_veto_fast_sparse_route():
    def probe(fraction, us, ok=True):
        return {"layer": dict(overlap=fraction, median_us={"auto": 100, "ordered": us},
                              bitwise_equal=ok, use_alternative=us < 97 and ok)}

    def pick(*rows):
        return _combine_profiles(rows, "ordered")["layer"]

    assert pick(probe(.001, 60), probe(.8, 102))["use_alternative"]
    assert not pick(probe(.001, 60), probe(.8, 104))["use_alternative"]
    assert not pick(probe(.001, 104), probe(.8, 60, False))["bitwise_equal"]
    assert not pick(probe(.001, 104), probe(.8, 60, False))["use_alternative"]
    assert not pick(probe(.001, 115), probe(.8, 60))["use_alternative"]
    assert pick(probe(.001, 104), probe(.8, 60))["use_alternative"]
    assert not _combine_profiles([probe(.5, 70), {}], "ordered")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_graph_calibration_verifies_every_example():
    net = PackedResNet((2, 1), widths=(32, 64), small_stem=True, num_classes=7,
                       device="cuda", sew="ADD", memory_efficient="auto").eval()

    def sample(rate, n=4):
        return PackedSpikes.from_bool(torch.rand(4, n, 3, 32, 32, device="cuda") < rate)

    x, extra = sample(.07), sample(.9)
    with pytest.raises(ValueError, match="guard_samples"):
        PackedInference(net, x, guard_samples=[extra])
    with pytest.raises(ValueError, match="shape"):
        PackedInference(net, x, tune_add=True, guard_samples=[sample(.2, 2)])
    runner = PackedInference(net, x, tune_add=True, guard_samples=[extra])
    baseline = PackedInference(net, x)
    rows = json.loads(json.dumps(runner.add_profile))
    assert rows
    for row in rows.values():
        assert len(row["sample_overlaps"]) == 2 and row["bitwise_equal"]
        assert 0 <= row["max_overlap"] <= 1
    for t in (x, extra, sample(.5)):
        torch.testing.assert_close(runner(t), baseline(t), rtol=0, atol=0)


def test_phase_totals_include_partial_update_and_timing():
    rows = [dict(n=4, active=.1, loss=1., correct=2, forward=20., backward=50., update=1.),
            dict(n=1, active=.05, loss=3., correct=1, forward=10., backward=30., update=1.)]
    r = bench._aggregate(rows, .25, 50000, 1024**2, True)
    assert r["samples"] == 5 and r["updates"] == 2 and r["loss"] == 1.4
    assert r["mJ_per_image"] == 10000 and r["mean_W"] == 200 and r["top1"] == 60
    assert r["backward_images_s"] == 62.5 and r["peak_allocated_MiB"] == 1
    r = bench._aggregate(rows, .25, 50000, 1024**2, False)
    assert "backward_images_s" not in r and r["updates"] == 0
    with pytest.raises(ValueError):
        bench._aggregate(rows, .1, 50000, 1, True)


def test_training_comparison_checks_all_epoch_inputs():
    def epoch(a):
        return {"train": {"input_sha256": "train"}, "validation": {"input_sha256": a}}

    bench._check_inputs({"a": [epoch("one")], "b": [epoch("one")]})
    with pytest.raises(RuntimeError):
        bench._check_inputs({"a": [epoch("one")], "b": [epoch("one"), epoch("two")]})
    with pytest.raises(RuntimeError):
        bench._check_inputs({"a": [epoch("one")], "b": [epoch("other")]})


@pytest.mark.parametrize("flag", [["--epochs", "0"], ["--duty", "0.9"], ["--lr", "nan"],
                                  ["--train-batches", "-2"], ["--methods", "torch", "torch"]])
def test_invalid_epoch_settings_before_board_access(flag):
    with pytest.raises(SystemExit):
        bench.main(flag)


def test_slow_cooling_keeps_sampling_and_has_a_deadline(monkeypatch):
    from types import SimpleNamespace
    from tools import _board_energy
    monkeypatch.setattr(_board_energy.time, "sleep", lambda seconds: None)
    temperatures = iter([61] * 50 + [59])
    _board_energy.cool(SimpleNamespace(sample=lambda: next(temperatures)))
    with pytest.raises(RuntimeError, match="did not cool"):
        _board_energy.cool(SimpleNamespace(sample=lambda: 61))
