# SPDX-License-Identifier: Apache-2.0
import copy
import json
import pytest

from tools.summarize_training_energy import _SETTINGS, main, summarize


def fixture(method):
    def epoch(size, seconds, joules):
        train = dict(samples=size, batches=2, updates=2, seconds=seconds * 2,
                     active_seconds=seconds, energy_J=joules, backward_ms=100 * seconds,
                     update_ms=5, peak_allocated_MiB=100, input_sha256="a" * 64,
                     top1=25., loss=2.)
        val = dict(train, updates=0, energy_J=3., top1=50., input_sha256="b" * 64)
        return dict(train=train, validation=val, total_J=joules + 3.)

    return dict(dict.fromkeys(_SETTINGS, 0), epochs=2,
                results={method: [epoch(4, 1., 5.), epoch(3, 3., 20.)]})


def test_collation_labels_must_match_even_across_versions():
    a, b = fixture("saved"), fixture("torch")
    a["collation"] = "native_pinned"
    for alternate in (b, dict(b, collation="numpy")):
        with pytest.raises(ValueError, match="collation"):
            summarize([a, alternate])
    b["collation"] = "native_pinned"
    assert summarize([a, b])["settings"]["collation"] == "native_pinned"


def test_pool_counts_not_mean_rates_and_reject_overwrite(tmp_path):
    reports = [fixture(k) for k in ("torch", "saved")]
    paths = []
    for i, r in enumerate(reports):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(r))
        paths.append(str(path))
    out = tmp_path / "totals.json"
    main([*paths, "--output", str(out)])
    totals = json.loads(out.read_text())["results"]
    assert totals["saved"] == totals["torch"]
    p = totals["saved"]
    assert p["train_samples"] == 7 and p["updates"] == 4
    assert p["train_active_images_s"] == 7/4 and p["train_wall_images_s"] == 7/8
    assert p["backward_images_s"] == 17.5 and p["train_mJ_per_image"] == 25000/7
    assert p["total_J"] == 31 and p["validation_top1"] == [50., 50.]
    with pytest.raises(FileExistsError):
        main([*paths, "--output", str(out)])


@pytest.mark.parametrize("field", ["input", "seconds", "joules", "score", "missing",
                                   "updates", "method", "duty", "fingerprint"])
def test_reject_invalid_or_unmatched_epoch(field):
    a, b = fixture("torch"), fixture("saved")
    last = b["results"]["saved"][-1]
    if field == "input":
        last["validation"]["input_sha256"] = "c" * 64
    elif field == "fingerprint":
        last["train"]["input_sha256"] = ""
    elif field == "seconds":
        last["train"]["backward_ms"] = 0
    elif field == "joules":
        last["total_J"] += 1
    elif field == "score":
        last["validation"]["top1"] = float("nan")
    elif field == "missing":
        b["results"]["saved"].pop()
    elif field == "updates":
        last["train"]["updates"] -= 1
    elif field == "method":
        b = copy.deepcopy(a)
    else:
        b["duty"] = .3
    with pytest.raises(ValueError):
        summarize([a, b])


def test_capture_and_eager_tail_have_only_composite_time():
    from tools.benchmark_training_energy import _aggregate

    rows = [dict(n=4, graph=True, step=3., active=.1, loss=1., correct=2),
            dict(n=1, graph=False, step=2., active=.1, loss=1., correct=1)]
    result = _aggregate(rows, .5, 1000, 2**20, True)
    assert result["graph_updates"] == result["eager_updates"] == 1
    assert result["step_images_s"] == 1000
    assert not {"backward_ms", "update_ms", "forward_ms"}.intersection(result)


def test_graph_setup_is_separate_and_not_double_counted():
    data = fixture("graph_sgd")
    a, b = data["results"]["graph_sgd"]
    for row in (a["train"], b["train"]):
        row.pop("backward_ms")
        row.pop("update_ms")
        row.update(graph_updates=1, eager_updates=1, step_ms=100.)
    a["train"]["graph_setup"] = dict(seconds=.5, energy_J=2.)
    stats = summarize([fixture("torch"), data])["results"]["graph_sgd"]
    assert stats["total_J"] == 31 and stats["graph_setup"]["energy_J"] == 2
    assert stats["graph_updates"] == stats["eager_updates"] == 2
    assert stats["step_images_s"] == 35
    assert stats["backward_images_s"] is stats["optimizer_ms_per_step"] is None
    b["train"]["graph_setup"] = a["train"]["graph_setup"]
    with pytest.raises(ValueError, match="setup"):
        summarize([data])
    del b["train"]["graph_setup"]
    b["train"]["graph_updates"] = 2
    with pytest.raises(ValueError, match="counters"):
        summarize([data])


def test_training_reservation_is_separate_and_optional():
    data = fixture("saved")
    a, b = [e["train"] for e in data["results"]["saved"]]
    assert "peak_reserved_MiB" not in summarize([data])["results"]["saved"]
    a["peak_reserved_MiB"] = 208
    with pytest.raises(ValueError, match="incomplete"):
        summarize([data])
    b["peak_reserved_MiB"] = 310
    result = summarize([data])["results"]["saved"]
    assert result["peak_reserved_MiB"] == 310
    assert result["peak_allocated_MiB"] == 100
    for bad in [20, float("nan"), float("inf")]:
        b["peak_reserved_MiB"] = bad
        with pytest.raises(ValueError, match="reserved"):
            summarize([data])
