# SPDX-License-Identifier: Apache-2.0
"""CPU-only fixtures matching snngrow.training.cifar checkpoint and epoch fields."""
import json
import math

import pytest
import torch

from tools.summarize_amp_training import AMPS, MODELS, main, summarize


def _make(root, amp="fp16", seed=2026, epochs=100, *, dataset="cifar10", test=False,
          score=80., skipped=0, ahead=False, **options):
    folder = root / str(seed) / amp / dataset
    folder.mkdir(parents=True)
    identity = dict(dataset=dataset, model=MODELS[dataset], seed=seed, validation_seed=2026,
                    profile="full", fake=False)
    cfg = dict(**identity, device="cuda", epochs=100, steps=4, batch_size=64, val_size=5000,
               amp=amp, amp_scale=128 if amp == "fp16" else None, max_train_batches=None,
               max_eval_batches=None, lr=.1, weight_decay=.0005, data="/private/directory", momentum=.9, workers=0,
               neuron="if", cnf="ADD", bn_mode="torch", encoding="rate", graph_policy="eager",
               add_backend="ordered", memory_efficient="auto", cifar_loader="batch",
               deterministic_cudnn=True, fp32_readout=False, numeric_policy="exact",
               calibrate=False, memory_budget_mib=None, training_graph=False, compact_pool=False)
    cfg.update(options)

    def save(path, epoch):
        torch.save(dict(format="snngrow-cifar-v1", config=cfg, epoch=epoch,
                        model={"w": torch.ones(2)}, scheduler=dict(T_max=100, last_epoch=epoch),
                        best_top1=score), path)

    def split(n):
        batches = math.ceil(n / 64)
        return dict(loss=.3, top1=score, top5=95., samples=n, seconds=10., batches=batches,
                    graph_batches=0, captured_optimizer_steps=0, eager_batches=batches)

    with (folder / "metrics.jsonl").open("w", encoding="utf8") as fp:
        for i in range(1, epochs + 1):
            tr = split(45000)
            skips = skipped if i == 1 else 0
            tr.update(optimizer_steps=tr["batches"] - skips, skipped_steps=skips)
            if amp == "fp16":
                tr["loss_scale"] = 128. * .5 ** skipped
            row = dict(**identity, limited=False, eval_split="validation", epoch=i, train=tr,
                       eval=split(5000), lr=.05 * (1 + math.cos(math.pi * (i - 1) / 100)),
                       best_top1=score)
            print(json.dumps(row), file=fp)
    save(folder / "last.pt", epochs + int(ahead))
    if test:
        save(folder / "best.pt", 1)
        result = dict(**identity, limited=False, eval_split="test", epoch=1, eval=split(10000))
        (folder / "test.json").write_text(json.dumps(result))
    return folder


def test_paired_final_and_test_statistics(tmp_path):
    for dataset in MODELS:
        for seed in range(2026, 2029):
            for amp in AMPS:
                _make(tmp_path, amp, seed, dataset=dataset, test=True,
                      score=80. if amp == "fp16" else 82. + seed - 2027)
    result = summarize(tmp_path)
    assert "/private/" not in json.dumps(result)
    assert result["strict_complete"] and result["tests_complete"]
    assert result["completed_epochs"] == 1200 and result["complete_runs"] == 12
    for group in result["datasets"].values():
        assert group["final"]["n"] == 3
        assert group["final"]["bf16_minus_fp16"]["val_top1"] == dict(mean=2., stdev=1.)
        assert group["best_checkpoint_test"]["bf16"]["top1"] == dict(mean=82., stdev=1.)
        assert group["pairs"][2]["bf16"]["best_epoch"] == 1


def test_running_prefix_and_checkpoint_write_race(tmp_path):
    _make(tmp_path, epochs=5)
    folder = _make(tmp_path, "bf16", epochs=4, ahead=True)
    result = summarize(tmp_path)
    group = result["datasets"]["cifar10"]
    pair = group["pairs"][0]
    assert pair["matched_epoch"] == 4 and pair["matched_delta"]["val_top1"] == 0.
    assert pair["fp16"]["resumable_prefix"]
    assert pair["bf16"]["status"] == "checkpoint_ahead"
    assert group["pairs"][1]["fp16"]["status"] == "pending"
    assert group["final"] == dict(n=0)
    assert not result["complete"] and result["completed_epochs"] == 9
    with (folder / "metrics.jsonl").open("ab") as fp:
        fp.write(b'{"epoch":5,')
    run = summarize(tmp_path)["datasets"]["cifar10"]["pairs"][0]["bf16"]
    assert run["status"] == "writing" and run["epoch"] == 4 and not run["resumable_prefix"]


def test_cli_distinguishes_skips_and_missing_test(tmp_path, capsys):
    _make(tmp_path, skipped=1)
    _make(tmp_path, "bf16")
    args = [str(tmp_path), "--datasets", "cifar10", "--seeds", "2026"]
    main([*args, "--require-complete"])
    report = json.loads(capsys.readouterr().out)
    assert report["complete"] and not report["strict_complete"] and report["skipped_steps"] == 1
    assert report["datasets"]["cifar10"]["final"]["fp16"]["val_loss"]["stdev"] is None
    for flag in ("--require-clean", "--require-test"):
        with pytest.raises(SystemExit):
            main([*args, flag])


@pytest.mark.parametrize("before,after", [
    ('"epoch": 2', '"epoch": 1'), ('"epoch": 2', '"epoch": 3'), ('"loss": 0.3', '"loss": NaN'),
    ('"loss": 0.3', '"loss": 1e999'), ('"loss": 0.3', '"loss": 0.3, "loss": 0.3'),
    ('"loss_scale": 128.0', '"loss_scale": 64.0'),
    ('"limited": false', '"limited": true'), ('"fake": false', '"fake": true'),
    ('"samples": 45000', '"samples": 45001'), ('"optimizer_steps": 704', '"optimizer_steps": 703'),
    ('"validation_seed": 2026', '"validation_seed": 2027'), ('"lr": 0.1', '"lr": 0.01'),
    ('"best_top1": 80.0', '"best_top1": 81.0'), ('"validation"', '"test"'),
])
def test_invalid_history(tmp_path, before, after):
    path = _make(tmp_path, epochs=3) / "metrics.jsonl"
    original = path.read_text()
    assert before in original
    path.write_text(original.replace(before, after, 1))
    with pytest.raises(ValueError):
        summarize(tmp_path)


def test_config_and_selection_mismatch(tmp_path):
    _make(tmp_path, epochs=2)
    _make(tmp_path, "bf16", epochs=1, steps=5)
    with pytest.raises(ValueError, match="steps"):
        summarize(tmp_path)
    with pytest.raises(ValueError, match="duplicate seed"):
        summarize(tmp_path, seeds=(2026, 2026))


def test_test_split_must_match_best_checkpoint(tmp_path):
    path = _make(tmp_path, test=True) / "test.json"
    path.write_text(path.read_text().replace('"epoch": 1', '"epoch": 2'))
    with pytest.raises(ValueError, match="test mismatch"):
        summarize(tmp_path)


def test_learning_curve_uses_only_common_epochs_and_seeds(tmp_path):
    for seed in (2026, 2027):
        _make(tmp_path, "fp16", seed, epochs=4, score=74.)
        _make(tmp_path, "bf16", seed, epochs=3 if seed == 2026 else 2, score=75.)
    result = summarize(tmp_path, datasets=("cifar10",), seeds=(2026, 2027), curves=True)
    group = result["datasets"]["cifar10"]
    assert group["final"] == dict(n=0)
    assert [r["epoch"] for r in group["curve"]] == [1, 2]
    assert group["curve"][1]["bf16_minus_fp16"]["val_top1"] == dict(mean=1., stdev=0.)
    assert group["convergence"] == group["test_consistency"] == dict(n=0)
    assert "convergence" not in group["pairs"][0]


def test_opposite_deltas_do_not_cancel_absolute_gaps(tmp_path):
    for seed, delta in zip((2026, 2027, 2028), (-1., 1., 0.)):
        _make(tmp_path, "fp16", seed, score=79., test=True)
        _make(tmp_path, "bf16", seed, score=79. + delta, test=True)
    group = summarize(tmp_path, datasets=("cifar10",), curves=True)["datasets"]["cifar10"]
    assert group["best_checkpoint_test"]["bf16_minus_fp16"]["top1"]["mean"] == 0.
    assert group["test_consistency"] == dict(n=3, mean_abs_top1_gap=2/3, max_abs_top1_gap=1.,
                                              bf16_higher=1, fp16_higher=1, tied=1)
    assert [p["test_delta"]["top1"] for p in group["pairs"]] == [-1., 1., 0.]
    assert group["convergence"]["mean_abs_val_gap"]["mean"] == 2/3
    assert group["curve"][0]["mean_abs_val_gap"] == 2/3
    assert group["convergence"]["shared_best_epoch"] == dict(mean=1., stdev=0.)


def test_shared_peak_tail_and_selection_are_separate(tmp_path):
    # Independent peaks at 1 and 2, shared maximum at 3 and 4. No test yet.
    for amp, start in (("fp16", [80., 72.]), ("bf16", [72., 80.])):
        path = _make(tmp_path, amp) / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        scores = start + [79., 79.] + [75.] * 86 + ([76., 78.] * 5 if amp == "bf16" else [76.] * 10)
        for row, score in zip(rows, scores):
            row["eval"]["top1"] = score
            if row["epoch"] == 1:
                row["best_top1"] = score
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    group = summarize(tmp_path, datasets=("cifar10",), seeds=(2026,))["datasets"]["cifar10"]
    assert group["test_consistency"] == {"n": 0}
    pair = group["pairs"][0]
    assert "test_delta" not in pair
    assert (pair["fp16"]["best_epoch"], pair["bf16"]["best_epoch"]) == (1, 2)
    assert pair["matched_delta"]["val_top1"] == 2.
    summary = pair["convergence"]
    assert group["convergence"]["n"] == 1
    assert group["convergence"]["bf16_last10_val_sd"]["stdev"] is None
    assert summary["shared_best_epoch"] == 3
    assert summary["fp16_shared_best_val_top1"] == summary["bf16_shared_best_val_top1"] == 79.
    assert summary["first10_abs_val_gap"] == 1.6
    assert summary["last10_abs_val_gap"] == 1.
    assert summary["mean_abs_val_gap"] == .26
    assert summary["bf16_last10_val_sd"] == pytest.approx(math.sqrt(10 / 9))
    assert summary["bf16_last10_minus_previous10"] == 2.
    assert summary["bf16_last10_train_val_gap"] == 3.
