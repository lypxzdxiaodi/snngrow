# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tools.compare_cifar_runs import compare, main


def _make(root, epochs, *, exact=True, delta=0, done=False):
    for name in ("cifar10", "cifar100"):
        model = "sew_resnet18" if name == "cifar10" else "spiking_resnet18"
        p = root / name
        (p / name).mkdir(parents=True)
        (p / "status.json").write_text(json.dumps(dict(status="complete" if done else "running")))
        with (p / name / "metrics.jsonl").open("w") as f:
            for i in range(1, epochs + 1):
                r = dict(dataset=name, epoch=i, model=model, lr=.05, fake=False, limited=False,
                         eval_split="validation", profile="full",
                         train=dict(samples=45000, batches=704, optimizer_steps=704,
                                    skipped_steps=0, loss=5 - .01 * i),
                         eval=dict(samples=5000, top1=i / 2 + (delta if i > 1 else 0)))
                if i == 1:
                    chosen = dict(add="auto", memory="saved")
                    r["calibration"] = dict(version=1, chosen=chosen)
                    if exact:
                        chosen["ordered_layers"] = ["layer1.1.first"] if name == "cifar10" else []
                        r["calibration"].update(version=2, numeric_policy="exact")
                print(json.dumps(r), file=f)
        if done:
            metrics = {k: dict(top1=60 + delta, prediction_agreement_pct=99.9)
                       for k in ("packed", "torch", "sj_torch", "sj_cupy")}
            test = dict(epoch=epochs, dataset=name, model=model, split="test", samples=10000,
                        split_size=10000, eval=metrics, payload_sha256="a" * 64, reference="torch")
            (p / (name + "-test.json")).write_text(json.dumps(test) + "\n")
    return root


def test_matched_and_live(tmp_path, capsys):
    new = _make(tmp_path / "new", 5, delta=1)
    old = _make(tmp_path / "old", 7, exact=False)
    with (new / "cifar10/cifar10/metrics.jsonl").open("a") as f:
        f.write('{"epoch":6')
    args = ["--runs", str(new), "--baseline", str(old), "--output", str(tmp_path / "out.json")]
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((tmp_path / "out.json").read_text())
    row = report["cifar10"]
    assert row["matched_epochs"] == 5 and row["first_different_epoch"] == 2
    assert row["latest_delta"] == dict(loss=0, top1=1, skips=0)
    assert row["mean_delta"]["top1"] == .8
    assert row["new"]["exact"] and not row["baseline"]["exact"]
    assert row["new"]["recent_slope"]["loss"] == pytest.approx(-.01)
    assert row["new"]["calibrations"][0]["ordered_layers"] == 1
    assert report["cifar100"]["new"]["calibrations"][0]["ordered_layers"] == 0
    with pytest.raises(FileExistsError):
        main(args)


@pytest.mark.parametrize("change", [dict(fake=True), dict(limited=True), dict(epoch=2),
                                    dict(model="other"), dict(lr=.1), dict(profile="tiny"),
                                    dict(eval=dict(samples=4999, top1=20.))])
def test_bad_comparison(tmp_path, change):
    new = _make(tmp_path / "new", 1)
    old = _make(tmp_path / "old", 1)
    path = new / "cifar10/cifar10/metrics.jsonl"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **change)) + "\n")
    with pytest.raises(ValueError):
        compare(new, old)


def test_complete_pair(tmp_path):
    new = _make(tmp_path / "new", 100, done=True)
    old = _make(tmp_path / "old", 100, exact=False, delta=1, done=True)
    row = compare(new, old)["cifar100"]
    assert row["test_top1_delta"]["packed"] == -1
    assert row["new"]["test"]["backends"]["sj_cupy"]["agreement_vs_torch_pct"] == 99.9
    p = new / "cifar100/cifar100-test.json"
    data = json.loads(p.read_text())
    p.write_text(json.dumps(dict(data, payload_sha256="b" * 64)))
    with pytest.raises(ValueError, match="unmatched"):
        compare(new, old)
    p.write_text(json.dumps(dict(data, samples=9999)))
    with pytest.raises(ValueError, match="complete test"):
        compare(new, old)


def test_fixed_validation_multiseed_report(tmp_path):
    from tools.multiseed_cifar import collect, main
    for seed in (41, 42):
        root = _make(tmp_path / str(seed), 100, done=True, delta=seed - 41)
        for name in ("cifar10", "cifar100"):
            p = root / name / name / "metrics.jsonl"
            rows = [json.loads(row) for row in p.read_text().splitlines()]
            for row in rows:
                row.update(seed=seed, validation_seed=7)
                row["train"].update(graph_batches=703, captured_optimizer_steps=703, seconds=5.)
                row["eval"]["loss"] = 2.
            p.write_text("".join(json.dumps(row) + "\n" for row in rows))
            path = root / name / (name + "-test.json")
            meta = json.loads(path.read_text())
            meta.update(seed=seed, validation_seed=7, settings={}, dtype="float32",
                        encoding="rate", steps=4, batch_size=32, tf32=False)
            for entry in meta["eval"].values():
                entry.update(top5=80., images_per_second=20., peak_added_bytes=42)
            path.write_text(json.dumps(meta))
    result = collect(tmp_path, [41, 42], 7)
    assert result["cifar10"]["runs"][1]["captured_steps"] == 70300
    assert result["cifar100"]["summary"]["test"]["packed"]["top1"] == pytest.approx(
        dict(mean=60.5, sample_sd=2 ** -.5))
    with pytest.raises(SystemExit):
        main(["--runs", str(tmp_path), "--seeds", "41", "41", "--report-only"])
    with pytest.raises(ValueError, match="seed"):
        collect(tmp_path, [41, 42], 42)
    meta["payload_sha256"] = "d" * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="payload"):
        collect(tmp_path, [41, 42], 7)
