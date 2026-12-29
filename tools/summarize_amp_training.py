# SPDX-License-Identifier: Apache-2.0
"""Audit paired, full-split, 100-epoch CIFAR AMP histories on CPU.

python -m tools.summarize_amp_training long --seeds 2026 2027 2028
python -m tools.summarize_amp_training long --require-clean --require-test

Expected tree: ROOT/SEED/{fp16,bf16}/{cifar10,cifar100}/metrics.jsonl
with the trainer's last.pt and optionally test.json from best.pt. The
checkpoint is read as metadata because epoch lines omit the AMP setting.
Only newline-terminated epochs count. A one-epoch checkpoint lead is
reported separately, never invented as a logged epoch or repaired here.
All deltas are BF16 minus FP16, accuracy differences in percentage points.
For each complete pair, convergence uses the same seed and epoch. The shared
best epoch maximizes mean validation top-1 (first tie), independently of the
two validation-selected test checkpoints. Tail SD measures epoch variation
within a run. Group SD measures variation across paired seeds. Train/eval
modes and augmentation differ, so the train-validation gap is descriptive.
Absolute gaps are computed before averaging. Small means do not prove
equivalence, especially with few seeds and one shared validation split.
This validates recorded evidence, not unlogged initialization or tensor values.
"""
import argparse
import json
import math
import pickle
from pathlib import Path
from statistics import mean, stdev


AMPS = ("fp16", "bf16")
SEEDS = (2026, 2027, 2028)
MODELS = {"cifar10": "sew_resnet18", "cifar100": "spiking_resnet18"}
EPOCHS = 100


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(x, minimum=0):
    _check(type(x) is int and x >= minimum, f"invalid integer: {x!r}")
    return x


def _number(x, limit=math.inf):
    _check(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= limit,
           f"invalid or nonfinite metric: {x!r}")
    return x


def _decode(line):
    def finite(value):
        n = float(value)
        _check(math.isfinite(n), "nonfinite JSON value")
        return n

    def unique(pairs):
        obj = dict(pairs)
        _check(len(pairs) == len(obj), "duplicate JSON key")
        return obj

    return json.loads(line, parse_constant=finite, parse_float=finite, object_pairs_hook=unique)


def _same(actual, expected, label):
    for k, v in expected.items():
        _check(k in actual and type(actual[k]) is type(v) and actual[k] == v,
               f"{label} mismatch for {k}")


def _checkpoint(path):
    import torch

    state = torch.load(path, map_location="meta", weights_only=True)
    _check(state["format"] == "snngrow-cifar-v1", "expected a CIFAR checkpoint")
    epoch = _integer(state["epoch"], 1)
    _check(epoch <= EPOCHS, "checkpoint past target")
    _same(state["scheduler"], {"T_max": EPOCHS, "last_epoch": epoch}, "scheduler")
    return state["config"], epoch, _number(state["best_top1"], 100)


def _score(score, samples, batch_size, training=False):
    batches = math.ceil(samples / batch_size)
    _same(score, dict(samples=samples, batches=batches), "split size")
    top1, top5 = (_number(score[k], 100) for k in ("top1", "top5"))
    _check(top1 <= top5, "top1 exceeds top5")
    for pct in (top1, top5):
        hits = pct * samples / 100.
        _check(abs(round(hits) - hits) < 1e-6, "accuracy incompatible with sample count")
    _number(score["seconds"])
    graph = _integer(score["graph_batches"])
    captured = _integer(score["captured_optimizer_steps"])
    eager = _integer(score["eager_batches"])
    _check(captured <= graph <= samples // batch_size and graph + eager == batches,
           "inconsistent graph batch counters")
    if training:
        updates = _integer(score["optimizer_steps"])
        skips = _integer(score["skipped_steps"])
        _check(captured <= updates and updates + skips == batches, "optimizer count mismatch")
    else:
        _check(graph == 0, "unexpected graph during evaluation")
    return dict(loss=_number(score["loss"]), top1=top1, top5=top5)


def _config(config, identity, amp):
    _same(config, dict(**identity, device="cuda", epochs=EPOCHS, amp=amp,
                       max_train_batches=None, max_eval_batches=None), "checkpoint")
    batch = _integer(config["batch_size"], 1)
    val = _integer(config["val_size"], 1)
    _check(val < 50000, "invalid validation split")
    _integer(config["steps"], 1)
    _check(_number(config["lr"]) > 0, "invalid initial lr")
    _number(config["weight_decay"])
    _number(config["momentum"])
    for key in ("neuron", "cnf", "bn_mode", "encoding", "graph_policy", "numeric_policy",
                "add_backend", "memory_efficient", "cifar_loader", "deterministic_cudnn",
                "fp32_readout", "workers"):
        _check(key in config, f"missing configuration: {key}")
    if amp == "fp16":
        _check(config["graph_policy"] == "eager", "unexpected FP16 graph policy")
    if config.get("amp_scale") is not None:
        scale = _integer(config["amp_scale"], 1)
        _check(amp == "fp16" and scale <= 65536 and not (scale & (scale - 1)), "invalid AMP scale")
    return batch, val


def _read(folder, dataset, model, seed, amp, validation_seed):
    identity = dict(dataset=dataset, model=model, seed=seed, validation_seed=validation_seed,
                    profile="full", fake=False)
    log, last = folder / "metrics.jsonl", folder / "last.pt"
    test = folder / "test.json"
    data = log.read_bytes() if log.exists() else b""
    lines = data.split(b"\n")
    fragment = bool(lines.pop())
    report = dict(epoch=0, status="pending", complete=False, resumable_prefix=False,
                  partial_line=fragment, optimizer_steps=0, skipped_steps=0)
    if not last.exists():
        _check(not lines and not test.exists(), "history without last.pt")
        return report, None, []
    config, saved_epoch, best_score = _checkpoint(last)
    batch, val_size = _config(config, identity, amp)
    rows, best, best_epoch = [], -1., 0
    for epoch, line in enumerate(lines, 1):
        record = _decode(line)
        _same(record, dict(**identity, limited=False, eval_split="validation", epoch=epoch),
              f"epoch {epoch}")
        if "amp" in record:
            _same(record, dict(amp=amp), f"epoch {epoch}")
        expected = config["lr"] * .5 * (1 + math.cos(math.pi * (epoch - 1) / EPOCHS))
        _check(math.isclose(_number(record["lr"]), expected, rel_tol=1e-8, abs_tol=1e-12),
               f"cosine schedule mismatch at epoch {epoch}")
        tr = record["train"]
        training = _score(tr, 50000 - val_size, batch, True)
        validation = _score(record["eval"], val_size, batch)
        report["skipped_steps"] += tr["skipped_steps"]
        report["optimizer_steps"] += tr["optimizer_steps"]
        if amp == "fp16":
            scale = _number(tr["loss_scale"])
            _check(scale > 0 and tr["graph_batches"] == 0, "invalid FP16 history")
            if config.get("amp_scale") is not None:
                expected_scale = math.ldexp(config["amp_scale"], -report["skipped_steps"])
                _check(scale == expected_scale, "FP16 backoff inconsistent with skips")
            report["loss_scale"] = scale
        else:
            _check("loss_scale" not in tr, "unexpected BF16 loss scale")
        if validation["top1"] > best:
            best, best_epoch = validation["top1"], epoch
        _check(_number(record["best_top1"], 100) == best, f"wrong best at epoch {epoch}")
        rows.append(dict(train_loss=training["loss"], train_top1=training["top1"],
                         val_loss=validation["loss"], val_top1=validation["top1"],
                         val_top5=validation["top5"], best_top1=best))
    epoch = len(rows)
    _check(saved_epoch in (epoch, epoch + 1), "last.pt is inconsistent with the history")
    current = saved_epoch == epoch
    _check(best_score == best if current else best_score >= best, "checkpoint best mismatch")
    _check(epoch < EPOCHS or not fragment, "trailing data after final epoch")
    complete = epoch == EPOCHS
    status = ("complete" if complete else "writing" if fragment else
              "checkpoint_ahead" if not current else "partial")
    report.update(epoch=epoch, checkpoint_epoch=saved_epoch, status=status, complete=complete,
                  resumable_prefix=status == "partial", best_epoch=best_epoch or None,
                  latest=rows[-1] if rows else None, amp_scale=config.get("amp_scale"))
    if test.exists():
        _check(complete, "test result before training completed")
        data = test.read_bytes()
        if not data.strip():
            report["test_pending"] = True
            return report, config, rows
        record = _decode(data)
        _same(record, dict(**identity, limited=False, eval_split="test", epoch=best_epoch), "test")
        best_cfg, index, score = _checkpoint(folder / "best.pt")
        _check(index == best_epoch and score == best, "best.pt mismatch")
        _check(_comparable(config) == _comparable(best_cfg), "best.pt configuration mismatch")
        report["test"] = _score(record["eval"], 10000, batch)
    return report, config, rows


def _comparable(config):
    # Data directories may move on resume. Keep private paths out of reports.
    return {k: v for k, v in config.items() if k != "data"}


def _delta(fp16, bf16):
    return {k: bf16[k] - fp16[k] for k in fp16}


def _stats(rows):
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = dict(mean=mean(values), stdev=stdev(values) if len(rows) > 1 else None)
    return result


def _convergence(fp16, bf16):
    """Summarize 100 matched validation epochs without reading test scores."""
    peak = max(range(EPOCHS), key=lambda i: fp16[i]["val_top1"] + bf16[i]["val_top1"])
    gaps = [abs(b["val_top1"] - f["val_top1"]) for f, b in zip(fp16, bf16)]
    result = dict(shared_best_epoch=peak + 1, mean_abs_val_gap=mean(gaps),
                  first10_abs_val_gap=mean(gaps[:10]), last10_abs_val_gap=mean(gaps[-10:]),
                  mean_abs_val_loss_gap=mean(abs(b["val_loss"] - f["val_loss"])
                                             for f, b in zip(fp16, bf16)))
    for amp, history in zip(AMPS, (fp16, bf16)):
        tail = [row["val_top1"] for row in history[-10:]]
        previous = [row["val_top1"] for row in history[-20:-10]]
        result[f"{amp}_shared_best_val_top1"] = history[peak]["val_top1"]
        result[f"{amp}_last10_val_top1"] = mean(tail)
        result[f"{amp}_last10_val_sd"] = stdev(tail)
        result[f"{amp}_last10_minus_previous10"] = mean(tail) - mean(previous)
        result[f"{amp}_last10_train_val_gap"] = mean(
            row["train_top1"] - row["val_top1"] for row in history[-10:])
    return result


def _group(root, dataset, model, seeds, validation_seed, curves):
    pairs, finished, tested, trajectories = [], [], [], []
    reference, scales = None, {}
    for seed in seeds:
        pair, histories = dict(seed=seed), []
        for amp in AMPS:
            folder = root / str(seed) / amp / dataset
            try:
                run, cfg, rows = _read(folder, dataset, model, seed, amp, validation_seed)
                if cfg is not None:
                    common = {k: v for k, v in _comparable(cfg).items()
                              if k not in ("amp", "seed", "amp_scale")}
                    if reference is None:
                        reference = common
                    _check(reference.keys() == common.keys(), "configuration keys differ")
                    _same(common, reference, "paired configuration")
                    scale = scales.setdefault(amp, cfg.get("amp_scale"))
                    _check(scale == cfg.get("amp_scale"), "inconsistent initial AMP scale")
            except (KeyError, TypeError, ValueError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
                raise ValueError(f"{folder}: {error}") from error
            pair[amp] = run
            histories.append(rows)
        epoch = min(map(len, histories))
        pair["matched_epoch"] = epoch
        if epoch:
            pair["matched_delta"] = _delta(*(h[epoch - 1] for h in histories))
        if epoch == EPOCHS:
            pair["convergence"] = _convergence(*histories)
            finished.append([h[-1] for h in histories])
            if all("test" in pair[a] for a in AMPS):
                tests = [pair[a]["test"] for a in AMPS]
                pair["test_delta"] = _delta(*tests)
                tested.append(tests)
        if curves:
            trajectories.append(list(zip(*histories)))
        pairs.append(pair)

    def aggregate(values):
        result = dict(n=len(values))
        if values:
            result.update(fp16=_stats([v[0] for v in values]), bf16=_stats([v[1] for v in values]),
                          bf16_minus_fp16=_stats([_delta(*v) for v in values]))
        return result

    group = dict(model=model, config=reference, pairs=pairs,
                 final=aggregate(finished), best_checkpoint_test=aggregate(tested))
    convergence = [p["convergence"] for p in pairs if "convergence" in p]
    group["convergence"] = dict(n=len(convergence))
    if convergence:
        group["convergence"].update(_stats(convergence))
    deltas = [p["test_delta"]["top1"] for p in pairs if "test_delta" in p]
    group["test_consistency"] = dict(n=len(deltas))
    if deltas:
        group["test_consistency"].update(
            mean_abs_top1_gap=mean(map(abs, deltas)), max_abs_top1_gap=max(map(abs, deltas)),
            bf16_higher=sum(d > 0 for d in deltas), fp16_higher=sum(d < 0 for d in deltas),
            tied=sum(d == 0 for d in deltas))
    if curves:
        # Restrict to common epochs. Changing seed counts can distort a learning curve.
        group["curve"] = [dict(epoch=i, **aggregate(values),
                               mean_abs_val_gap=mean(abs(b["val_top1"] - f["val_top1"])
                                                     for f, b in values))
                          for i, values in enumerate(zip(*trajectories), 1)]
    return group


def summarize(root, *, seeds=SEEDS, datasets=tuple(MODELS), validation_seed=2026, models=None,
              curves=False):
    """Return JSON-ready progress. Aggregate only complete matched pairs, with sample SD."""
    root = Path(root)
    _check(root.is_dir(), f"missing root {root}")
    _check(seeds and len(set(seeds)) == len(seeds), "missing or duplicate seed")
    _check(datasets and len(set(datasets)) == len(datasets) and set(datasets) <= MODELS.keys(),
           "missing, duplicate or unknown dataset")
    for seed in (*seeds, validation_seed):
        _check(_integer(seed) < 2**32, "seed must fit uint32")
    models = {**MODELS, **(models or {})}
    groups = {d: _group(root, d, models[d], seeds, validation_seed, curves) for d in datasets}
    runs = [pair[a] for group in groups.values() for pair in group["pairs"] for a in AMPS]
    complete = all(r["complete"] for r in runs)
    skipped = sum(r["skipped_steps"] for r in runs)
    return dict(expected_runs=len(runs), complete_runs=sum(r["complete"] for r in runs),
                total_epochs=len(runs) * EPOCHS, completed_epochs=sum(r["epoch"] for r in runs),
                skipped_steps=skipped, complete=complete, strict_complete=complete and not skipped,
                tests_complete=all("test" in r for r in runs), datasets=groups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--validation-seed", type=int, default=2026)
    parser.add_argument("--datasets", nargs="+", choices=tuple(MODELS), default=tuple(MODELS))
    for dataset, model in MODELS.items():
        parser.add_argument(f"--{dataset}-model", default=model)
    parser.add_argument("--curves", action="store_true",
                        help="include paired sample statistics at epochs shared by all seeds")
    parser.add_argument("--require-complete", action="store_true", help="require all 100-epoch runs")
    parser.add_argument("--require-clean", action="store_true", help="also require zero skipped steps")
    parser.add_argument("--require-test", action="store_true", help="require paired best.pt tests")
    parser.add_argument("--output", type=Path, help="write a new JSON file")
    args = parser.parse_args(argv)
    try:
        report = summarize(args.root, seeds=args.seeds, datasets=args.datasets,
                           validation_seed=args.validation_seed, curves=args.curves,
                           models={d: getattr(args, d + "_model") for d in args.datasets})
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf8") as stream:
                print(text, file=stream)
        print(text)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for flag, key in (("complete", "complete"), ("clean", "strict_complete"), ("test", "tests_complete")):
        if getattr(args, "require_" + flag) and not report[key]:
            parser.error(f"--require-{flag} failed")


if __name__ == "__main__":
    main()
