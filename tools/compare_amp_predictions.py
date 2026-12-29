# SPDX-License-Identifier: Apache-2.0
"""Compare two validation-selected CIFAR checkpoints on the same packed inputs.

python -m tools.compare_amp_predictions ROOT --dataset cifar10 --seed 2026

Run both AMP formats on each set of weights. Only the native runs should
reproduce test.json. A format swap holds the trained weights and running
statistics fixed. It cannot measure how training would have changed.
Reports include counts, percentages and checkpoint epochs only, never
per-example predictions, paths, or raw configurations.
"""
import argparse
import json
from pathlib import Path

import torch

from snngrow.training import cifar
from tools.summarize_amp_training import AMPS, MODELS, summarize


def _agreement(a, b, labels):
    """Compare top-1 labels, including disagreements where both are wrong."""
    left, right = a.eq(labels), b.eq(labels)
    changed = a.ne(b)
    return dict(disagree=int(changed.sum()), agreement_pct=100 * int((~changed).sum()) / len(labels),
                both_correct=int((left & right).sum()), only_left=int((left & ~right).sum()),
                only_right=int((right & ~left).sum()), both_wrong=int((~left & ~right).sum()),
                changed_both_wrong=int((changed & ~left & ~right).sum()))


def _scores(labels, predictions, pair, *, samples=10000):
    if labels.shape != (samples,) or any(x.shape != (samples, 5) for x in predictions.values()):
        raise ValueError("expected one complete test split with five predictions per sample")
    accuracy = {}
    for (trained, amp), indices in predictions.items():
        matches = indices.eq(labels[:, None])
        scores = dict(top1=100 * int(matches[:, 0].sum()) / samples,
                      top5=100 * int(matches.any(dim=1).sum()) / samples)
        if trained == amp:
            for key, value in scores.items():
                expected = pair[trained]["test"][key]
                if abs(value - expected) > 1e-7:
                    raise ValueError(f"{trained} native {key} mismatch: {value} vs {expected}")
        accuracy[f"{trained}_as_{amp}"] = scores

    def compare(left, right):
        return _agreement(predictions[left][:, 0], predictions[right][:, 0], labels)

    # Left/right denote FP16/BF16 training for native and fixed inference,
    # or FP16/BF16 inference when the checkpoint is held fixed.
    return dict(samples=samples, best_epochs={a: pair[a]["best_epoch"] for a in AMPS},
                accuracy=accuracy, native=compare(("fp16", "fp16"), ("bf16", "bf16")),
                fixed_weights={a: compare((a, "fp16"), (a, "bf16")) for a in AMPS},
                fixed_inference={a: compare(("fp16", a), ("bf16", a)) for a in AMPS})


@torch.no_grad()
def _predict(config, models, loader):
    rng = cifar._eval_rng(config)
    labels, predictions = [], {(a, b): [] for a in AMPS for b in AMPS}
    finite = torch.ones((), dtype=torch.bool, device=config.device)
    for images, targets in loader:
        cifar._wait_for_cooling()
        labels.append(targets)
        packed = cifar._encode(config, images.to(config.device, non_blocking=True), rng)
        for (trained, amp), batches in predictions.items():
            dtype = torch.float16 if amp == "fp16" else torch.bfloat16
            with torch.autocast(config.device, dtype=dtype):
                logits = cifar._forward(config, models[trained], packed)
            finite.logical_and_(torch.isfinite(logits).all())
            # Match the trainer's tie handling, which can differ from argmax.
            batches.append(logits.topk(5, dim=1).indices)
    if not labels or not finite.item():
        raise ValueError("empty test split or nonfinite logits")
    return torch.cat(labels), {key: torch.cat(rows).cpu() for key, rows in predictions.items()}


def compare(root, dataset, seed, *, validation_seed=2026, data=None):
    root = Path(root)
    report = summarize(root, datasets=(dataset,), seeds=(seed,), validation_seed=validation_seed)
    if not report["strict_complete"] or not report["tests_complete"]:
        raise ValueError("need two complete, skip-free training histories with best.pt test scores")
    pair = report["datasets"][dataset]["pairs"][0]
    models, configs = {}, {}
    for amp in AMPS:
        path = root / str(seed) / amp / dataset / "best.pt"
        argv = ["--resume", str(path), "--eval-only", "--test", "--device", "cuda"]
        if data is not None:
            argv.extend(["--data", str(data)])
        config, state = cifar._arguments(argv)
        if config.amp != amp or state["epoch"] != pair[amp]["best_epoch"]:
            raise ValueError("checkpoint no longer matches the audited run")
        configs[amp] = config
        models[amp] = cifar._build_model(config, state).eval()
        del state
    config = configs["fp16"]
    if config.data != configs["bf16"].data:
        raise ValueError("different dataset roots, specify one shared --data directory")
    loader = cifar._loader(config, False, cifar._eval_rng(config, loader=True))
    previous = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = config.deterministic_cudnn
        labels, predictions = _predict(config, models, loader)
    finally:
        torch.backends.cudnn.deterministic = previous
    return dict(dataset=dataset, seed=seed, validation_seed=validation_seed, model=config.model,
                **_scores(labels, predictions, pair))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dataset", choices=tuple(MODELS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validation-seed", type=int, default=2026)
    parser.add_argument("--data", type=Path, help="override dataset location for both runs")
    print(json.dumps(compare(**vars(parser.parse_args(argv))), allow_nan=False))


if __name__ == "__main__":
    main()
