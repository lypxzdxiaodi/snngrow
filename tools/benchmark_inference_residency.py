# SPDX-License-Identifier: Apache-2.0
"""Measure one frozen FP32 inference graph at a time, after deleting its source.

python -m tools.benchmark_inference_residency --resume best.pt --data data \
    --batch-size 16 --repeats 4 --test --output residency.json

Each repeat tests both settings on one fixed packed batch. The setup order
alternates. The default is four repeats. No training or timing is performed.
"""
import argparse
import copy
import hashlib
import json
from statistics import median

import torch

from snngrow.experimental import PackedInference, PackedResNet
from . import compare_cifar, train_cifar
from .benchmark_inference import _memory, _residency, _snapshot


def _trial(cpu_model, x, reference, compact):
    # _memory collects garbage, synchronizes and releases unused segments.
    # Nothing owning GPU model storage may escape a trial.
    baseline, _ = _memory()
    model = copy.deepcopy(cpu_model).cuda()
    source, _ = _memory()
    torch.cuda.reset_peak_memory_stats()
    run = PackedInference(model, x, graph=True, fuse=True, compact=compact)
    if compact and model.sew is None and not run.fused_projection:
        raise RuntimeError("rebuild the extension to measure fused projections")
    first = run(x).cpu()
    torch.testing.assert_close(first, reference, rtol=0, atol=0)
    peak = torch.cuda.max_memory_allocated() - source["allocated_bytes"]
    with_source, _ = _memory()
    del model
    resident, segments = _memory()
    snapshot = _snapshot(run.model, segments)
    info = _residency(baseline, resident, snapshot)
    # Replay after the source is gone. Keep the output on CPU only.
    logits = run(x).cpu()
    torch.testing.assert_close(logits, reference, rtol=0, atol=0)
    info.update(compact=compact, fused_projection=run.fused_projection, source=source,
                with_source=with_source, setup_peak_added_bytes=peak,
                max_abs_logits=float((logits - reference).abs().max()))
    del run
    released, _ = _memory()
    info.update(released=released,
                released_reserved_bytes=resident["reserved_bytes"] - released["reserved_bytes"],
                carry_reserved_bytes=released["reserved_bytes"] - baseline["reserved_bytes"])
    return info


def _summary(trials):
    fields = ("added_reserved_bytes", "added_allocated_bytes", "private_pool_added_bytes",
              "snapshot_allocated_bytes", "setup_peak_added_bytes", "released_reserved_bytes",
              "carry_reserved_bytes")
    summary = {}
    for name, compact in (("legacy", False), ("compact", True)):
        rows = [row for row in trials if row["compact"] == compact]
        summary[name] = {k: median(row[k] for row in rows) if all(
            row[k] is not None for row in rows) else None for k in fields}
        summary[name]["resident_reserved_bytes"] = median(
            row["after"]["reserved_bytes"] for row in rows)
    return summary


@torch.no_grad()
def _benchmark(config, saved, repeats):
    loader = train_cifar._loader(config, False, train_cifar._eval_rng(config, loader=True))
    rng = train_cifar._eval_rng(config)
    images, _ = next(iter(loader))
    x = train_cifar._encode(config, images.to(config.device), rng)
    settings = train_cifar._model_config(config)
    model = PackedResNet(**settings, backend="cuda").eval()
    model.load_state_dict(saved["model"], strict=True)
    # Initialize the CUDA libraries once and retain only CPU reference logits.
    reference = copy.deepcopy(model).cuda()(x).cpu()
    if not torch.isfinite(reference).all():
        raise FloatingPointError("nonfinite reference logits")
    trials = []
    for cycle in range(repeats):
        for compact in ((False, True) if cycle % 2 == 0 else (True, False)):
            train_cifar._wait_for_cooling()
            trials.append(dict(cycle=cycle, **_trial(model, x, reference, compact)))
    return dict(
        epoch=saved["epoch"], dataset=config.dataset, model=config.model, settings=settings,
        split="validation" if config.val_size and not config.test else "test",
        batch_size=x.shape[1], shape=list(x.shape), seed=config.seed, encoding=config.encoding,
        payload_sha256=hashlib.sha256(x.payload.cpu().numpy().tobytes()).hexdigest(),
        graph=True, fuse=True, tf32=False, dtype="float32", cold_dispatch=True,
        repeats=repeats, trials=trials, medians=_summary(trials), exact_vs_eager=True,
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        protocol="One fixed encoded batch. Both modes match packed eager logits exactly before "
                 "and after dropping the source. Each cycle alternates setup order.",
        memory="PyTorch allocator bytes after GC, CUDA synchronization and empty_cache. "
               "before includes the fixed input. source adds the network. with_source adds its "
               "snapshot and graph. after keeps the graph and snapshot with the source removed. "
               "released drops the runner. added deltas compare after to before. released_reserved "
               "compares after to released. carry measures residual reservation across trials. "
               "Snapshot and graph pool counters overlap reservations. Pool IDs may be unavailable. "
               "CUDA driver and external allocations are excluded.")


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--repeats", type=int, default=4)
    options, rest = parser.parse_known_args(argv)
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    args, config, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=1)
    if config.max_eval_batches != 1:
        parser.error("residency measurement uses one fixed batch")
    if args.output.exists():
        parser.error("choose a new JSON output path")
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            result = _benchmark(config, saved, options.repeats)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    main()
