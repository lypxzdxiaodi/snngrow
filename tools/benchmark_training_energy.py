# SPDX-License-Identifier: Apache-2.0
"""Gross GPU board energy for complete CIFAR training and validation epochs.

CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_training_energy --device-index 0 \
    --resume runs/c10/best.pt --data ./data --batch-size 64 --output energy.json

Start independent fine-tuning runs from the same weights with fresh SGD.
Use --methods graph_sgd for packed capture with SGD on full batches.
Reserved peaks include live tensors, CUDA Graph pools and allocator caches,
including reusable warmup allocations. They exclude driver and CuPy memory.
Start a separate process for each backend to isolate allocator history.
Include data iteration, H2D, encoding, dense adaptation,
reset, CE, backward, SGD and metrics. Report validation separately. Setup,
warmup and saving reports are excluded. No extrapolation to a 100-epoch job.
"""
import argparse
from hashlib import sha256
import json
import math
import time

import torch
import torch.nn.functional as F

from snngrow.experimental import PackedResNet, PackedTrainingGraph
from snngrow.training._prefetch import batches
from . import compare_cifar, train_cifar
from ._board_energy import cool
from .benchmark_tile_energy import Board
from .resnet_reference import clone, has_atgf, is_packed, run


def _aggregate(rows, elapsed, energy_mj, peak, training):
    """Use exact counters and example counts, including the partial batch."""
    if not rows or not math.isfinite(elapsed) or elapsed <= 0 or energy_mj <= 0:
        raise ValueError("empty or invalid energy window")
    samples = sum(row["n"] for row in rows)
    active = sum(row["active"] for row in rows)
    if not 0 < active <= elapsed or samples <= 0:
        raise ValueError("invalid sample count or timing")
    result = dict(samples=samples, batches=len(rows), updates=len(rows) if training else 0,
                  seconds=elapsed, active_seconds=active, active_fraction=active / elapsed,
                  energy_J=energy_mj / 1000, mJ_per_image=energy_mj / samples,
                  mean_W=energy_mj / (1000 * elapsed), images_s=samples / elapsed,
                  active_images_s=samples / active, peak_allocated_MiB=peak / 2**20,
                  loss=sum(r["loss"] * r["n"] for r in rows) / samples,
                  top1=100 * sum(r["correct"] for r in rows) / samples)
    stages = ("forward", "backward", "update") if training else ("forward",)
    if training and any("graph" in row for row in rows):
        # Replay provides only the composite duration. Never present it
        # as backward time, including when a short tail runs eagerly.
        result["graph_updates"] = sum(row["graph"] for row in rows)
        result["eager_updates"] = len(rows) - result["graph_updates"]
        stages = ("step",)
    for stage in stages:
        ms = sum(r[stage] for r in rows)
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError("invalid CUDA event duration")
        result[stage + "_ms"] = ms
        result[stage + "_images_s"] = 1000 * samples / ms
    return result


def _step(model, name, images, labels, cfg, rng, opt, events, probe=False):
    train = opt is not None
    with torch.set_grad_enabled(train):
        labels = labels.cuda(non_blocking=True)
        spikes = train_cifar._encode(cfg, images.cuda(non_blocking=True), rng)
        inputs = spikes if is_packed(name) else spikes.unpack().float()
        if train:
            opt.zero_grad(set_to_none=True)
        a, b, c, d = events
        a.record()
        logits = run(model, name, inputs).mean(0)
        loss = F.cross_entropy(logits, labels)
        b.record()
        if train:
            if probe and name == "sj_cupy" and not has_atgf(loss):
                raise RuntimeError("SJ CuPy training graph missing ATGF")
            loss.backward()
            c.record()
            opt.step()
            d.record()
        correct = (logits.detach().argmax(1) == labels).sum()
        torch.cuda.synchronize()
        row = dict(n=len(labels), loss=loss.item(), correct=correct.item(), forward=a.elapsed_time(b))
        if train:
            row.update(backward=b.elapsed_time(c), update=c.elapsed_time(d))
        if not math.isfinite(row["loss"]):
            raise FloatingPointError("nonfinite training or evaluation loss")
        return row, spikes.payload


def _graph_step(graph, model, name, images, labels, cfg, rng, opt, events):
    if len(labels) != cfg.batch_size:
        row, payload = _step(model, name, images, labels, cfg, rng, opt, events)
        row["step"] = row["forward"] + row["backward"] + row["update"]
        row["graph"] = False
        return row, payload

    labels = labels.cuda(non_blocking=True)
    spikes = train_cifar._encode(cfg, images.cuda(non_blocking=True), rng)
    events[0].record()
    loss, logits = graph(spikes, labels)
    events[1].record()
    correct = (logits.argmax(1) == labels).sum()
    torch.cuda.synchronize()
    return dict(n=len(labels), loss=loss.item(), correct=correct.item(), graph=True,
                step=events[0].elapsed_time(events[1])), spikes.payload


def _phase(model, name, cfg, loader, rng, opt, board, duty, limit, graph=None):
    training = opt is not None
    model.train(training)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    rows, digest = [], sha256()
    cool(board)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = board.energy()
    start = time.perf_counter()
    with batches(loader, limit or None, cfg.async_prefetch) as it:
        for batch in range(min(len(loader), limit or len(loader))):
            before = time.perf_counter()
            images, labels, host_labels = next(it)
            load_time = time.perf_counter() - before
            if graph is None:
                row, payload = _step(model, name, images, labels, cfg, rng, opt, events)
            else:
                row, payload = _graph_step(graph, model, name, images, labels, cfg, rng, opt, events)
            # Audit the exact training input stream (and labels) across methods.
            digest.update(payload.cpu().numpy().tobytes())
            digest.update(host_labels.numpy().tobytes())
            del payload
            row["active"] = time.perf_counter() - before
            row["load"] = load_time
            rows.append(row)
            temp = board.sample()
            if (batch + 1) % 100 == 0:
                print(name, "train" if training else "eval", batch + 1, temp, flush=True)
            time.sleep(row["active"] * (1 / duty - 1))
            # The driver guard also rejects new compute clients on every poll.
            if temp >= 73:
                cool(board)
    elapsed = time.perf_counter() - start
    delta = board.energy() - initial
    board.sample()
    result = _aggregate(rows, elapsed, delta, torch.cuda.max_memory_allocated(), training)
    # Resetting peaks keeps the graph pool and cache. Include both here.
    result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
    result["load_ms"] = 1000 * sum(r["load"] for r in rows)
    if not limit and result["samples"] != len(loader.dataset):
        raise RuntimeError("incomplete epoch")
    result["input_sha256"] = digest.hexdigest()
    return result


def _one(name, cfg, state, board, opts):
    def fresh():
        base = PackedResNet(**train_cifar._model_config(cfg), backend="cuda")
        base.load_state_dict(state["model"], strict=True)
        model = clone(name, base.cuda()).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=opts.lr, momentum=cfg.momentum,
                                    weight_decay=cfg.weight_decay)
        return model, optimizer

    # Warm up a disposable model. Restore every weight and BN buffer afterwards.
    model, opt = fresh()
    val = train_cifar._loader(cfg, False, train_cifar._eval_rng(cfg, loader=True))
    images, labels = next(iter(val))
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for i in range(3):
        _step(model, name, images, labels, cfg, train_cifar._eval_rng(cfg), opt, events, i == 0)
        board.sample()
    del model, opt, events
    model, opt = fresh()
    graph = None
    if name == "graph_sgd":
        # Capture from a disposable validation batch before resetting
        # training RNGs. This leaves the sampled stream and SGD state intact.
        if len(labels) != cfg.batch_size:
            raise ValueError("capture needs a complete validation batch")
        cool(board)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = board.energy()
        setup = time.perf_counter()
        example = train_cifar._encode(cfg, images.cuda(), train_cifar._eval_rng(cfg))
        graph = PackedTrainingGraph(model, example, labels.cuda(), optimizer=opt, compact_pool=True)
        torch.cuda.synchronize()
        setup = dict(seconds=time.perf_counter() - setup, energy_J=(board.energy() - initial) / 1000,
                     peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)
        board.sample()
        del example
    del images, labels
    torch.random.default_generator.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    shuffle = torch.Generator().manual_seed(cfg.seed + 1)
    encoder = torch.Generator(device="cuda").manual_seed(cfg.seed + 2)
    train = train_cifar._loader(cfg, True, shuffle)
    report = []
    for _ in range(opts.epochs):
        score = _phase(model, name, cfg, train, encoder, opt, board, opts.duty, opts.train_batches, graph)
        if graph is not None:
            if score["graph_updates"] == 0:
                raise RuntimeError("training needs at least one full batch to measure graph replay")
            if not report:
                score["graph_setup"] = setup
            if len(report) + 1 == opts.epochs:
                graph = None
        opt.zero_grad(set_to_none=True)
        evaluation = _phase(model, name, cfg, val, train_cifar._eval_rng(cfg), None, board,
                            opts.duty, opts.eval_batches)
        report.append(dict(train=score, validation=evaluation,
                           total_J=score["energy_J"] + evaluation["energy_J"]))
        print(name, score["samples"], round(score["mJ_per_image"], 3),
              round(score["backward_images_s"], 2) if "backward_images_s" in score else "graph", evaluation["top1"], board.peak, flush=True)
    from snngrow.training._cifar_batch import CIFARCollate, _IndexedBatch
    if isinstance(train.collate_fn, _IndexedBatch):
        collation = "native_pinned"
    elif isinstance(train.collate_fn, CIFARCollate):
        collation = "numpy"
    else:
        collation = "torchvision"
    return report, collation


def _check_inputs(results):
    signatures = [[(r["train"]["input_sha256"], r["validation"]["input_sha256"])
                   for r in runs] for runs in results.values()]
    if not signatures or not signatures[0] or any(s != signatures[0] for s in signatures[1:]):
        raise RuntimeError("unmatched inputs across methods")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--async-prefetch", action="store_true", help="one ahead on a dedicated CUDA stream")
    parser.add_argument("--cifar-loader", choices=("torchvision", "batch"), default="batch")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--duty", type=float, default=.55)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batches", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=0)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--methods", nargs="+", default=["saved", "torch", "sj_torch", "sj_cupy"],
                        choices=["torch", "sj_torch", "sj_cupy", "saved", "replay", "graph_sgd"])
    opts, rest = parser.parse_known_args(argv)
    if (opts.device_index < 0 or not .1 <= opts.duty <= .75 or opts.epochs < 1
            or not math.isfinite(opts.lr) or opts.lr <= 0
            or min(opts.train_batches, opts.eval_batches) < 0
            or len(set(opts.methods)) != len(opts.methods)):
        parser.error("invalid thermal, training or method settings")
    args, cfg, state = compare_cifar._arguments(rest, description=__doc__, batch_size=64, batches=1,
                                                 track_source=True)
    if (args.test or args.output.exists() or args.output.suffix != ".json" or not cfg.val_size
            or args.no_training_probe or args.max_eval_batches != 1):
        parser.error("use validation, --eval-batches, training probe and a new .json output")
    cfg.cifar_loader = opts.cifar_loader
    cfg.async_prefetch = opts.async_prefetch
    if cfg.async_prefetch and (cfg.workers or cfg.cifar_loader != "batch"):
        parser.error("async lookahead requires zero workers and the batch loader")
    # Bind independent policy measurements to the same checkpoint without
    # storing its name, path or contents in reports.
    digest = sha256()
    with args.resume.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    after = args.resume.stat()
    if any(getattr(after, k) != getattr(args.source_stat, k)
           for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
        raise RuntimeError("checkpoint changed while loading or hashing")
    board = Board(opts.device_index)
    board.attach()
    import cupy
    if (torch.cuda.current_stream() != torch.cuda.default_stream()
            or cupy.cuda.get_current_stream().ptr != torch.cuda.current_stream().cuda_stream):
        raise RuntimeError("use a shared default stream")
    result = dict(dataset=cfg.dataset, model=cfg.model, source_epoch=state["epoch"],
                  profile=cfg.profile, neuron=cfg.neuron, cnf=cfg.cnf, val_size=cfg.val_size,
                  source_sha256=digest.hexdigest(), workers=cfg.workers,
                  **vars(opts), limited=bool(opts.train_batches or opts.eval_batches),
                  seed=cfg.seed, validation_seed=cfg.validation_seed, batch=cfg.batch_size,
                  steps=cfg.steps, bn_mode=cfg.bn_mode, add_backend=cfg.add_backend,
                  momentum=cfg.momentum, weight_decay=cfg.weight_decay, encoding=cfg.encoding,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cupy=cupy.__version__,
                  dtype="FP32", tf32=False, results={},
                  protocol="Fresh SGD on identical starting weights with independent optimizer states. "
                           "Energy includes data iteration, spike encoding, dense unpack for references, "
                           "input hashing, SGD and pacing. Excludes setup, warmup, inter-phase cooling "
                           "and file writes. CUDA event stages exclude input preparation and metrics.")
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        for name in opts.methods:
            report, collation = _one(name, cfg, state, board, opts)
            if result.setdefault("collation", collation) != collation:
                raise RuntimeError("input collation changed between methods")
            result["results"][name] = report
            _check_inputs(result["results"])
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    result["peak_sampled_C"] = board.peak
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
