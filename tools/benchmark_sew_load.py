# SPDX-License-Identifier: Apache-2.0
"""Continuous FP32 SEW-ResNet18 training bursts, with cooling between windows.

With --fresh the trusted checkpoint supplies configuration only. The model
starts at a common random initialization and carries weights, BN statistics
and momentum across successive disjoint batches. Otherwise every window
restarts at the same checkpoint with fresh momentum for paired performance.
Use one idle visible GPU. Its physical NVML index must match --device-index.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean, median
import time

import torch

from snngrow.experimental import PackedResNet, _backend
from snngrow.training import cifar
from .benchmark_real_triple import _order
from .benchmark_sew_steps import _capture_update, _input, _restore
from .benchmark_sew_training import _compare_step, _native, _prepare
from .benchmark_tile_energy import Board


def _count_fused(loss):
    seen, stack = set(), [loss.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is not None and fn not in seen:
            seen.add(fn)
            stack.extend(edge[0] for edge in fn.next_functions)
    return sum(type(fn).__name__ == "_FusedIFBNBackward" for fn in seen)


def _start(board, target):
    for _ in range(180):
        t = board.sample()
        if t <= target:
            return t
        time.sleep(.5)
    raise RuntimeError("GPU did not cool to the requested starting temperature")


def _score(losses, correct, batch):
    if not losses or len(losses) != len(correct) or batch <= 0:
        raise ValueError("expected complete batches")
    if not all(math.isfinite(x) for x in losses):
        raise FloatingPointError("non-finite training loss")
    return dict(loss=mean(losses), top1=100 * sum(correct) / (len(correct) * batch))


def _burst(state, name, batches, args, board):
    model, opt, x, labels, graph, y, ce = state
    data = [_input(pair, name) for pair in batches]
    losses = torch.empty(len(data), device="cuda")
    hits = torch.empty(len(data), device="cuda", dtype=torch.long)
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    initial = peak = _start(board, args.start_temp)
    e0 = board.energy()
    start = time.perf_counter()
    # Time contiguous updates separately from paced aggregate energy.
    # NVML's cumulative counter can lag a very short kernel sequence.
    active = event_ms = 0.
    chunk = args.chunk or len(data)
    for start_idx in range(0, len(data), chunk):
        if start_idx:
            # A single queued step has a smaller temperature excursion.
            # Keep the same hard stop and poll after every group.
            _start(board, 57 if chunk == 1 else 55)
        before = time.perf_counter()
        a.record()
        stop = min(len(data), start_idx + chunk)
        for i in range(start_idx, stop):
            value, target = data[i]
            if name == "torch":
                x.copy_(value)
            else:
                x._data.copy_(value._data)
            labels.copy_(target)
            graph.replay()
            losses[i].copy_(ce)
            hits[i].copy_((y.argmax(1) == labels).sum())
            if (i - start_idx + 1) % 4 == 0:
                torch.cuda.synchronize()
                peak = max(peak, board.sample())
                if peak >= 66:
                    raise RuntimeError("GPU reached 66 C, shorten the window or cool further")
        b.record()
        b.synchronize()
        elapsed = time.perf_counter() - before
        active += elapsed
        event_ms += a.elapsed_time(b)
        peak = max(peak, board.sample())
        if peak >= 66:
            raise RuntimeError("GPU reached 66 C, reduce chunk size")
        if args.chunk:
            time.sleep(elapsed * (1. / args.duty - 1.))
    seconds = time.perf_counter() - start
    # Give short, uninterrupted windows a fixed metering tail. Report
    # this separately so it never enters throughput or active time.
    if not args.chunk:
        time.sleep(.5)
    delta = board.energy() - e0
    meter = time.perf_counter() - start
    peak = max(peak, board.sample())
    if peak >= 66 or delta <= 0:
        raise RuntimeError("invalid thermal or energy window")
    losses, hits = losses.tolist(), hits.tolist()
    n = len(data) * len(labels)
    return dict(seconds=seconds, samples=n, images_s=n / seconds, energy_J=delta / 1000,
                mJ_per_image=delta / n, meter_s=meter, mean_W=delta / (1000 * meter),
                active_s=active, active_images_s=n / active,
                event_ms=event_ms, start_C=initial, peak_C=peak,
                step_loss=losses, step_correct=hits, **_score(losses, hits, len(labels)))


def _summary(windows, name, batch):
    rows = [w[name] for w in windows]
    count = sum(r["samples"] for r in rows)
    losses = [v for r in rows for v in r["step_loss"]]
    correct = [v for r in rows for v in r["step_correct"]]
    k = max(1, len(losses) // 4)
    return dict(images_s=median(r["images_s"] for r in rows),
                mJ_per_image=median(r["mJ_per_image"] for r in rows),
                pooled_images_s=count / sum(r["seconds"] for r in rows),
                pooled_mJ_per_image=1000 * sum(r["energy_J"] for r in rows) / count,
                first_quarter=_score(losses[:k], correct[:k], batch),
                last_quarter=_score(losses[-k:], correct[-k:], batch),
                **_score(losses, correct, batch))


def benchmark(cfg, state, args, board, prior):
    count = args.steps * (args.windows if args.fresh else 1)
    prepared, digest = _prepare(cfg, count)
    batches = [(x.to("cpu"), y.cpu()) for x, _, y in prepared]
    del prepared
    torch.manual_seed(cfg.seed)
    base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    if not args.fresh:
        base.load_state_dict(state["model"])
    names = ["ordered", "torch"]
    if prior is not None:
        names.append("prior")
    if args.ifbn:
        names.append("ifbn")

    states, comparisons, memory, fused = {}, {}, {}, {}
    for name in names:
        def inspect(loss):
            fused[name] = _count_fused(loss)
            if (name == "ifbn") != (fused[name] > 0):
                raise RuntimeError(f"unexpected IF-BN graph for {name}")

        _start(board, args.start_temp)
        with _native(prior if name == "prior" else None):
            *states_for_name, memory[name], probe = _capture_update(
                base, name, batches, cfg, args, board, True, inspect)
        states[name] = states_for_name
        if name == "ordered":
            reference = probe[:4]
        else:
            comparisons[name] = _compare_step(reference, probe[:4], exact=name == "prior")
            if name == "ifbn" and comparisons[name]["max_abs_logits"] != 0:
                raise AssertionError("IF-BN changed the initial forward pass")
        del probe

    windows = []
    for i in range(args.windows):
        offset = i * args.steps if args.fresh else 0
        group = batches[offset:offset + args.steps]
        row = {}
        for name in _order(names, i):
            model, opt = states[name][:2]
            if not args.fresh:
                _restore(model, base, opt)
            row[name] = _burst(states[name], name, group, args, board)
            print(i, name, *(round(row[name][k], 4) for k in
                            ("images_s", "mJ_per_image", "loss", "top1", "peak_C")), flush=True)
        windows.append(row)
    summary = {name: _summary(windows, name, cfg.batch_size) for name in names}
    for name in names:
        summary[name]['active_images_s'] = median(w[name]['active_images_s'] for w in windows)
    return dict(input_sha256=digest, seed=cfg.seed, fresh=args.fresh,
                initial_epoch=0 if args.fresh else state["epoch"], model=cfg.model,
                batch=cfg.batch_size, time_steps=cfg.steps, steps_per_window=args.steps,
                chunk=args.chunk, target_duty=args.duty if args.chunk else None,
                lr=args.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
                dtype="FP32", tf32=False, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cudnn=torch.backends.cudnn.version(),
                start_limit_C=args.start_temp, peak_sampled_C=board.peak,
                first_graph_step_equal_to_eager=True, first_batch_vs_ordered=comparisons,
                fused_backward_nodes=fused, memory=memory, windows=windows, summary=summary,
                scope="CUDA Graph SGD. Active time includes device copy, CE, backward, "
                      "SGD, training metrics and thermal checks. Energy includes within-window "
                      "pacing, or a 0.5 s tail for unpaced bursts. Excludes staging and cooling "
                      "between windows. Total allocation subtracts the pre-existing graphs. "
                      "Use first/last quarters only for fresh, sequential training.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--windows", type=int, default=4)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--chunk", type=int, default=0,
                   help="consecutive updates per paced group, 0 for no pauses")
    p.add_argument("--duty", type=float, default=.08)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--start-temp", type=int, default=50)
    p.add_argument("--ifbn", action="store_true")
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args(argv)
    if (not 1 <= args.windows <= 64 or not 1 <= args.steps <= 128
            or not 0 <= args.chunk <= args.steps or not .02 <= args.duty <= .5
            or (args.fresh and args.windows * args.steps > 1024)
            or not 45 <= args.start_temp <= 55 or args.device_index < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or args.output.exists() or args.output.suffix != ".json"):
        p.error("invalid settings or output file")
    board = Board(args.device_index)
    try:
        board.attach()
        cfg, state = cifar._arguments([
            "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
            "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
            "--amp", "off", "--batch-size", "32", "--workers", "0"])
        if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
                or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
            p.error("requires full CIFAR-10 SEW-ResNet18 ADD IF at four time steps")
        prior = None
        if args.baseline:
            spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
            prior = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(prior)
            if prior is _backend.cuda_extension():
                raise ValueError("baseline must be a different extension")
        if not torch.backends.cudnn.is_available():
            raise RuntimeError("cuDNN required")
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                            allow_tf32=False):
                result = benchmark(cfg, state, args, board, prior)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
