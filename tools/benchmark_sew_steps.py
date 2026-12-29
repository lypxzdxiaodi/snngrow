# SPDX-License-Identifier: Apache-2.0
"""Matched FP32 CUDA Graph training windows, including an actual SGD update.

Use one visible idle GPU. --device-index is its physical NVML index. Every
window starts at the same trusted checkpoint with zero momentum buffers.
Warmup, capture, input preparation and correctness checks are untimed.
"""
import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
from statistics import median
import time

import torch

from snngrow.experimental import PackedResNet, _backend
from snngrow.training import cifar
from ._board_energy import cool
from .benchmark_real_triple import _order
from .benchmark_sew_training import (_aggregate, _compare_step, _model, _native,
                                     _prepare, _same)
from .benchmark_tile_energy import Board
from .resnet_reference import run


def _input(batch, name, device="cuda"):
    packed, labels = batch
    x = packed.unpack().float() if name == "torch" else packed
    return x.to(device), labels.to(device)


def _optimizer(model, cfg, lr):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay, foreach=False)
    # With zero dampening the first update from a zero buffer equals fresh SGD.
    # Preallocate every buffer so capture never records a first-step-only path.
    if cfg.momentum:
        for p in model.parameters():
            opt.state[p]["momentum_buffer"] = torch.zeros_like(p)
    return opt


@torch.no_grad()
def _restore(model, base, opt):
    model.load_state_dict(base.state_dict())
    for state in opt.state.values():
        state["momentum_buffer"].zero_()


def _memory(empty, ready, eager, capture):
    if not 0 <= empty <= ready <= min(eager, capture):
        raise ValueError("inconsistent allocation counters")
    return dict(eager_peak_MiB=eager / 2**20, eager_working_MiB=(eager - ready) / 2**20,
                eager_total_MiB=(eager - empty) / 2**20, capture_peak_MiB=capture / 2**20,
                capture_total_MiB=(capture - empty) / 2**20, idle_MiB=empty / 2**20,
                model_optimizer_input_MiB=(ready - empty) / 2**20)


def _snapshot(model, y, loss):
    def cpu(t):
        return t.detach().to("cpu", copy=True)

    return (cpu(y), loss.item(), {k: cpu(p.grad) for k, p in model.named_parameters()},
            {k: cpu(t) for k, t in model.named_buffers()},
            {k: cpu(p) for k, p in model.named_parameters()})


def _verify(expected, actual):
    if not (_same(expected[0], actual[0]) and expected[1] == actual[1] and
            all(a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
                for a, b in zip(expected[2:], actual[2:]))):
        raise AssertionError("captured update differs from eager replay")


def _capture_update(base, name, batches, cfg, args, board, verify, check_graph=None, update_fn=None):
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cool(board)
    empty = torch.cuda.memory_allocated()
    model = _model(base, name).cuda()
    if name == "ifbn":
        model.fuse_if_bn_backward_(True)
    opt = _optimizer(model, cfg, args.lr)
    x, labels = _input(batches[0], name)

    def update():
        if update_fn is not None:
            return update_fn(model, opt, x, labels)
        opt.zero_grad(set_to_none=True)
        y = run(model, name, x).mean(0)
        loss = torch.nn.functional.cross_entropy(y, labels)
        if check_graph is not None and not torch.cuda.is_current_stream_capturing():
            check_graph(loss)
        loss.backward()
        opt.step()
        return y.detach(), loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        update()
        stream.synchronize()
        _restore(model, base, opt)
        opt.zero_grad(set_to_none=True)
        stream.synchronize()
        ready = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y, ce = update()
        stream.synchronize()
        eager = torch.cuda.max_memory_allocated()
        expected = _snapshot(model, y, ce) if verify else None
        del y, ce
        opt.zero_grad(set_to_none=True)
        _restore(model, base, opt)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.graph(graph, stream=stream):
            y, ce = update()
        captured = torch.cuda.max_memory_allocated()
        graph.replay()
        stream.synchronize()
        if verify:
            _verify(expected, _snapshot(model, y, ce))
        # Keep exactly the parameter, gradient, BN and momentum storage to
        # which the graph refers. Reset state before timing the first update.
        _restore(model, base, opt)
        stream.synchronize()
    torch.cuda.current_stream().wait_stream(stream)
    memory = _memory(empty, ready, eager, captured)
    return model, opt, x, labels, graph, y, ce, memory, expected


def _window(base, name, batches, cfg, args, board, verify):
    model, opt, x, labels, graph, y, ce, memory, expected = _capture_update(
        base, name, batches, cfg, args, board, verify)
    # The staging queue is measured separately from single-batch peaks.
    data = [_input(pair, name) for pair in batches]
    torch.cuda.synchronize()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    cool(board)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    initial = board.energy()
    start = time.perf_counter()
    for value, target in data:
        before = time.perf_counter()
        a.record()
        if name == "torch":
            x.copy_(value)
        else:
            x._data.copy_(value._data)
        labels.copy_(target)
        graph.replay()
        b.record()
        correct = (y.argmax(1) == labels).sum()
        torch.cuda.synchronize()
        active = time.perf_counter() - before
        if not math.isfinite(ce.item()):
            raise FloatingPointError("nonfinite SGD loss")
        rows.append(dict(n=len(labels), active=active, step=a.elapsed_time(b),
                         graph=True, loss=ce.item(), correct=correct.item()))
        board.sample()
        time.sleep(active * (1 / args.duty - 1))
    elapsed = time.perf_counter() - start
    delta = board.energy() - initial
    board.sample()
    result = _aggregate(rows, elapsed, delta, torch.cuda.max_memory_allocated(), True)
    result.update(memory, peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)
    return result, expected


def benchmark(cfg, state, args, board, prior=None):
    prepared, digest = _prepare(cfg, args.steps)
    # No other backend's model, optimizer, inputs or graph remains on GPU.
    batches = [(x.to("cpu"), y.cpu()) for x, _, y in prepared]
    del prepared
    base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(state["model"])
    names = ["ordered", "torch"]
    if prior is not None:
        names.append("prior")
    if args.replay:
        names.append("replay")
    comparisons, windows = {}, []
    for i in range(args.pairs):
        row = {}
        for name in _order(names, i):
            with _native(prior if name == "prior" else None):
                row[name], probe = _window(base, name, batches, cfg, args, board, i == 0)
            if i == 0:
                if name == "ordered":
                    reference = probe[:4]
                else:
                    comparisons[name] = _compare_step(reference, probe[:4], exact=False)
            del probe
        windows.append(row)
    summary = {}
    for name in names:
        keys = ("active_images_s", "step_images_s", "mJ_per_image", "active_fraction",
                "eager_peak_MiB", "eager_total_MiB", "eager_working_MiB",
                "capture_peak_MiB", "capture_total_MiB", "peak_allocated_MiB",
                "peak_reserved_MiB", "loss", "top1")
        summary[name] = {key: median(r[name][key] for r in windows) for key in keys}
        print(name, summary[name], flush=True)
    return dict(input_sha256=digest, seed=cfg.seed, epoch=state["epoch"],
                model=cfg.model, batch=cfg.batch_size, time_steps=cfg.steps,
                dtype="FP32", tf32=False, lr=args.lr, momentum=cfg.momentum,
                weight_decay=cfg.weight_decay, updates_per_window=args.steps,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cudnn=torch.backends.cudnn.version(), target_duty=args.duty,
                peak_sampled_C=board.peak, first_graph_step_equal_to_eager=True,
                first_batch_vs_ordered=comparisons, summary=summary, windows=windows,
                scope="CUDA Graph CE, backward and SGD. Each call includes device input copy. "
                      "Active time includes metrics and synchronization. Board energy includes "
                      "pauses. Eager and capture peaks are one batch. Total subtracts idle. "
                      "Working subtracts model, optimizer and input. Peak allocated and reserved "
                      "during replay include the staged queue. Reserved includes allocator caches. "
                      "Identical short windows, no convergence estimate.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--pairs", type=int, default=4, help="even number of alternating windows")
    p.add_argument("--steps", type=int, default=5, help="SGD updates per measured window")
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--duty", type=float, default=.08)
    p.add_argument("--replay", action="store_true", help="include packed activation recomputation")
    args = p.parse_args(argv)
    if (not 2 <= args.pairs <= 32 or args.pairs % 2 or not 1 <= args.steps <= 64
            or not .05 <= args.duty <= .5 or args.device_index < 0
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
