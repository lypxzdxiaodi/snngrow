# SPDX-License-Identifier: Apache-2.0
"""FP32 CIFAR-10 SEW-ResNet18 ADD updates on shared, prepared training batches.

Use a trusted training checkpoint and optionally --baseline with an ABI-compatible
ordered backend. Run in an isolated process exposing one idle GPU. The NVML
index must be the physical GPU index. --pairs 0 runs only the gradient probe.
Each measured window starts from the checkpoint and a fresh SGD optimizer.
Gross board energy includes pacing. Preparation and restoration are excluded.
"""
import argparse
import hashlib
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
from .benchmark_cifar_training import _compare, _native, _step
from .benchmark_real_triple import _order
from .benchmark_tile_energy import Board
from .benchmark_training_energy import _aggregate
from .resnet_reference import clone, run


def _same(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                            right.contiguous().reshape(-1).view(torch.uint8)))


def _compare_step(ref, actual, *, exact):
    metrics = _compare(ref, actual)
    metrics["bitwise"] = (_same(ref[0], actual[0]) and ref[1] == actual[1]
                          and all(_same(a[k], b[k]) for a, b in zip(ref[2:], actual[2:])
                                  for k in a))
    if exact and not metrics["bitwise"]:
        raise AssertionError(f"ordered baseline mismatch: {metrics}")
    return metrics


def _prepare(cfg, steps):
    # Freeze shuffle, augmentations and encoding once for all windows.
    torch.manual_seed(cfg.seed)
    loader = cifar._loader(cfg, True, torch.Generator().manual_seed(cfg.seed + 1))
    encoder = torch.Generator(device="cuda").manual_seed(cfg.seed + 2)
    batches, digest = [], hashlib.sha256()
    it = iter(loader)
    for _ in range(steps):
        images, labels = next(it)
        if len(labels) != cfg.batch_size:
            raise ValueError("expected full training batches")
        spikes = cifar._encode(cfg, images.cuda(), encoder)
        digest.update(spikes.payload.cpu().numpy().tobytes())
        digest.update(labels.numpy().tobytes())
        batches.append((spikes, spikes.unpack().float(), labels.cuda()))
    return batches, digest.hexdigest()


def _model(base, name):
    model = clone(name, base).train()
    # In this fixed model all multi-term convolutions qualify for fusion.
    # Explicit fused reproduces the previous auto choice on those inputs.
    if name in ("counted", "auto", "prior_auto"):
        for mod in model.modules():
            if hasattr(mod, "add_backend"):
                mod.add_backend = "fused" if name == "prior_auto" else name
    return model


@torch.no_grad()
def _first_flip(base, packed, dense, expected, expected_dense):
    """Untimed replay on fresh copies. Hooks never run in measured windows."""
    from .diagnose_cifar import _capture
    from .resnet_reference import torch_resnet

    model = _model(base, "ordered")
    names = {module: name for name, module in model.named_modules()}
    with _capture(model) as bits:
        logits = run(model, "ordered", packed).mean(0)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    order, differences = tuple(bits), {}

    def observe(cell, events, margin):
        mismatch = bits.pop(cell).unpack() != events
        if mismatch.any():
            differences[cell] = dict(cell=names[cell],
                                     flips_by_step=mismatch.flatten(1).sum(1).tolist(),
                                     min_abs_margin=margin[mismatch].abs().min().item())

    logits = torch_resnet(model, dense, observer=observe).mean(0)
    if bits:
        raise RuntimeError("incomplete neuron comparison")
    torch.testing.assert_close(logits, expected_dense, rtol=0, atol=0)
    return next((differences[cell] for cell in order if cell in differences), None)


def _window(model, name, data, opt, board, duty):
    a, b, c, d = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    torch.cuda.synchronize()
    cool(board)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    initial = board.energy()
    start = time.perf_counter()
    for packed, dense, labels in data:
        before = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        a.record()
        logits = run(model, name, dense if name == "torch" else packed).mean(0)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        b.record()
        loss.backward()
        c.record()
        opt.step()
        d.record()
        correct = (logits.detach().argmax(1) == labels).sum()
        torch.cuda.synchronize()
        active = time.perf_counter() - before
        if not math.isfinite(loss.item()):
            raise FloatingPointError("nonfinite training loss")
        rows.append(dict(n=len(labels), loss=loss.item(), correct=correct.item(),
                         active=active, forward=a.elapsed_time(b), backward=b.elapsed_time(c),
                         update=c.elapsed_time(d)))
        board.sample()
        time.sleep(active * (1 / duty - 1))
    elapsed = time.perf_counter() - start
    delta = board.energy() - initial
    board.sample()
    return _aggregate(rows, elapsed, delta, torch.cuda.max_memory_allocated(), True)


def benchmark(cfg, state, args, board, prior=None):
    data, digest = _prepare(cfg, args.steps if args.pairs else 1)
    base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(state["model"], strict=True)
    base.cuda().train()
    names = ["ordered", "counted", "torch", "auto"]
    if prior is not None:
        names.extend(("prior", "prior_auto"))
    packed, dense, labels = data[0]
    comparisons = {}
    for name in names:
        with _native(prior if name.startswith("prior") else None):
            probe = _step(_model(base, name), name, dense if name == "torch" else packed,
                          labels, retain=True)
        if name == "ordered":
            reference = probe
            loss = probe[1]
        else:
            comparisons[name] = _compare_step(
                reference, probe, exact=name in ("prior", "auto", "prior_auto"))
            if name == "torch":
                first_flip = _first_flip(base, packed, dense, reference[0], probe[0])
        del probe
        board.sample()
        time.sleep(.25)
    del reference

    windows = []
    for i in range(args.pairs):
        row = {}
        for name in _order(names, i):
            # SGD and BN buffers never survive a window. The base is untouched.
            model = _model(base, name)
            opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=cfg.momentum,
                                  weight_decay=cfg.weight_decay)
            with _native(prior if name.startswith("prior") else None):
                row[name] = _window(model, name, data, opt, board, args.duty)
            del model, opt
        windows.append(row)
    summary = {}
    if windows:
        for name in names:
            summary[name] = {key: median(row[name][key] for row in windows)
                             for key in ("active_images_s", "forward_images_s", "backward_images_s",
                                         "mJ_per_image", "active_fraction", "loss", "top1")}
            print(name, summary[name], flush=True)
    return dict(model=cfg.model, dataset=cfg.dataset, epoch=state["epoch"], seed=cfg.seed,
                batch=cfg.batch_size, time_steps=cfg.steps, updates_per_window=args.steps if windows else 0,
                lr=args.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
                dtype="FP32", tf32=False, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cudnn=torch.backends.cudnn.version(),
                target_duty=args.duty, input_sha256=digest, ordered_loss=loss,
                first_batch_vs_ordered=comparisons, first_torch_flip=first_flip,
                peak_sampled_C=board.peak,
                scope="Eager training on repeated windows of identical real batches. "
                      "Fresh SGD, CE, saved activations, torch BN. Excludes loading, encoding, "
                      "adaptation and restoration. Board energy includes pauses. Active time "
                      "includes synchronization. Allocator peak includes both prepared inputs. "
                      "Initial gradient probe only. No convergence estimate.",
                summary=summary, windows=windows)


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
    args = p.parse_args(argv)
    if (not 0 <= args.pairs <= 32 or args.pairs % 2 or not 1 <= args.steps <= 64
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
