# SPDX-License-Identifier: Apache-2.0
"""Compare training-mode SEW-ADD IF spikes with native PyTorch AMP.

Use a trusted full CIFAR-10 SEW-ResNet18 checkpoint. Each mode sees exactly
the same encoded batch and starts with the same parameters and BN buffers.
Instrumentation runs outside the timing and energy benchmarks.
"""
import argparse
from contextlib import ExitStack
import copy
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import torch

from snngrow.experimental import PackedConvBNNeuron, PackedResNet
from snngrow.experimental.tensorcore import packed_tensor_cores
from snngrow.training import cifar
from .benchmark_sew_precision import _flags
from .benchmark_sew_training import _prepare
from .benchmark_tile_energy import Board
from .resnet_reference import torch_resnet


_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def _packed(model, spikes):
    # A module forward hook on a projection or first branch disables
    # _can_chain. Observe only the private torch-BN path on this model.
    outputs = {}

    def record(name, original, *args, **kwargs):
        result = original(*args, **kwargs)
        if name in outputs:
            raise RuntimeError(f"repeated packed neuron {name}")
        outputs[name] = result[0].detach()
        return result

    with ExitStack() as stack:
        for name, unit in model.named_modules():
            if isinstance(unit, PackedConvBNNeuron):
                wrapper = partial(record, name + ".cell", unit._torch_bn)
                stack.enter_context(patch.object(unit, "_torch_bn", wrapper))
        sequence = model(spikes, return_sequence=True)
    if len(outputs) != 20:
        raise RuntimeError(f"expected 20 packed neuron outputs, got {len(outputs)}")
    return sequence.detach().float().mean(0), outputs


def _dense(model, x):
    names = {module: name for name, module in model.named_modules()}
    outputs = {}

    def observe(cell, events, levels):
        name = names[cell]
        if name in outputs:
            raise RuntimeError(f"repeated reference neuron {name}")
        levels = levels.detach()
        outputs[name] = events.detach().bool(), levels.eq(0), levels.isfinite().all()

    sequence = torch_resnet(model, x, observer=observe)
    if len(outputs) != 20:
        raise RuntimeError(f"expected 20 reference neuron outputs, got {len(outputs)}")
    if not torch.stack([finite for _, _, finite in outputs.values()]).all():
        raise FloatingPointError("nonfinite reference IF voltage")
    return sequence.detach().float().mean(0), outputs


def _compare(reference, candidate, labels):
    expected, dense = reference
    actual, packed = candidate
    if dense.keys() != packed.keys() or not dense:
        raise RuntimeError("dense and packed neuron names differ or are empty")
    if actual.shape != expected.shape or labels.shape != expected.shape[:1]:
        raise ValueError("inconsistent readout shapes")
    error = (actual - expected).abs()
    if not error.isfinite().all():
        raise FloatingPointError("nonfinite readout difference")

    layers = []
    # Packed order matters. torch_resnet visits a projection before its
    # sibling second neuron, so matching by execution index is invalid.
    for name, spikes in packed.items():
        events, ties, _ = dense[name]
        if spikes.shape != events.shape:
            raise ValueError(f"inconsistent logical shape at {name}")
        bits = spikes.unpack()
        flip = bits != events
        counts = torch.stack([events.sum(), bits.sum(), ties.sum(), (ties & flip).sum(),
                              *flip.flatten(1).sum(1)]).tolist()
        layers.append(dict(cell=name, bits=events.numel(), torch_spikes=counts[0],
                           packed_spikes=counts[1], torch_threshold_ties=counts[2],
                           flips_at_ties=counts[3], flips=sum(counts[4:]),
                           flips_by_step=counts[4:]))
    totals = {key: sum(row[key] for row in layers) for key in
              ("bits", "torch_spikes", "packed_spikes", "torch_threshold_ties",
               "flips", "flips_at_ties")}
    y, ref = actual.argmax(1), expected.argmax(1)
    return dict(**totals, flip_fraction=totals["flips"] / totals["bits"],
                first_flip=next((r["cell"] for r in layers if r["flips"]), None),
                samples=len(labels), prediction_changes=(y != ref).sum().item(),
                torch_correct=(ref == labels).sum().item(), packed_correct=(y == labels).sum().item(),
                logits_max_abs=error.max().item(), logits_mean_abs=error.mean().item(),
                layers=layers)


def _forward_counts(name, calls):
    if calls.get("forward") != 13:
        raise RuntimeError("expected thirteen packed 3x3 MMA forwards")
    if name in ("reuse", "match_amp", "channel") and calls.get("layout_reuses") != 3:
        raise RuntimeError("expected three shared projection layouts")
    if calls.get("channel_forwards", 0) != (6 if name == "channel" else 0):
        raise RuntimeError(f"incorrect native channel dispatch in {name}")
    counts = dict(mma_forwards=calls["forward"])
    if name == "channel":
        counts["channel_forwards"] = calls["channel_forwards"]
    return counts


@torch.enable_grad()
def benchmark(cfg, state, args, board):
    if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
            or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
        raise ValueError("requires full CIFAR-10 SEW-ResNet18 ADD IF at four time steps")
    if not 1 <= args.batches <= 32:
        raise ValueError("expected 1 to 32 batches")
    dtype = _DTYPES[args.dtype]
    prepared, digest = _prepare(cfg, args.batches)
    config = cifar._model_config(cfg)
    config.update(add_backend="ordered", memory_efficient=False, bn_mode="torch")
    base = PackedResNet(**config, backend="cuda")
    base.load_state_dict(state["model"])
    base.fuse_if_bn_backward_(False)
    base.train().cuda()
    rows = []
    names = ("default", "reuse", "match_amp")
    if getattr(args, "compare_channels", False):
        names += ("channel",)
    with _flags(False):
        for spikes, dense, labels in prepared:
            board.sample()
            with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                reference = _dense(copy.deepcopy(base), dense)
            board.sample()
            row = {}
            for name in names:
                context = packed_tensor_cores(reuse_tiles=name != "default",
                                              match_amp=name in ("match_amp", "channel"),
                                              native_channels=name == "channel")
                with context as calls, torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                    candidate = _packed(copy.deepcopy(base), spikes)
                counts = _forward_counts(name, calls)
                row[name] = _compare(reference, candidate, labels)
                row[name].update(counts)
                board.sample()
            rows.append(row)
    return dict(dtype=args.dtype, batch=cfg.batch_size, time_steps=cfg.steps,
                initial_epoch=state["epoch"], seed=cfg.seed, input_sha256=digest,
                gpu=torch.cuda.get_device_name(), peak_sampled_C=board.peak, batches=rows,
                scope="Independent training forwards without updates. First flip follows packed "
                      "execution order. Counts include propagated differences. Ties mean native "
                      "AMP pre-reset voltage equals threshold. Logits are FP32 temporal means.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), required=True)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--compare-channels", action="store_true",
                        help="also probe AMP BN/IF with channel-packed hidden spikes")
    parser.add_argument("--device-index", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.suffix != ".json" or args.device_index < 0:
        parser.error("expected a new .json file and a nonnegative device index")
    board = Board(args.device_index)
    try:
        board.attach()
        if (torch.cuda.device_count() != 1 or not torch.backends.cudnn.is_available()
                or torch.cuda.get_device_capability()[0] < 8):
            parser.error("expose one idle SM80+ GPU with cuDNN")
        cfg, state = cifar._arguments([
            "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
            "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
            "--amp", "off", "--batch-size", "32", "--workers", "0"])
        result = benchmark(cfg, state, args, board)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as out:
            out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
