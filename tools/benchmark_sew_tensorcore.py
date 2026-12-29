# SPDX-License-Identifier: Apache-2.0
"""Compare SEW-ResNet18 ADD training with native AMP, packed gates and packed MMA.

Run once per trusted CIFAR-10 checkpoint and precision on one idle SM80+ GPU.
Every batch is encoded once and shared across modes. Each window starts with
the same checkpoint, a fresh SGD momentum buffer and no IF-BN backward fusion.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from statistics import median

import torch

from snngrow.experimental import PackedResNet
from snngrow.training import cifar
from .benchmark_real_triple import _order
from .benchmark_sew_load import _burst, _count_fused, _start, _summary
from .benchmark_sew_precision import _check_state, _dense_update, _flags, _step
from .benchmark_sew_steps import _capture_update, _restore
from .benchmark_sew_training import _compare_step, _prepare
from .benchmark_tile_energy import Board
from .resnet_reference import run


_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
_BACKENDS = {"torch": "torch", "gate": "ordered", "tensorcore": "ordered",
             "reuse": "ordered", "matched": "ordered", "channel": "ordered"}


def _modes(args):
    if getattr(args, "compare_channels", False):
        return ("torch", "matched", "channel")
    if getattr(args, "compare_policies", False):
        return ("torch", "gate", "tensorcore", "reuse", "matched")
    return ("torch", "gate", "tensorcore")


def _audit_calls(audit, counts, name="tensorcore"):
    # The RGB stem and three 4x4 convolutions retain the gate implementation.
    # Three 1x1 stride-two shortcut projections use cuBLAS for dInput.
    expected = dict(forward=13, dinput=13, dweight=13, cublas=3)
    if name in ("reuse", "matched", "channel"):
        expected["layout_reuses"] = 3
    if name == "channel":
        # Two second convolutions per stage at 32, 16 and 8 pixels.
        expected.update(channel_forwards=6, channel_dweights=6, counted_dweights=3)
    elif any(counts.get(k) for k in ("channel_forwards", "channel_dweights", "counted_dweights")):
        raise RuntimeError(f"unexpected native channel dispatch in {name}")
    calls = {k: counts.get(k) for k in expected}
    if calls != expected:
        raise RuntimeError(f"incomplete packed dispatch: expected {expected}, got {calls}")
    audit["calls_per_update"] = calls


def _packed_update(dtype, scale, audit, name):
    use_mma = name != "gate"
    share = name in ("reuse", "matched", "channel")
    matched = name in ("matched", "channel")
    from snngrow.experimental.tensorcore import packed_tensor_cores

    def update(model, opt, x, labels):
        opt.zero_grad(set_to_none=True)
        context = (packed_tensor_cores(reuse_tiles=share, match_amp=matched,
                                       native_channels=name == "channel")
                   if use_mma else nullcontext())
        with context as calls:
            with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                seq = run(model, "ordered", x)
            y = seq.float().mean(0)
            loss = torch.nn.functional.cross_entropy(y, labels)
            if "readout_dtype" not in audit:
                if _count_fused(loss):
                    raise RuntimeError("packed AMP comparison requires unfused IF-BN")
                audit.update(readout_dtype=str(seq.dtype), fused_backward_nodes=0)
            _step(loss, model, opt, scale)
            if use_mma:
                # Check dispatch on eager updates and graph capture, before
                # the captured work can be used for timed replays.
                _audit_calls(audit, calls, name)
        return y.detach(), loss.detach()

    return update


def _comparisons(probes):
    return {f"{mode}_vs_{ref}": _compare_step(probes[ref], probes[mode], exact=False)
            for mode, ref in (("gate", "torch"), ("tensorcore", "torch"),
                              ("tensorcore", "gate"), ("reuse", "tensorcore"),
                              ("reuse", "torch"), ("matched", "reuse"), ("matched", "torch"),
                              ("channel", "torch"), ("channel", "matched"))
            if mode in probes and ref in probes}


def _capture(base, name, batches, cfg, args, board):
    dtype = _DTYPES[args.dtype]
    scale = 32. if dtype == torch.float16 else 1.
    audit = dict(tf32_allowed=False, loss_scale=scale)
    update = (_dense_update(dtype, scale, audit) if name == "torch"
              else _packed_update(dtype, scale, audit, name))
    _start(board, args.start_temp)
    with _flags(False):
        *state, memory, probe = _capture_update(
            base, _BACKENDS[name], batches, cfg, args, board, True, update_fn=update)
    tensors = [probe[0], *(v for group in probe[2:] for v in group.values())]
    if not math.isfinite(probe[1]) or not all(torch.isfinite(v).all() for v in tensors):
        raise FloatingPointError(f"nonfinite first step in {name}")
    return state, memory, probe[:4], audit


def benchmark(cfg, state, args, board):
    if torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("requires SM80+")
    prepared, digest = _prepare(cfg, args.steps)
    batches = [(x.to("cpu"), y.cpu()) for x, _, y in prepared]
    del prepared
    config = cifar._model_config(cfg)
    config.update(add_backend="ordered", memory_efficient=False, bn_mode="torch")
    base = PackedResNet(**config, backend="cuda")
    base.load_state_dict(state["model"])
    base.fuse_if_bn_backward_(False)
    states, memory, probes, audit = {}, {}, {}, {}
    names = _modes(args)
    for name in names:
        states[name], memory[name], probes[name], audit[name] = _capture(
            base, name, batches, cfg, args, board)
        print(name, audit[name], flush=True)
    checks = _comparisons(probes)
    del probes
    windows = []
    for i in range(args.windows):
        row = {}
        for name in _order(names, i):
            model, opt, _, _, _, y, _ = states[name]
            _restore(model, base, opt)
            row[name] = _burst(states[name], _BACKENDS[name], batches, args, board)
            _check_state(model, opt, y)
            board.sample()
            print(i, name, *(round(row[name][k], 4) for k in
                            ("images_s", "mJ_per_image", "loss", "top1", "peak_C")), flush=True)
        windows.append(row)
    summary = {name: _summary(windows, name, cfg.batch_size) for name in names}
    for name in names:
        summary[name]["active_images_s"] = median(w[name]["active_images_s"] for w in windows)
    return dict(input_sha256=digest, seed=cfg.seed, initial_epoch=state["epoch"], model=cfg.model,
                dtype=args.dtype, batch=cfg.batch_size, time_steps=cfg.steps, steps_per_window=args.steps,
                chunk=args.chunk, target_duty=args.duty if args.chunk else None,
                lr=args.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                start_limit_C=args.start_temp, peak_sampled_C=board.peak,
                first_graph_step_equal_to_eager=True, first_batch=checks,
                audit=audit, memory=memory, windows=windows, summary=summary,
                scope="First step differences use the mode after 'vs' as reference. "
                      "FP16 uses static scaling by 32, BF16 uses no scaling. "
                      "Training includes device copies, updates, metrics and polling. "
                      "Board energy includes pacing or a 0.5 s tail for unpaced windows. "
                      "Capture total is incremental peak allocation above earlier graphs. "
                      "Repeated restarts cannot measure convergence.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dtype", choices=tuple(_DTYPES), required=True)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--duty", type=float, default=.08)
    p.add_argument("--lr", type=float, default=.001)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--compare-policies", action="store_true",
                       help="also capture shared projection and shared + AMP BN/IF graphs")
    modes.add_argument("--compare-channels", action="store_true",
                       help="compare only native PyTorch AMP and packed AMP with spatial "
                            "or channel-packed hidden spikes")
    p.add_argument("--start-temp", type=int, default=50)
    args = p.parse_args(argv)
    if (not 1 <= args.windows <= 64 or not 1 <= args.steps <= 128
            or not 0 <= args.chunk <= args.steps or not .02 <= args.duty <= .5
            or not 45 <= args.start_temp <= 55 or args.device_index < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or args.output.exists() or args.output.suffix != ".json"):
        p.error("invalid settings or output file")
    board = Board(args.device_index)
    try:
        board.attach()
        if torch.cuda.device_count() != 1 or not torch.backends.cudnn.is_available():
            p.error("expose one idle GPU with cuDNN")
        cfg, state = cifar._arguments([
            "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
            "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
            "--amp", "off", "--batch-size", "32", "--workers", "0"])
        if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
                or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
            p.error("requires full CIFAR-10 SEW-ResNet18 ADD IF at four time steps")
        result = benchmark(cfg, state, args, board)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
