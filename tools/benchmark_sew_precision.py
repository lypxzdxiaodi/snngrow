# SPDX-License-Identifier: Apache-2.0
"""Compare packed FP32 and dense CUDA Graph SGD on identical CIFAR-10 inputs.

Use one visible idle GPU and specify its physical NVML index. Each window
restarts from the same trusted checkpoint with zero momentum. --chunk 0
queues consecutive updates. For longer paced windows use --chunk 1 --duty .08.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from statistics import median

import torch

from snngrow.experimental import PackedResNet
from snngrow.training import cifar
from .benchmark_real_triple import _order
from .benchmark_sew_load import _burst, _count_fused, _start, _summary
from .benchmark_sew_steps import _capture_update, _restore
from .benchmark_sew_training import _compare_step, _prepare
from .benchmark_tile_energy import Board
from .resnet_reference import run


DENSE = {"torch_fp32": torch.float32, "torch_tf32": torch.float32,
         "torch_fp16": torch.float16, "torch_bf16": torch.bfloat16}


@contextmanager
def _flags(tf32):
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                        allow_tf32=tf32):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _check_conv(seen, expected, dtype):
    if not expected or seen != [dtype] * expected:
        raise RuntimeError(f"expected {expected} convolution outputs in {dtype}, got {seen}")
    return expected


@torch.no_grad()
def _check_state(model, opt, y):
    tensors = [y, *model.buffers(), *model.parameters(), *(p.grad for p in model.parameters())]
    tensors.extend(s["momentum_buffer"] for s in opt.state.values() if "momentum_buffer" in s)
    if any(v is None for v in tensors):
        raise RuntimeError("missing gradient")
    if not torch.stack([torch.isfinite(v).all() for v in tensors]).all().item():
        raise FloatingPointError("nonfinite output, parameters, buffers, gradients or momentum")


def _step(loss, model, opt, scale):
    if scale == 1:
        loss.backward()
    else:
        (loss * scale).backward()
        torch._foreach_mul_([p.grad for p in model.parameters()], 1 / scale)
    opt.step()


def _dense_update(dtype, scale, audit):
    def update(model, opt, x, labels):
        opt.zero_grad(set_to_none=True)
        # Every convolution in torch_resnet feeds one BN. Check the actual
        # CUDA output tensors during warm-up without tracing the timed graph.
        seen, handles = [], []
        if "conv_outputs" not in audit:
            def observe(module, inputs):
                if not inputs[0].is_cuda:
                    raise RuntimeError("expected a CUDA convolution")
                seen.append(inputs[0].dtype)

            handles = [m.register_forward_pre_hook(observe) for m in model.modules()
                       if isinstance(m, torch.nn.BatchNorm2d)]
        try:
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32,
                                cache_enabled=False):
                seq = run(model, "torch", x)
        finally:
            for h in handles:
                h.remove()
        if "conv_outputs" not in audit:
            audit.update(conv_outputs=_check_conv(seen, len(handles), dtype),
                         conv_output_dtype=str(dtype), readout_dtype=str(seq.dtype))
        y = seq.float().mean(0)
        loss = torch.nn.functional.cross_entropy(y, labels)
        _step(loss, model, opt, scale)
        return y.detach(), loss.detach()

    return update


def _capture(base, mode, batches, cfg, args, board):
    tf32 = mode == "torch_tf32"
    scale = args.scale if mode == "torch_fp16" else 1.
    audit = dict(tf32_allowed=tf32, loss_scale=scale)
    backend = "torch" if mode in DENSE else mode

    def inspect(loss):
        count = _count_fused(loss)
        if (mode == "ifbn") != (count > 0):
            raise RuntimeError(f"unexpected IF-BN graph for {mode}")
        audit["fused_backward_nodes"] = count

    _start(board, args.start_temp)
    with _flags(tf32):
        update = _dense_update(DENSE[mode], scale, audit) if mode in DENSE else None
        *state, memory, probe = _capture_update(
            base, backend, batches, cfg, args, board, True, inspect, update_fn=update)
    tensors = [probe[0], *(v for d in probe[2:] for v in d.values())]
    if not math.isfinite(probe[1]) or not all(torch.isfinite(v).all() for v in tensors):
        raise FloatingPointError(f"nonfinite first step in {mode}")
    return state, memory, probe[:4], audit


def benchmark(cfg, state, args, board):
    names = ["ordered", *args.modes]
    skipped = {}
    if torch.cuda.get_device_capability()[0] < 8:
        for mode in ("torch_tf32", "torch_bf16"):
            if mode in names:
                names.remove(mode)
                skipped[mode] = "requires native SM80+ support"
    prepared, digest = _prepare(cfg, args.steps)
    batches = [(x.to("cpu"), y.cpu()) for x, _, y in prepared]
    del prepared
    base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(state["model"])
    states, checks, memory, audit = {}, {}, {}, {}
    for name in names:
        states[name], memory[name], probe, audit[name] = _capture(
            base, name, batches, cfg, args, board)
        if name == "ordered":
            reference = probe
        else:
            checks[name] = _compare_step(reference, probe, exact=False)
            if name == "ifbn" and checks[name]["max_abs_logits"]:
                raise AssertionError("IF-BN changed the initial forward pass")
        print(name, audit[name], flush=True)
        del probe
    windows = []
    for i in range(args.windows):
        row = {}
        for name in _order(names, i):
            model, opt, _, _, _, y, _ = states[name]
            _restore(model, base, opt)
            backend = "torch" if name in DENSE else name
            row[name] = _burst(states[name], backend, batches, args, board)
            _check_state(model, opt, y)
            board.sample()
            print(i, name, *(round(row[name][k], 4) for k in
                            ("images_s", "mJ_per_image", "loss", "top1", "peak_C")), flush=True)
        windows.append(row)
    summary = {name: _summary(windows, name, cfg.batch_size) for name in names}
    for name in names:
        summary[name]["active_images_s"] = median(w[name]["active_images_s"] for w in windows)
    return dict(input_sha256=digest, seed=cfg.seed, initial_epoch=state["epoch"], model=cfg.model,
                batch=cfg.batch_size, time_steps=cfg.steps, steps_per_window=args.steps,
                chunk=args.chunk, target_duty=args.duty if args.chunk else None,
                lr=args.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                start_limit_C=args.start_temp, peak_sampled_C=board.peak,
                first_graph_step_equal_to_eager=True, first_batch_vs_ordered=checks,
                audit=audit, skipped=skipped, memory=memory, windows=windows, summary=summary,
                scope="Packed ordered and IFBN use FP32. Dense modes use native PyTorch, "
                      "FP32 temporal mean and CE. TF32 permission does not prove hardware use. "
                      "FP16 uses static loss scaling with unscale before SGD. Active time "
                      "includes device copies, metrics and polling. Board energy includes "
                      "pacing or a 0.5 s meter tail for unpaced bursts. Capture total is "
                      "incremental allocated peak above previous graphs, excluding staging. "
                      "Windows restart at the checkpoint. No convergence inference.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--duty", type=float, default=.08)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--scale", type=float, default=32., help="FP16 static loss scale")
    p.add_argument("--start-temp", type=int, default=50)
    modes = ["ifbn", *DENSE]
    p.add_argument("--modes", nargs="+", choices=modes, default=modes,
                   help="comparisons to packed ordered FP32 (always measured)")
    args = p.parse_args(argv)
    if (not 1 <= args.windows <= 64 or not 1 <= args.steps <= 128
            or not 0 <= args.chunk <= args.steps or not .02 <= args.duty <= .5
            or not 45 <= args.start_temp <= 55 or args.device_index < 0
            or not math.isfinite(args.lr) or args.lr <= 0 or not 1 <= args.scale <= 65536
            or len(set(args.modes)) != len(args.modes)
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
