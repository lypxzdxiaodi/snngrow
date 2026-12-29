# SPDX-License-Identifier: Apache-2.0
"""Profile one real FP32 SEW backward, or time isolated kernels on seeded data.

For Nsight Compute use --profile-from-start no. Expose one idle GPU.
The optional baseline must be a trusted ABI-compatible extension.
"""
import argparse
import importlib.util
import random
from pathlib import Path
from statistics import median
import time

import torch

from snngrow.experimental import _backend, PackedResNet
from snngrow.training import cifar
from .benchmark_sew_training import _model, _native, _prepare, _same
from .benchmark_tile_energy import capture, INNER
from .resnet_reference import run


def _profile(args):
    cfg, state = cifar._arguments([
        "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
        "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
        "--amp", "off", "--batch-size", "32", "--workers", "0"])
    if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
            or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
        raise ValueError("requires a full CIFAR-10 SEW-ResNet18 ADD IF T=4 checkpoint")
    data, _ = _prepare(cfg, 1)
    base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(state["model"])
    model = _model(base.cuda().train(), "ordered")
    if args.ifbn:
        model.fuse_if_bn_backward_()
    packed, _, labels = data[0]
    params = tuple(t for t in model.parameters() if t.requires_grad)

    def forward():
        y = run(model, "ordered", packed).mean(0)
        return torch.nn.functional.cross_entropy(y, labels)

    for _ in range(2):
        grads = torch.autograd.grad(forward(), params)
        torch.cuda.synchronize()
        time.sleep(.16)
    loss = forward()
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        grads = torch.autograd.grad(loss, params)
        torch.cuda.synchronize()
    if not all(g.isfinite().all() for g in grads):
        raise FloatingPointError("non-finite gradient")


def _measure(name, old, new):
    graphs = [capture(fn) for fn in (old, new)]
    if not _same(graphs[0][1], graphs[1][1]):
        raise AssertionError(f"{name} differs from the baseline")
    order = [0, 1]
    rng = random.Random(928)
    times = [[], []]
    a, b = (torch.cuda.Event(enable_timing=True) for _ in order)
    for _ in range(31):
        rng.shuffle(order)
        for k in order:
            a.record()
            graphs[k][0].replay()
            b.record()
            b.synchronize()
            ms = a.elapsed_time(b)
            times[k].append(1000 * ms / INNER)
            time.sleep(ms * .012)
    print(name, "median us (prior, current)", *(round(median(t), 3) for t in times))


def _micro(old):
    torch.manual_seed(928)
    ext = _backend.cuda_extension()
    weight = torch.randn(512, 256, 3, 3, device="cuda")
    dy = torch.randn(128, 512, 4, 4, device="cuda")
    shape = (128, 256, 8, 8)
    _measure("dInput 3x3",
             lambda: torch.nn.grad.conv2d_input(shape, weight, dy, 2, 1),
             lambda: ext.sew_dx_8x8_cuda(dy, weight))
    data = [ext.pack_cuda(torch.rand(shape, device="cuda") < .17) for _ in range(3)]
    for k in (1, 3):
        args = (data, dy, shape, (k, k), (2, 2), (k // 2,) * 2, (1, 1), 1)
        _measure(f"dWeight {k}x{k}", lambda: old.packed_terms_dw_cuda(*args),
                 lambda: ext.packed_terms_dw_cuda(*args))
    for w in (4, 16, 32):
        v = torch.randn(4, 32, 2048 // w, w, w, device="cuda")
        args = (v, None, None, None, None, torch.randn_like(v), None, False,
                1., 0., 4., False, True, False, False, False, False)
        _measure(f"IF {w}x{w}", lambda: old.temporal_backward_cuda(*args)[0],
                 lambda: ext.temporal_backward_cuda(*args)[0])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--micro", action="store_true")
    p.add_argument("--ifbn", action="store_true")
    p.add_argument("--baseline", type=Path)
    args = p.parse_args(argv)
    if args.micro:
        if not args.baseline or args.resume or args.data or args.ifbn:
            p.error("--micro requires only --baseline")
    elif args.ifbn and args.baseline:
        p.error("--ifbn requires the current extension")
    elif not args.resume or not args.data:
        p.error("profiling requires --resume and --data")
    old = None
    if args.baseline:
        spec = importlib.util.spec_from_file_location("old.snngrow_backend", args.baseline)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        if old is _backend.cuda_extension():
            raise ValueError("expected a separate baseline extension")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                        allow_tf32=False):
            if args.micro:
                _micro(old)
            else:
                with _native(old):
                    _profile(args)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


if __name__ == "__main__":
    main()
