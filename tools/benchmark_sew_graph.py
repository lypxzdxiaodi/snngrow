# SPDX-License-Identifier: Apache-2.0
"""Isolate SEW training kernels from data loading, optimizer and Python dispatch."""
import argparse
import importlib.util
import json
from pathlib import Path
from statistics import median
import time

import torch

from snngrow.experimental import PackedResNet
from snngrow.training import cifar
from tools._board_energy import cool
from tools.benchmark_sew_training import _model, _native, _prepare, _same
from tools.benchmark_real_triple import _order
from tools.benchmark_tile_energy import Board
from tools.resnet_reference import run


def _graphs(base, name, packed, dense, labels):
    # Retain each model and input for the lifetime of its captured pointers.
    # Training BN normalizes with batch statistics. Running buffers advance,
    # while the weights and inputs stay fixed for every replay.
    model = _model(base, name)
    x = dense if name == "torch" else packed
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def forward():
        y = run(model, name, x).mean(0)
        return torch.nn.functional.cross_entropy(y, labels), y

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            loss, logits = forward()
            expected = torch.autograd.grad(loss, params)
        stream.synchronize()
        fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd, stream=stream):
            ce, y = forward()
        with torch.cuda.graph(bwd, stream=stream):
            grads = torch.autograd.grad(ce, params)
        fwd.replay()
        bwd.replay()
        stream.synchronize()
        # Check every parameter against this same backend in eager mode.
        if not (_same(logits, y) and _same(loss, ce)
                and all(_same(a, b) for a, b in zip(expected, grads))):
            raise AssertionError(f"{name}: graph and eager disagree")
    torch.cuda.current_stream().wait_stream(stream)
    return fwd, bwd, model, y, ce, grads


def _graph_probe(names, base, data, board, args, prior):
    graphs = {}
    for name in names:
        cool(board)
        with _native(prior if name.startswith("prior") else None):
            graphs[name] = _graphs(base, name, *data)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    rows = {name: [] for name in names}
    for i in range(args.graph_rounds):
        for name in _order(names, i):
            fwd, bwd = graphs[name][:2]
            a, b, c = events
            a.record()
            fwd.replay()
            b.record()
            bwd.replay()
            c.record()
            c.synchronize()
            ms = a.elapsed_time(c)
            rows[name].append(dict(total_ms=ms, forward_ms=a.elapsed_time(b),
                                   backward_ms=b.elapsed_time(c)))
            board.sample()
            time.sleep(.001 * ms * (1 / args.duty - 1))
    result = {name: {k: median(r[k] for r in series) for k in series[0]}
              for name, series in rows.items()}
    return dict(scope="Fixed first training batch and weights. CE included. No optimizer, "
                      "input copy or graph setup. Separate forward/backward graphs. "
                      "Every replay uses batch statistics. First replay checked against eager.",
                median_ms=result, rounds=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="trusted compatible prior backend")
    parser.add_argument("--device-index", type=int, required=True)
    parser.add_argument("--graph-rounds", type=int, default=24)
    parser.add_argument("--duty", type=float, default=.08)
    args = parser.parse_args(argv)
    if (not 2 <= args.graph_rounds <= 256 or args.graph_rounds % 2
            or not .05 <= args.duty <= .5 or args.device_index < 0
            or args.output.exists() or args.output.suffix != ".json"):
        parser.error("use an even round count, valid device, duty and fresh JSON path")
    board = Board(args.device_index)
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        board.attach()
        cfg, state = cifar._arguments([
            "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
            "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
            "--amp", "off", "--batch-size", "32", "--workers", "0"])
        if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
                or cfg.neuron != "if" or cfg.steps != 4 or cfg.profile != "full" or cfg.fake):
            parser.error("expected full four-step CIFAR-10 SEW-ResNet18 ADD IF")
        names = ["ordered", "counted", "torch", "auto"]
        prior = None
        if args.baseline:
            spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
            prior = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(prior)
            names.extend(("prior", "prior_auto"))
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                        allow_tf32=False):
            data, digest = _prepare(cfg, 1)
            base = PackedResNet(**cifar._model_config(cfg), backend="cuda")
            base.load_state_dict(state["model"])
            base.cuda().train()
            result = _graph_probe(names, base, data[0], board, args, prior)
        result.update(seed=cfg.seed, epoch=state["epoch"], input_sha256=digest,
                      batch_size=cfg.batch_size, steps=cfg.steps, dtype="FP32", tf32=False,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      cudnn=torch.backends.cudnn.version(), peak_sampled_C=board.peak,
                      target_duty=args.duty)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        print(result["median_ms"])
    finally:
        board.lib.nvmlShutdown()
        torch.backends.cuda.matmul.allow_tf32 = previous


if __name__ == "__main__":
    main()
