# SPDX-License-Identifier: Apache-2.0
"""Paced CIFAR inference with identical checkpoints, inputs and board counters.

CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_cifar_energy --resume runs/best.pt \
    --data data --batch-size 32 --max-eval-batches 6 --output board.json

Each held-out batch defines one measurement block. Rotate the order across
blocks. Only score each example once, even though the timed calls reuse it.
"""
import argparse
import hashlib
from itertools import islice
import math

import torch

from snngrow.experimental import PackedInference
from snngrow.training import cifar
from . import compare_cifar
from ._board_energy import cool, measure, ratio, summary
from .benchmark_tile_energy import Board


class _DenseGraph:
    """Fixed-shape, single-stream reference matching PackedInference I/O.

    Only pure torch backends use this path. CuPy kernels can own temporary
    scalar allocations outside PyTorch's graph pool. Keep those calls eager.
    """
    @torch.no_grad()
    def __init__(self, backend, model, example):
        if backend not in ("torch", "sj_torch"):
            raise ValueError("only pure torch reference backends can be captured")
        self.input = example.clone()
        self.stream = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(self.stream)

        def step():
            return compare_cifar._forward(backend, model, None, self.input)

        with torch.cuda.stream(side):
            for _ in range(3):
                step()
        self.stream.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.logits = step()
        self.stream.wait_stream(side)

    def __call__(self, inputs):
        if self.stream != torch.cuda.current_stream() or inputs.shape != self.input.shape:
            raise ValueError("expected the capture stream and shape")
        self.input.copy_(inputs)
        self.graph.replay()
        return self.logits.clone()


def _order(names, index):
    # Alternate forward and reverse cycles while retaining balanced slots.
    cycle, offset = divmod(index, len(names))
    order = names[::-1] if cycle % 2 else names
    return order[offset:] + order[:offset]


@torch.no_grad()
def _evaluate(cfg, models, loader, board, seconds, duty, graphs, torch_graphs=False):
    encoder = cifar._eval_rng(cfg)
    predictions, targets, records, orders = {}, [], {}, []
    digest = hashlib.sha256()
    runners, dense_runners = {}, {}
    probe = None
    for i, (images, labels) in enumerate(islice(loader, cfg.max_eval_batches)):
        if len(images) != cfg.batch_size:
            raise ValueError("use complete fixed-size batches for energy comparisons")
        packed = cifar._encode(cfg, images.cuda(), encoder)
        dense = packed.unpack().float()
        digest.update(packed.payload.cpu().numpy().tobytes())
        targets.append(labels)
        if not i:
            if graphs:
                runners["packed_graph"] = PackedInference(models["packed"], packed)
                if models["packed"].sew == "ADD" and models["packed"].add_backend == "auto":
                    runners["packed_tuned"] = PackedInference(models["packed"], packed, tune_add=True)
            if torch_graphs:
                dense_runners = {k + "_graph": _DenseGraph(k, models[k], dense)
                                 for k in ("torch", "sj_torch")}
            for name in (*models, *runners, *dense_runners):
                predictions[name], records[name] = [], []
            with compare_cifar._observe_atgf() as probe:
                compare_cifar._forward("sj_cupy", models["sj_cupy"], packed, dense)
        order = _order(list(records), i)
        orders.append(order)
        for name in order:
            def forward():
                if name in runners:
                    return runners[name](packed)
                if name in dense_runners:
                    return dense_runners[name](dense)
                return compare_cifar._forward(name, models[name], packed, dense)

            cool(board)
            predictions[name].append(forward().cpu())
            interval = measure(board, forward, seconds, duty=duty)
            records[name].append(interval)
            print(i, name, round(interval["active_us"], 2),
                  round(interval["mJ_per_call"] / len(images), 4), board.peak, flush=True)
        for name in dense_runners:
            torch.testing.assert_close(predictions[name][-1],
                                       predictions[name.removesuffix("_graph")][-1], rtol=0, atol=0)
        if "packed_tuned" in runners:
            torch.testing.assert_close(predictions["packed_graph"][-1],
                                       predictions["packed_tuned"][-1], rtol=0, atol=0)
    if len(targets) != cfg.max_eval_batches:
        raise ValueError("fewer complete batches than requested")
    labels = torch.cat(targets)
    logits = {k: torch.cat(v) for k, v in predictions.items()}
    stats = {k: summary(v, cfg.batch_size) for k, v in records.items()}
    metrics = {}
    for name, pred in logits.items():
        metrics[name] = dict(**compare_cifar._scores(pred, labels, logits["torch"]),
                             **stats[name], vs_torch=ratio(stats[name], stats["torch"]),
                             trials=records[name])
    return dict(samples=len(labels), batches=len(targets), order=orders, eval=metrics,
                target_duty=duty, window_seconds=seconds, peak_sampled_C=board.peak,
                payload_sha256=digest.hexdigest(), eval_atgf_observed=bool(probe),
                eval_atgf_calls=dict(probe), counter="nvmlDeviceGetTotalEnergyConsumption",
                add_profile=runners["packed_tuned"].add_profile if "packed_tuned" in runners else {},
                peak="not measured in this probe",
                timing="Active wall time includes dispatch, synchronization and eager SJ resets. "
                       "Board energy includes pauses and static power. Graph setup excluded.",
                excluded="Data loading, H2D, encoding, unpacking, scoring, graph setup and calibration.")


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--duty", type=float, default=1/3)
    parser.add_argument("--seconds", type=float, default=1.2)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-graphs", action="store_true")
    modes.add_argument("--torch-graphs", action="store_true",
                       help="also capture PyTorch and SJ torch with static inputs and cloned outputs")
    options, rest = parser.parse_known_args(argv)
    if not .05 <= options.duty <= .5 or not math.isfinite(options.seconds) or options.seconds < .5:
        parser.error("expected 0.05 <= duty <= 0.5 and seconds >= 0.5")
    args, cfg, saved = compare_cifar._arguments(
        rest, description=__doc__ + "\nAdditional options\n" + parser.format_help(),
        batch_size=32, batches=6)
    if args.output.exists() or args.output.suffix.lower() != ".json":
        parser.error("choose a new JSON output file")
    if cfg.max_eval_batches < 2:
        parser.error("use at least two batches")
    board = Board(options.device_index)
    try:
        board.attach()

        def evaluate(config, models, loader, training_probe):
            return _evaluate(config, models, loader, board, options.seconds, options.duty,
                             not options.no_graphs, options.torch_graphs)
        return compare_cifar._run(args, cfg, saved, evaluate)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
