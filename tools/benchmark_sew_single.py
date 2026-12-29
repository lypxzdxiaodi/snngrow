# SPDX-License-Identifier: Apache-2.0
"""Frozen CIFAR-10 SEW-ResNet18 ADD inference, changing only layer2.0.first.

Use one idle GPU and a trusted training checkpoint. Compare ordered FP32
convolution + torch BN + IF against _single_triple.cu inside the same model.
Time one forward per graph replay. Each graph must match fresh eager results
on distinct validation batches and again when returning to the first batch.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch

from snngrow.experimental import PackedIFCell, PackedResNet, PackedSpikes
from snngrow.training import cifar
from .benchmark_single_triple import single_runner
from .benchmark_tile_energy import Board


class _SingleProjection(torch.nn.Module):
    """Benchmark-only replacement. PackedBasicBlock discards the final voltage."""

    def __init__(self, unit):
        super().__init__()
        self.unit = unit
        conv, bn = unit.conv, unit.bn
        if (type(unit.cell) is not PackedIFCell or unit.add_backend != "ordered"
                or unit.bn_mode != "torch" or not bn.affine or not bn.track_running_stats
                or conv.bias is not None or conv.stride != (2, 2) or conv.padding != (1, 1)
                or conv.dilation != (1, 1) or conv.groups != 1
                or tuple(conv.weight.shape) != (128, 64, 3, 3)):
            raise ValueError("requires the ordered SEW-ADD IF projection")

    def forward(self, terms):
        unit = self.unit
        if self.training or unit.training or unit.bn.training or torch.is_grad_enabled():
            raise RuntimeError("frozen inference with gradients disabled only")
        if (not isinstance(terms, tuple) or len(terms) != 3
                or not all(isinstance(t, PackedSpikes) for t in terms)
                or len(terms[0].shape) != 5 or terms[0].shape[2:] != (64, 32, 32)
                or any(t.shape != terms[0].shape for t in terms[1:])):
            raise ValueError("expected three matching packed [T,N,64,32,32] streams")
        steps, n = terms[0].shape[:2]
        bn, cell = unit.bn, unit.cell
        # Bind this invocation's three addresses, never those seen during warmup.
        # This deliberately includes the two small invstd setup ops in replay.
        case = dict(packed=tuple(t._data for t in terms), steps=steps,
                    shape=(steps * n, 64, 32, 32), weight=unit.conv.weight,
                    bn=dict(weight=bn.weight, bias=bn.bias, eps=bn.eps,
                            running_mean=bn.running_mean, running_var=bn.running_var),
                    cell=dict(v_threshold=cell.v_threshold, v_reset=cell.v_reset))
        data = single_runner(case)()
        return PackedSpikes._owned(data, (steps, n, 128, 16, 16)), None


def _check(expected, actual, tag):
    for name, a, b in zip(("projection", "logits"), expected, actual):
        if a.dtype != b.dtype or a.shape != b.shape:
            raise AssertionError(f"{tag} {name} shape or dtype mismatch")
        if name == "logits" and not torch.isfinite(b).all().item():
            raise AssertionError(f"{tag} non-finite logits")
        if not torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
            if name == "projection":
                xor = a ^ b
                flips = sum(int(((xor >> bit) & 1).sum()) for bit in range(8))
                raise AssertionError(f"{tag} projection flipped {flips} of {8 * a.numel()} bits")
            raise AssertionError(f"{tag} logits max abs error {(a - b).abs().max().item()}")


def _run(model, spikes):
    # Pin the tapped output until the caller reads it, including on replay.
    bits = []
    hook = model.layer2[0].first.register_forward_hook(
        lambda m, x, y: bits.append(y[0]._data))
    try:
        logits = model(spikes)
    finally:
        hook.remove()
    (payload,) = bits
    return payload, logits


def _capture(model, static, batches, refs, name, board):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(model, static)
        stream.synchronize()
        board.sample()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run(model, static)
        stream.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = _run(model, static)
    for i in [*range(len(batches)), 0]:
        static._data.copy_(batches[i]._data)
        graph.replay()
        _check(refs[i], output, f"{name} replay batch {i}")
        board.sample()
    return graph, output, peak


def _validation(args):
    cfg, state = cifar._arguments([
        "--resume", str(args.resume), "--data", str(args.data), "--eval-only",
        "--device", "cuda", "--bn-mode", "torch", "--add-backend", "ordered",
        "--amp", "off", "--batch-size", str(args.batch_size), "--workers", "0"])
    if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
            or cfg.neuron != "if" or cfg.profile != "full" or cfg.fake or not cfg.val_size):
        raise ValueError("expected full SEW-ResNet18 ADD IF with real CIFAR-10 validation data")
    model = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    model.load_state_dict(state["model"])
    model.cuda().eval()
    loader = iter(cifar._loader(cfg, False, cifar._eval_rng(cfg, loader=True)))
    rng = cifar._eval_rng(cfg)
    batches = []
    for _ in range(args.batches):
        images, _ = next(loader, ((), None))
        if len(images) != args.batch_size:
            raise ValueError("need full validation batches")
        batches.append(cifar._encode(cfg, images.cuda(), rng))
    return model, batches, dict(epoch=state["epoch"], seed=cfg.seed,
                                validation_seed=cfg.validation_seed, steps=cfg.steps)


@torch.no_grad()
def benchmark(args, board):
    model, batches, meta = _validation(args)
    refs = [_run(model, x) for x in batches]
    for part in (0, 1):
        if all(torch.equal(refs[0][part], y[part]) for y in refs[1:]):
            raise ValueError("need different reference projection bits and logits to test replay")
    static = PackedSpikes._owned(batches[0].payload, batches[0].shape)
    graphs, outputs, summary = {}, {}, {}
    block = model.layer2[0]
    for name in ("ordered", "single"):
        if name == "single":
            block.first = _SingleProjection(block.first).eval()
            for i, x in enumerate(batches):
                _check(refs[i], _run(model, x), f"single eager batch {i}")
                board.sample()
        graphs[name], outputs[name], peak = _capture(model, static, batches, refs, name, board)
        summary[name] = dict(eager_peak_extra_bytes=peak, replay_us=[])
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for r in range(args.rounds):
        i = r % len(batches)
        static._data.copy_(batches[i]._data)
        for name in list(graphs)[::1 if r % 2 == 0 else -1]:
            board.sample()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000.
            summary[name]["replay_us"].append(us)
            time.sleep(us * 9.e-6)
            _check(refs[i], outputs[name], f"{name} timed replay batch {i}")
    for stats in summary.values():
        stats["median_us"] = median(stats["replay_us"])
    board.sample()
    return dict(**meta, batch_size=args.batch_size, batches=len(batches),
                rounds=args.rounds, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                peak_sampled_C=board.peak, packed_equal=True, logits_bitwise_equal=True,
                projection_bytes_per_batch=refs[0][0].numel(), summary=summary,
                scope="FP32 SEW-ResNet18 ADD IF, ordered + torch BN. Only layer2.0.first "
                      "changes. Both paths retain projection bits and logits. One graph "
                      "replay per event interval including invstd setup. Excludes input "
                      "copy, encoding, capture and checks. Eager peak excludes graph pool.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--device-index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args(argv)
    if (not 2 <= args.batches <= 32 or not 1 <= args.batch_size <= 64
            or args.device_index < 0 or args.rounds < args.batches or args.rounds % 2):
        parser.error("need 2..32 batches, batch size 1..64, even rounds >= batches and physical GPU index")
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("choose a new JSON output")
    board = Board(args.device_index)
    try:
        board.attach()
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True,
                                        allow_tf32=False):
            result = benchmark(args, board)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
