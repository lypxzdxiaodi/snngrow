# SPDX-License-Identifier: Apache-2.0
"""Three-stream SEW-ADD forward on checkpoint inputs. Use trusted local caches.

First export a validation batch with --resume best.pt --data data --export case.pt.
For each kernel build, measure the same batch with --case case.pt --output run.json.
--pairs 0 disables board energy windows. Event timing uses graph replay.
Only one physical GPU should be visible. --device-index is its NVML index.
Caches contain checkpoint weights and input-derived data. Keep them local.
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
import torch.nn.functional as F

from snngrow.experimental import PackedResNet, PackedSpikes
from snngrow.training import cifar
from ._board_energy import cool, summary
from .benchmark_tile_energy import Board, INNER, capture, window


@torch.no_grad()
def extract_case(resume, data, batch_size=32, batch_index=0):
    """Replay the validation encoder through the selected, zero-based batch."""
    if batch_index < 0 or batch_size <= 0:
        raise ValueError("invalid batch index or size")
    cfg, state = cifar._arguments([
        "--resume", str(resume), "--data", str(data), "--eval-only", "--device", "cuda",
        "--bn-mode", "torch", "--add-backend", "ordered", "--amp", "off",
        "--batch-size", str(batch_size), "--workers", "0"])
    if (cfg.dataset != "cifar10" or cfg.model != "sew_resnet18" or cfg.cnf != "ADD"
            or cfg.neuron != "if" or cfg.profile != "full" or cfg.fake or not cfg.val_size):
        raise ValueError("expected full SEW-ResNet18 ADD IF with real CIFAR-10 validation data")
    model = PackedResNet(**cifar._model_config(cfg), backend="cuda")
    model.load_state_dict(state["model"])
    model.cuda().eval()
    loader = cifar._loader(cfg, False, cifar._eval_rng(cfg, loader=True))
    if batch_index >= len(loader):
        raise ValueError("batch index outside validation split")
    rng = cifar._eval_rng(cfg)
    for i, (images, _) in enumerate(loader):
        x = cifar._encode(cfg, images.cuda(), rng)
        if i == batch_index:
            break
    x, _ = model.stem(x)
    terms = model.layer1(model.maxpool(x))
    block = model.layer2[0].first
    bn, cell = block.bn, block.cell
    shape = (cfg.steps * len(images), 64, 32, 32)
    if len(terms) != 3 or any(t.shape != (cfg.steps, len(images), *shape[1:]) for t in terms):
        raise RuntimeError("unexpected SEW projection input")
    return dict(packed=tuple(t.payload for t in terms), shape=shape, steps=cfg.steps,
                weight=block.conv.weight.detach(),
                bn=dict(weight=bn.weight.detach(), bias=bn.bias.detach(), eps=bn.eps,
                        running_mean=bn.running_mean, running_var=bn.running_var),
                cell=dict(v_threshold=cell.v_threshold, v_reset=cell.v_reset,
                          detach_reset=cell.detach_reset, alpha=cell.alpha),
                seed=cfg.seed, epoch=state["epoch"], batch_index=batch_index,
                validation_seed=cfg.validation_seed)


def load_case(path, device="cuda"):
    """Load a weights-only cache without initializing a model or encoder."""
    case = torch.load(path, map_location=device, weights_only=True)
    shape, steps = case["shape"], case["steps"]
    if (len(shape) != 4 or shape[1:] != (64, 32, 32) or
            not 1 <= shape[0] <= 32767 or steps < 1 or shape[0] % steps):
        raise ValueError("invalid SEW projection shape")
    packed, w, bn = case["packed"], case["weight"], case["bn"]
    if len(packed) != 3 or any(x.shape != (math.prod(shape) // 8,) or x.dtype != torch.uint8
                               or not x.is_contiguous() for x in packed):
        raise ValueError("invalid packed inputs")
    if w.shape != (128, 64, 3, 3) or w.dtype != torch.float32 or not w.is_contiguous():
        raise ValueError("invalid FP32 weight")
    for k in ("weight", "bias", "running_mean", "running_var"):
        if bn[k].shape != (128,) or bn[k].dtype != torch.float32:
            raise ValueError("invalid evaluation BN")
    return case


def export_case(path, case):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as dst:
        torch.save(case, dst)


def stripe_stats(count):
    # A CTA advances in chunks of 16 channels. One warp classifies four
    # adjacent rows of 16 output pixels including every contributing tap.
    if count.ndim != 4 or count.shape[1] % 16 or count.shape[-2:] != (32, 32):
        raise ValueError("expected NCHW with full groups of 16 channels and 32x32 inputs")
    n, c = count.shape[:2]
    tile = F.max_pool2d(F.max_pool2d(count, 3, 2, 1), (4, 16))
    tile = tile.reshape(n, c // 16, 16, 4)

    def histogram(mask):
        live = mask.sum(dim=2)
        return [int((live == i).sum()) for i in range(17)]

    return dict(live=histogram(tile > 0), overlap=histogram(tile > 1),
                triples=histogram(tile == 3))


def _distribution(counts):
    """Histogram of per-site counts and per-channel window maxima, untimed."""
    def histogram(x):
        return [(x == n).double().mean().item() for n in range(4)]

    sites = histogram(counts)
    tiles = {}
    fields = F.max_pool2d(counts, 3, 2, 1)
    for height, width in ((4, 16), (2, 16), (4, 8), (2, 8), (2, 4), (1, 4)):
        # Downsample first to the exact 3x3 receptive fields, then group
        # outputs into windows. No extra padding or fictitious halo values.
        maxima = F.max_pool2d(fields, (height, width))
        tiles[f"{height}x{width}"] = histogram(maxima)
    return dict(sites=sites, max_counts=tiles)


def _order(names, i):
    offset = (i // 2) % len(names)
    rotated = names[offset:] + names[:offset]
    return rotated[::-1] if i % 2 else rotated


def _time(board, graphs, args):
    names = tuple(graphs)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    events = {n: [] for n in names}
    cool(board)
    for i in range(args.rounds):
        for name in _order(names, i):
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            events[name].append(ms * 1000 / INNER)
            time.sleep(ms * .001 * (1 / args.duty - 1))
        board.sample()
    trials = []
    for i in range(args.pairs):
        row = {}
        for name in _order(names, i):
            cool(board)
            row[name] = window(board, graphs[name], args.seconds, duty=args.duty)
        trials.append(row)
    totals = {}
    for name in names:
        stats = dict(event_us=median(events[name]))
        if trials:
            records = [trial[name] for trial in trials]
            stats.update(summary(records))
            stats["active_us"] = median(r["active_us"] for r in records)
        totals[name] = stats
        print(name, stats["event_us"], stats.get("active_us"), stats.get("median_mJ"), flush=True)
    return dict(summary=totals, trials=trials, event_us=events)


@torch.no_grad()
def benchmark(case, args, board):
    import snngrow_backend as ext

    packed, weight, shape = case["packed"], case["weight"], case["shape"]
    params = packed, weight, shape, (2, 2), (1, 1), (1, 1), 1
    # Dense tensors are prepared only for the cuDNN controls and diagnostics.
    dense = tuple(PackedSpikes(x, shape).unpack().float() for x in packed)
    combined = dense[0] + dense[1] + dense[2]
    histogram = _distribution(combined)
    histogram["stripe_channels"] = stripe_stats(combined)
    histogram["rates"] = [v.double().mean().item() for v in dense]
    digest = hashlib.sha256()
    for tensor in (*packed, weight):
        digest.update(tensor.cpu().numpy().tobytes())

    def conv(x):
        return F.conv2d(x, weight, stride=2, padding=1)

    methods = dict(ordered=lambda: ext.packed_ordered_cuda(*params),
                   counted=lambda: ext.packed_counted_cuda(*params),
                   dense=lambda: conv(combined),
                   dense_merge=lambda: conv((dense[0] + dense[1]).add_(dense[2])))
    if args.baseline:
        spec = importlib.util.spec_from_file_location("prior.snngrow_backend", args.baseline)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        methods["prior"] = lambda: old.packed_ordered_cuda(*params)
        methods["prior_auto"] = lambda: old.packed_terms_cuda(*params)
    if args.fused_controls:
        from ._triple_controls import sum_inputs
        for values, is_packed in ((packed, True), (dense, False)):
            torch.testing.assert_close(sum_inputs(values, shape, packed=is_packed),
                                       combined, rtol=0, atol=0)
        methods["decode_dense"] = lambda: conv(sum_inputs(packed, shape, packed=True))
        methods["fused_dense"] = lambda: conv(sum_inputs(dense, shape, packed=False))
    if args.profile:
        # Counter collection and the regular timing loop must never overlap.
        # Profile one launch per path after warmup. cuDNN may launch helpers.
        for fn in methods.values():
            for _ in range(4):
                fn()
        torch.cuda.synchronize()
        board.sample()
        print("profile order", list(methods), flush=True)
        with torch.cuda.profiler.profile():
            for fn in methods.values():
                fn()
                torch.cuda.synchronize()
        board.sample()
        return
    graphs, outputs = {}, {}
    for name, fn in methods.items():
        graphs[name], outputs[name] = capture(fn)
    ref = outputs["ordered"]
    torch.testing.assert_close(ref.view(torch.int32), ext.packed_terms_cuda(*params).view(torch.int32),
                               rtol=0, atol=0)
    if args.baseline:
        torch.testing.assert_close(ref.view(torch.int32), outputs["prior"].view(torch.int32),
                                   rtol=0, atol=0)
        torch.testing.assert_close(ref.view(torch.int32), outputs["prior_auto"].view(torch.int32),
                                   rtol=0, atol=0)
    torch.testing.assert_close(outputs["dense_merge"], outputs["dense"], rtol=0, atol=0)
    if args.fused_controls:
        for k in ("decode_dense", "fused_dense"):
            torch.testing.assert_close(outputs[k], outputs["dense"], rtol=0, atol=0)
    error = {}
    for name, y in outputs.items():
        torch.testing.assert_close(y, ref, rtol=2e-4, atol=2e-4)
        error[name] = dict(max_abs=(y - ref).abs().max().item(),
                           changed_fp32_elements=(y.view(torch.int32) != ref.view(torch.int32)).sum().item())
    dataset = {k: case[k] for k in ("seed", "epoch", "batch_index", "validation_seed", "shape", "steps")}
    timings = _time(board, graphs, args)
    return dict(**dataset, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), fp32=True, tf32=False,
                graph_calls=INNER, rounds=args.rounds, pairs=args.pairs, min_seconds=args.seconds,
                target_duty=args.duty, inputs_and_weight_sha256=digest.hexdigest(),
                input_stats=histogram, error_vs_ordered=error, peak_sampled_C=board.peak,
                counter="nvmlDeviceGetTotalEnergyConsumption" if args.pairs else None,
                operation="layer2.0.first.conv",
                scope=("Prepared operands. dense uses pre-summed FP32 input. dense_merge includes "
                       "two FP32 adds. Optional decode_dense and fused_dense materialize one "
                       "FP32 sum from packed and float inputs respectively. Ordered and counted "
                       "consume three bitstreams. Board energy includes "
                       "pacing. Excludes extraction, setup of dense inputs, BN, IF and graph setup."),
                **timings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resume", type=Path)
    source.add_argument("--case", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--export", type=Path, help="extract a private cache and exit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, help="trusted ABI-compatible previous extension")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--pairs", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=.6)
    parser.add_argument("--duty", type=float, default=.36)
    parser.add_argument("--fused-controls", action="store_true",
                        help="add one-pass packed decode and one-pass dense sum controls (Triton)")
    parser.add_argument("--profile", action="store_true",
                        help="profile warm kernels only with ncu --profile-from-start no")
    args = parser.parse_args(argv)
    if args.profile and (args.pairs or args.output or args.export):
        parser.error("profiling is separate from export, timing and energy measurement")
    if args.resume and not args.data:
        parser.error("--resume requires --data")
    if args.export:
        if not args.resume or args.output or args.export.exists() or args.export.suffix != ".pt":
            parser.error("--export requires --resume, a new .pt and no --output")
    elif not args.profile and (not args.output or args.output.exists() or args.output.suffix != ".json"):
        parser.error("provide a new .json output")
    if (args.rounds < 1 or args.pairs < 0 or args.pairs % 2 or not .05 <= args.duty <= .5
            or not math.isfinite(args.seconds) or args.seconds < .5 or args.device_index < 0):
        parser.error("invalid timing or board settings")
    board = Board(args.device_index)
    try:
        board.attach()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        if args.case:
            case = load_case(args.case)
        else:
            case = extract_case(args.resume, args.data, args.batch_size, args.batch_index)
        board.sample()
        if args.export:
            export_case(args.export, case)
            print(case["shape"], case["seed"], case["epoch"], flush=True)
            return
        result = benchmark(case, args, board)
        if args.profile:
            return
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as out:
            out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
