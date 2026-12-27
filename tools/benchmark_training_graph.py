# SPDX-License-Identifier: Apache-2.0
"""Compare eager and captured CIFAR training on consecutive held-out batches.

python -m tools.benchmark_training_graph --resume runs/best.pt --data data \
    --batch-size 16 --max-eval-batches 8 --output graph.json [--bf16] \
    [--capture-sgd] [--compact-pool] [--calibrate-execution]
"""
import argparse
import copy
import gc
import hashlib
from itertools import islice
import json
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet
from . import compare_cifar, train_cifar
from .benchmark_cifar_training import _difference
from .resnet_reference import clone


def _batches(cfg):
    loader = train_cifar._loader(cfg, False, train_cifar._eval_rng(cfg, loader=True))
    rng = train_cifar._eval_rng(cfg)
    digest = hashlib.sha256()
    batches = []
    for images, labels in islice(loader, cfg.max_eval_batches):
        train_cifar._wait_for_cooling()
        if len(labels) != cfg.batch_size:
            break
        spikes = train_cifar._encode(cfg, images.cuda(), rng)
        digest.update(spikes.payload.cpu().numpy().tobytes())
        batches.append((spikes, labels.cuda()))
    if len(batches) != cfg.max_eval_batches:
        raise ValueError("requested more complete batches than the held-out split contains")
    return batches, digest.hexdigest()


def _begin_memory():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()


def _memory(before):
    result = {}
    for name, initial, current, peak in (
        ("allocated", before[0], torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()),
        ("reserved", before[1], torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved()),
    ):
        result[name] = dict(before_bytes=initial, peak_bytes=peak, peak_added_bytes=peak - initial,
                            resident_bytes=current, resident_added_bytes=current - initial)
    return result


def _verify_initial(base, model, optimizer, initial_optimizer):
    # The CPU checkpoint is independent of the CUDA model, including BN buffers.
    expected, actual = base.state_dict(), model.state_dict()
    if expected.keys() != actual.keys():
        raise RuntimeError("setup changed model state keys")
    for key, t in actual.items():
        if t.dtype != expected[key].dtype or not torch.equal(t.cpu(), expected[key]):
            raise RuntimeError(f"setup changed {key}")
    torch.testing.assert_close(optimizer.state_dict(), initial_optimizer, rtol=0, atol=0)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("setup populated parameter gradients")


def _setup(mode, base, example, sgd, amp_dtype, capture, *, capture_sgd=False, compact_pool=False):
    from snngrow.experimental import PackedTrainingGraph

    gc.collect()
    torch.cuda.empty_cache()
    before = _begin_memory()
    start = perf_counter_ns()
    model = clone(mode, base).cuda().train()
    optimizer = torch.optim.SGD(model.parameters(), **sgd)
    initial_optimizer = copy.deepcopy(optimizer.state_dict())
    torch.cuda.synchronize()
    built = perf_counter_ns()
    pre_capture = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    graph = None
    if capture:
        options = {"optimizer": optimizer} if capture_sgd else {}
        if compact_pool:
            options["compact_pool"] = True
        graph = PackedTrainingGraph(model, *example, amp_dtype=amp_dtype, **options)
        if getattr(graph, "captures_optimizer", False) != capture_sgd:
            raise RuntimeError("graph captured a different optimizer policy than requested")
    torch.cuda.synchronize()
    end = perf_counter_ns()
    _verify_initial(base, model, optimizer, initial_optimizer)
    torch.cuda.empty_cache()
    report = dict(model_optimizer_ms=(built - start) / 1e6,
                  capture_ms=(end - built) / 1e6 if capture else 0.,
                  restored_after_capture=False, initial_state_verified=True,
                  captures_optimizer=bool(capture and capture_sgd), memory=_memory(before))
    if capture:
        report["capture_resident_added_bytes"] = {
            key: report["memory"][key]["resident_bytes"] - value
            for key, value in zip(("allocated", "reserved"), pre_capture)}
    return (model, optimizer, graph), report


def _step(runner, batch, amp_dtype, events):
    model, optimizer, graph = runner
    spikes, labels = batch
    start, end = events
    before = _begin_memory()
    t = perf_counter_ns()
    start.record()
    if graph is None:
        with torch.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype,
                            cache_enabled=False):
            logits = model(spikes)
            loss = cross_entropy(logits, labels)
        loss.backward()
    else:
        loss, logits = graph(spikes, labels)
    if not getattr(graph, "captures_optimizer", False):
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        optimizer.step()
    end.record()
    torch.cuda.synchronize()
    wall_us = (perf_counter_ns() - t) * .001
    metrics = dict(wall_us=wall_us, event_us=start.elapsed_time(end) * 1000,
                   memory=_memory(before))
    return metrics, (loss.detach(), logits.detach())


@torch.no_grad()
def _compare(runners, values):
    def tensors(key):
        model, optimizer, _ = runners[key]
        params = dict(model.named_parameters())
        grads = {name: p.grad for name, p in params.items()}
        if any(g is None for g in grads.values()):
            raise RuntimeError(f"{key} omitted parameter gradients")
        bn = {n: x for n, x in model.named_buffers() if n.endswith(("running_mean", "running_var"))}
        counts = {n: x for n, x in model.named_buffers() if n.endswith("num_batches_tracked")}
        momentum = {n: optimizer.state[p]["momentum_buffer"] for n, p in params.items()}
        return dict(gradients=grads, parameters=params, momentum=momentum, bn_stats=bn,
                    bn_counters=counts)

    reference, actual = tensors("eager"), tensors("graph")
    loss, logits = values["eager"]
    value, y = values["graph"]
    if logits.dtype != y.dtype or value.dtype != torch.float32:
        raise RuntimeError("graph and eager dtypes differ")
    result = {name: _difference(ref, actual[name]) for name, ref in reference.items() if ref}
    result.update(loss_eager=loss.item(), loss_graph=value.item(), loss_delta=(value - loss).item(),
                  logits=_difference({"logits": logits}, {"logits": y}),
                  prediction_changes=(logits.argmax(1) != y.argmax(1)).sum().item())
    return result


def _summary(samples, batch_size):
    result = {}
    for field in ("wall_us", "event_us"):
        times = [s[field] for s in samples]
        mid = median(times)
        result[field] = dict(median=mid, mad=median(abs(x - mid) for x in times),
                             images_per_second=batch_size * 1e6 / mid)
    for field in ("allocated", "reserved"):
        rows = [s["memory"][field] for s in samples]
        result[field] = {k: max(row[k] for row in rows)
                         for k in ("peak_bytes", "peak_added_bytes", "resident_bytes")}
    return result


def _trajectory(mode, base, batches, sgd, amp_dtype, *, capture_sgd=False,
                calibrate_execution=False, compact_pool=False):
    runners, setup = {}, {}
    calibration = None
    for key in ("eager", "graph"):
        train_cifar._wait_for_cooling()
        runners[key], setup[key] = _setup(mode, base, batches[0], sgd, amp_dtype, key == "graph",
                                          capture_sgd=capture_sgd, compact_pool=compact_pool)
        if key == "eager" and calibrate_execution:
            from snngrow.experimental.training_schedule import calibrate_training_graph

            model, optimizer, _ = runners[key]
            initial_optimizer = copy.deepcopy(optimizer.state_dict())
            calibration = calibrate_training_graph(model, optimizer, *batches[0],
                                                    amp_dtype=amp_dtype, compact_pool=compact_pool)
            _verify_initial(base, model, optimizer, initial_optimizer)
            calibration["initial_state_verified"] = True
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record()
    rows = []
    for i, batch in enumerate(batches):
        train_cifar._wait_for_cooling()
        lr = sgd["lr"] * (.5 if capture_sgd and i >= max(2, len(batches) // 2) else 1.)
        for _, optimizer, _ in runners.values():
            optimizer.param_groups[0]["lr"] = lr
        order = ("eager", "graph") if i % 2 == 0 else ("graph", "eager")
        metrics, values = {}, {}
        for key in order:
            metrics[key], values[key] = _step(runners[key], batch, amp_dtype, events)
        graph_steps = getattr(runners["graph"][2], "steps", i + 1)
        if graph_steps != i + 1:
            raise RuntimeError("graph completed an unexpected number of steps")
        rows.append(dict(step=i + 1, graph_steps=graph_steps, lr=lr, warmup=i < 2, order=order, **metrics,
                         graph_vs_eager=_compare(runners, values)))
        del values
        for _, optimizer, _ in runners.values():
            optimizer.zero_grad(set_to_none=True)
    summary = {k: _summary([r[k] for r in rows[2:]], len(batches[0][1])) for k in runners}
    report = dict(setup=setup, summary=summary, steps=rows, reuse_stats=runners["graph"][2].reuse_stats)
    if calibration is not None:
        report["calibration"] = calibration
    return report


def benchmark(cfg, saved, bf16, *, capture_sgd=False, calibrate_execution=False, compact_pool=False):
    torch.manual_seed(cfg.seed)
    amp_dtype = torch.bfloat16 if bf16 else None
    batches, digest = _batches(cfg)
    base = PackedResNet(**train_cifar._model_config(cfg), backend="cuda")
    base.load_state_dict(saved["model"], strict=True)
    sgd = dict(lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    return dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
        epoch=saved["epoch"], model=cfg.model, dataset=cfg.dataset, seed=cfg.seed, bn_mode=cfg.bn_mode,
        split="validation", batch_size=cfg.batch_size, steps=cfg.steps, encoding=cfg.encoding,
        batches=len(batches), payload_sha256=digest, tf32=False, bf16=bf16, sgd=sgd,
        capture_sgd=capture_sgd, calibrate_execution=calibrate_execution, compact_pool=compact_pool,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        protocol="Fresh momentum SGD per model. First two real updates are warmup, included in the "
                 "trajectory and excluded from timing summaries. " +
                 ("Both runners halve the initial LR halfway through, after at least two updates."
                  if capture_sgd else "Fixed checkpoint-config LR."),
        timing="Synchronized wall and CUDA events for forward, CE, backward, finite loss check and "
               "SGD. Data loading, encoding, calibration, LR scheduling, diagnostics and clearing "
               "grads excluded.",
        memory="PyTorch process totals include both runners during steps. Setup deltas include "
               "model and retained graph pool after empty_cache. Step peaks are also reported "
               "above each pre-step baseline. Reserved bytes include allocator cache.",
        runs={mode: _trajectory(mode, base, batches, sgd, amp_dtype, capture_sgd=capture_sgd,
                                calibrate_execution=calibrate_execution, compact_pool=compact_pool)
              for mode in ("saved", "replay")},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--capture-sgd", action="store_true",
                        help="capture momentum SGD and change LR once on both runners")
    parser.add_argument("--compact-pool", action="store_true",
                        help="seed the measured graph run's private pool from warmup allocations")
    parser.add_argument("--repeat-capture", action="store_true",
                        help="repeat the trajectory with fresh models and a warm pool-size cache")
    parser.add_argument("--calibrate-execution", action="store_true",
                        help="also report isolated calibration of the three execution policies")
    parser.add_argument("--fast-cudnn", action="store_true",
                        help="allow nondeterministic cuDNN algorithms for a sensitivity check")
    opts, rest = parser.parse_known_args(argv)
    args, cfg, saved = compare_cifar._arguments(rest, description=__doc__, batch_size=16, batches=8)
    if args.output.suffix.lower() != ".json" or args.no_training_probe or cfg.test or not cfg.val_size:
        parser.error("use a JSON output and a checkpoint with a held-out validation split")
    if cfg.max_eval_batches < 3 or cfg.momentum <= 0:
        parser.error("require at least three complete batches and positive SGD momentum")
    if torch.cuda.device_count() != 1:
        parser.error("select one GPU with CUDA_VISIBLE_DEVICES")
    if opts.repeat_capture:
        if not opts.compact_pool or opts.calibrate_execution:
            parser.error("repeat capture requires compact pools and no execution calibration")
        from snngrow.experimental import PackedTrainingGraph
        PackedTrainingGraph.clear_pool_cache()
    previous = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    deterministic = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = not opts.fast_cudnn
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        report = benchmark(cfg, saved, opts.bf16, capture_sgd=opts.capture_sgd,
                           calibrate_execution=opts.calibrate_execution, compact_pool=opts.compact_pool)
        if opts.repeat_capture:
            warm = benchmark(cfg, saved, opts.bf16, capture_sgd=opts.capture_sgd, compact_pool=True)
            if warm["payload_sha256"] != report["payload_sha256"]:
                raise RuntimeError("warm and cold capture used different batches")
            report["repeat_runs"] = warm["runs"]
    finally:
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
