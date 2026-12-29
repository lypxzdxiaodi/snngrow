# SPDX-License-Identifier: Apache-2.0
"""CIFAR-10/100 training and evaluation for packed multi-step ResNets.

python -m tools.train_cifar --data ./data --output runs/cifar10 --device cuda
python -m tools.train_cifar --resume runs/cifar10/last.pt
python -m tools.train_cifar --resume runs/cifar10/best.pt --eval-only

Images become Bernoulli firing probabilities in [0, 1]. Use --val-size 5000
to select checkpoints on a held-out training subset and --eval-only --test
for final test evaluation. Validation repeats the same rate draws each epoch.
Checkpoints resume at epoch boundaries, including data and encoder RNGs.
"""
import argparse
import json
import math
import os
import random
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from snngrow.experimental import PackedResNet, PackedTrainingGraph, calibrate_training_graph
from snngrow.experimental.encoding import encode_rate, encode_latency
from snngrow.experimental.training_schedule import (
    _ExecutionMonitor, _payback, _probe_limit, _reuse_or_defer,
)
from ._prefetch import batches as _batches
from .registry import (_DEPTH, _RegisteredClassifier, _build_custom, _custom, _custom_config,
                       _custom_forward, _custom_state, _graph_safe, _load_custom, list_models)


_CUSTOM_FORMAT = "snngrow-cifar-custom-v1"
_WIDTH = {"full": (64, 128, 256, 512), "small": (16, 32, 64, 128), "tiny": (4, 8)}
_CONFIG = ("dataset", "fake", "model", "profile", "neuron", "cnf", "steps", "bn_mode", "encoding",
           "batch_size", "epochs", "lr", "momentum", "weight_decay", "amp",
           "seed", "validation_seed", "workers", "device", "memory_efficient", "add_backend",
           "calibrate", "memory_budget_mib", "max_train_batches", "max_eval_batches", "val_size",
           "training_graph", "deterministic_cudnn", "graph_policy", "compact_pool", "numeric_policy",
           "fp32_readout", "cifar_loader", "amp_scale", "async_prefetch")


def _arguments(argv, *, parser=argparse.ArgumentParser, overrides=None):
    p = parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", type=Path)
    p.add_argument("--eval-only", action="store_true", help="evaluate --resume without writing files")
    p.add_argument("--val-size", type=int, default=0,
                   help="number of training images held out for validation (0 uses test split)")
    p.add_argument("--test", action="store_true", help="use official test split with --eval-only")
    p.add_argument("--output", type=Path, help="fresh run directory, defaults to runs/cifar-<timestamp>")
    p.add_argument("--data", type=Path, default=Path("data"), help="parent of the torchvision CIFAR directory")
    p.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true", help="allow torchvision to download CIFAR")
    source.add_argument("--fake", action="store_true", help="synthetic images for smoke tests only")
    p.add_argument("--model", choices=list_models(), default="spiking_resnet18")
    p.add_argument("--cnf", choices=("ADD", "AND", "IAND", "OR"), default="ADD", help="SEW residual")
    p.add_argument("--neuron", choices=("if", "plif"), default="if")
    p.add_argument("--profile", choices=_WIDTH, default="full",
                   help="full width, small quarter width, or tiny two-block smoke test")
    p.add_argument("--steps", type=int, default=4, help="number of input time steps")
    p.add_argument("--encoding", choices=("rate", "latency"), default="rate")
    p.add_argument("--epochs", type=int, default=100, help="total cosine schedule horizon")
    p.add_argument("--stop-after", type=int, help="pause after this many epochs in this invocation")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--async-prefetch", action=argparse.BooleanOptionalAction, default=False,
                   help="overlap the next pinned CIFAR batch and CUDA transfer with this step")
    p.add_argument("--cifar-loader", choices=("batch", "torchvision"), default="batch",
                   help="batch byte collation or per-image torchvision transforms")
    p.add_argument("--lr", type=float, default=.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=.9)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--validation-seed", type=int, help="hold the validation split and evaluation "
                   "spikes fixed independently of the training seed (defaults to --seed)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--amp", choices=("off", "fp16", "bf16"), default="off")
    p.add_argument("--amp-scale", type=int, help="FP16 initial scale without periodic growth. "
                   "Overflow checks and backoff remain enabled.")
    p.add_argument("--compact-pool", action=argparse.BooleanOptionalAction, default=False,
                   help="measure graph pool sizes during capture to reduce resident memory")
    p.add_argument("--reprofile-execution", action="store_true",
                   help="force automatic graph probes even on short runs and ignore saved timings")
    graph = p.add_mutually_exclusive_group()
    graph.add_argument("--training-graph", action=argparse.BooleanOptionalAction,
                       help="capture full batches, keeping SGD outside the graph")
    graph.add_argument("--graph-policy", choices=("eager", "graph", "sgd", "auto", "dynamic"),
                       help="auto probes if enough full updates remain, dynamic can recheck after drift")
    p.add_argument("--deterministic-cudnn", action=argparse.BooleanOptionalAction, default=False,
                   help="use deterministic cuDNN algorithms for spatial input gradients")
    p.add_argument("--memory-efficient", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--add-backend", choices=("auto", "fused", "separate", "counted", "ordered"), default="auto")
    p.add_argument("--fp32-readout", action=argparse.BooleanOptionalAction, default=False,
                   help="keep the final classifier and logits in FP32 under autocast")
    p.add_argument("--bn-mode", choices=("fused", "torch", "stats"), default="fused")
    p.add_argument("--numeric-policy", choices=("exact", "guarded"), default="exact",
                   help="preserve gate order during automatic ADD calibration, or allow counted rounding")
    p.add_argument("--calibrate", action="store_true", help="profile the first training batch")
    p.add_argument("--memory-budget-mib", type=int, help="implies --calibrate")
    for split in ("train", "eval"):
        p.add_argument(f"--max-{split}-batches", type=int, help="limit batches per epoch for smoke tests")

    # Apply stored defaults before parsing overrides. The download flag never
    # comes from a checkpoint, and an eval-only run needs no training split.
    initial = p.parse_args(argv)
    saved = None
    if initial.resume:
        saved = torch.load(initial.resume, map_location="cpu", weights_only=True)
        if saved.get("format") not in ("snngrow-cifar-v1", _CUSTOM_FORMAT):
            p.error("expected an SNNGrow CIFAR checkpoint")
        name = saved["config"]["model"]
        if saved["format"] == _CUSTOM_FORMAT and not _custom(name):
            p.error(f"call register_model for {name!r} before loading the checkpoint")
        if name not in list_models() or _custom(name) != (saved["format"] == _CUSTOM_FORMAT):
            p.error("checkpoint model does not match its format")
        p.set_defaults(**{key: saved["config"].get(key, p.get_default(key)) for key in _CONFIG})
        p.set_defaults(data=Path(saved["config"]["data"]))
        if ("numeric_policy" not in saved["config"] and saved.get("calibration")
                and saved["calibration"].get("version") == 1):
            # Existing checkpoints keep their original arithmetic on resume.
            p.set_defaults(numeric_policy="guarded")
        if initial.eval_only and initial.device == "cpu":
            p.set_defaults(amp="off", async_prefetch=False)
    if overrides:
        p.set_defaults(**overrides)
    a = p.parse_args(argv)
    # An explicit probe request is local to this invocation. Resume may
    # reuse the resulting measurements without repeating the search.
    a.force_profile = initial.calibrate or a.reprofile_execution
    if initial.training_graph is not None:
        a.graph_policy = "graph" if initial.training_graph else "eager"
    elif a.graph_policy is None:
        a.graph_policy = "graph" if a.training_graph else "eager"
    if a.eval_only:
        a.graph_policy = "eager"
    a.training_graph = a.graph_policy != "eager"
    a.calibrate = a.calibrate or a.memory_budget_mib is not None
    if _custom(a.model):
        if a.fp32_readout:
            p.error("use FP32Readout inside the registered model factory")
        # A factory owns its layer schedule. For custom classifiers the
        # calibration flag selects the execution policy, never ResNet tiles.
        if not a.eval_only:
            if (a.calibrate and a.graph_policy == "eager" and initial.graph_policy is None
                    and initial.training_graph is None):
                a.graph_policy = "auto"
                a.training_graph = True
            requested = a.training_graph or a.calibrate or a.compact_pool or a.reprofile_execution
            if requested and not _graph_safe(a.model):
                p.error("registered models use eager execution unless registered with graph_safe=True")
            if (a.calibrate or a.reprofile_execution) and a.graph_policy not in ("auto", "dynamic"):
                p.error("use auto or dynamic for registered model calibration")
            if a.compact_pool and not a.training_graph:
                p.error("compact_pool requires a graph policy")
        a.calibrate = False
        if (a.profile, a.neuron, a.cnf, a.bn_mode, a.memory_efficient, a.add_backend,
                a.numeric_policy) != ("full", "if", "ADD", "fused", "auto", "auto", "exact"):
            p.error("set registered model architecture in the factory, not via ResNet options")
    if a.eval_only and saved is None:
        p.error("--eval-only requires --resume")
    if a.training_graph and (a.device != "cuda" or a.amp == "fp16"):
        p.error("--training-graph requires --device cuda and --amp off or bf16")
    if a.test and not a.eval_only:
        p.error("--test requires --eval-only")
    if not 0 <= a.val_size < (64 if a.fake else 50000):
        p.error("--val-size must be nonnegative and smaller than the training split")
    if a.fake and a.download:
        p.error("synthetic training cannot download data")
    if a.validation_seed is None:
        a.validation_seed = a.seed
    if not 0 <= a.validation_seed < 2**32:
        p.error("validation seed must fit uint32")
    if saved is not None:
        if a.validation_seed != saved["config"].get("validation_seed", saved["config"]["seed"]):
            p.error("checkpoint mismatch for --validation-seed")
        fixed = ("model", "profile", "neuron", "cnf", "dataset", "fake", "steps", "val_size", "seed")
        if a.encoding != saved["config"].get("encoding", "rate"):
            p.error("checkpoint mismatch for --encoding")
        if not a.eval_only:
            if a.amp_scale != saved["config"].get("amp_scale"):
                p.error("checkpoint mismatch for --amp-scale")
            if a.fp32_readout != saved["config"].get("fp32_readout", False):
                p.error("checkpoint mismatch for --fp32-readout")
            fixed += ("lr", "momentum", "weight_decay", "batch_size", "amp", "device")
            if a.epochs <= saved["epoch"]:
                p.error("training is complete. Set --epochs above the completed epoch to extend it")
        for key in fixed:
            if getattr(a, key) != saved["config"][key]:
                p.error(f"checkpoint mismatch for --{key.replace('_', '-')}")
    for key in ("epochs", "steps", "batch_size", "stop_after", "max_train_batches",
                "max_eval_batches", "memory_budget_mib"):
        if getattr(a, key) is not None and getattr(a, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if a.async_prefetch and (a.device != "cuda" or a.workers or a.fake or
                             a.cifar_loader != "batch" or _custom(a.model)):
        p.error("async_prefetch needs a built-in CUDA model and real CIFAR batch data with zero workers")
    if a.workers < 0 or not 0 <= a.seed < 2**32:
        p.error("workers must be nonnegative and seed must fit uint32")
    if not all(math.isfinite(v) for v in (a.lr, a.momentum, a.weight_decay)) or (
            a.lr <= 0 or a.weight_decay < 0 or a.momentum < 0):
        p.error("SGD requires finite positive lr and nonnegative momentum and weight decay")
    if a.amp_scale is not None and not a.eval_only:
        if (a.amp != "fp16" or type(a.amp_scale) is not int or not 1 <= a.amp_scale <= 65536
                or a.amp_scale & (a.amp_scale - 1)):
            p.error("--amp-scale requires fp16 and a power of two in [1, 65536]")
    if a.device == "cpu" and a.amp != "off":
        p.error("AMP requires --device cuda")
    if a.device == "cpu" and a.calibrate and not a.eval_only:
        p.error("training calibration requires --device cuda")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --device cpu for the reference path")
    if a.amp == "bf16" and not torch.cuda.is_bf16_supported():
        p.error("BF16 is unavailable on this device")
    return a, saved


def _classes(a):
    return 10 if a.dataset == "cifar10" else 100


def _model_config(a):
    if _custom(a.model):
        raise ValueError("this comparison requires a built-in ResNet")
    return dict(layers=(1, 1) if a.profile == "tiny" else _DEPTH[a.model[-2:]],
                widths=_WIDTH[a.profile], in_channels=3, small_stem=True,
                num_classes=_classes(a), neuron=a.neuron,
                sew=a.cnf if a.model.startswith("sew") else None,
                memory_efficient={"auto": "auto", "true": True, "false": False}[a.memory_efficient],
                add_backend=a.add_backend, bn_mode=a.bn_mode,
                fp32_readout=getattr(a, "fp32_readout", False))


def _build_model(a, saved=None):
    if _custom(a.model):
        model = _build_custom(a.model, _classes(a), a.device)
        if saved is not None:
            _load_custom(model, _classes(a), saved)
        return model
    model_config = _model_config(a)
    model = PackedResNet(**model_config, backend="cuda" if a.device == "cuda" else "reference").to(a.device)
    if saved is not None:
        model.load_state_dict(saved["model"])
        if (a.eval_only and saved["calibration"] and a.device == "cuda"
                and saved["calibration"].get("numeric_policy", "guarded") == a.numeric_policy):
            try:
                model.restore_schedule_(saved["calibration"])
            except ValueError:
                warnings.warn("Checkpoint schedule does not match. Using local model settings.")
    return model


def _forward(a, model, x):
    return _custom_forward(model, x, _classes(a)) if _custom(a.model) else model(x)


def _eval_rng(a, *, loader=False):
    """Identical validation workers and spike draws across independent trainings."""
    seed = getattr(a, "validation_seed", a.seed)
    if loader:
        return torch.Generator().manual_seed(seed + 3)
    return torch.Generator(device=a.device).manual_seed(seed + 4)


def _loader(a, train, generator):
    from torchvision import datasets, transforms

    augment = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
    transform = transforms.Compose([*augment, transforms.ToTensor()])
    source_train = train or (a.val_size > 0 and not a.test)
    collate = None
    if a.fake:
        ds = datasets.FakeData(size=64 if source_train else 32, image_size=(3, 32, 32),
                               num_classes=10 if a.dataset == "cifar10" else 100,
                               transform=transform, random_offset=0 if source_train else 10000)
    else:
        cls = datasets.CIFAR10 if a.dataset == "cifar10" else datasets.CIFAR100
        ds = cls(root=str(a.data), train=source_train, transform=transform, download=a.download)
        if (getattr(a, "cifar_loader", "batch") == "batch"
                and isinstance(getattr(ds, "data", None), np.ndarray)):
            from ._cifar_batch import batch_loader
            ds, collate = batch_loader(ds, train, workers=a.workers, pin=a.device == "cuda")
    if source_train and a.val_size:
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.validation_seed + 5))
        ds = Subset(ds, (order[a.val_size:] if train else order[:a.val_size]).tolist())
    # Workers are recreated and seeded from the saved generator at each epoch.
    return DataLoader(ds, batch_size=a.batch_size, shuffle=train, generator=generator,
                      num_workers=a.workers, collate_fn=collate, pin_memory=a.device == "cuda")


def _rng_state(a, shuffle, encoder):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gaussian, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if a.device == "cuda" else None,
                shuffle=shuffle.get_state(), encoder=encoder.get_state())


def _restore_rng(state, shuffle, encoder):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    shuffle.set_state(state["shuffle"])
    encoder.set_state(state["encoder"])


def _schedule(a, model, sample, previous):
    budget = a.memory_budget_mib * 2**20 if a.memory_budget_mib else None
    policy = getattr(a, "numeric_policy", "exact")
    if (previous and previous["budget_bytes"] == budget and previous["shape"] == list(sample.shape)
            and previous.get("numeric_policy", "guarded") == policy):
        try:
            model.restore_schedule_(previous)
        except ValueError:
            # The GPU or an explicit dispatch option changed.
            pass
        else:
            return previous
    report = model.calibrate_(sample, memory_budget_bytes=budget, repeats=3, numeric_policy=policy)
    if budget is not None and not report["fits_budget"]:
        warnings.warn("No candidate met the memory budget. Selected the lowest measured peak.",
                      RuntimeWarning)
    return report


def _encode(a, images, generator):
    if a.encoding == "latency":
        return encode_latency(images, a.steps)
    return encode_rate(images, a.steps, generator)


def _wait_for_cooling():
    marker = os.environ.get("SNNGROW_COOL_MARKER")
    if marker:
        start = time.monotonic()
        while os.path.exists(marker):
            if time.monotonic() - start > 300:
                raise TimeoutError("GPU cooling exceeded five minutes")
            time.sleep(.25)


class _GraphRunner:
    """Choose a full-batch policy after calibration, optionally monitoring drift."""
    def __init__(self, model, amp, policy="graph", expected_steps=1000, budget=None, compact_pool=False,
                 previous=None, pool_plan=None, *, force_profile=False):
        self.model = model
        self.dtype = torch.bfloat16 if amp == "bf16" else None
        self.policy = "auto" if policy == "dynamic" else policy
        self.defer = (self.policy == "auto" and not force_profile and budget is None
                      and expected_steps <= _probe_limit())
        self.monitor = (_ExecutionMonitor(expected_steps)
                        if policy == "dynamic" and not self.defer else None)
        self.expected_steps = expected_steps
        self.compact_pool = compact_pool
        self.budget = budget
        self.report = self.graph = None
        self.previous, self.pool_plan = previous, pool_plan
        self.checked = False

    def prepare(self, optimizer, x, y):
        deciding = self.policy == "auto" or (self.monitor is not None and self.monitor.pending)
        if not deciding and (self.policy == "eager" or self.graph is not None):
            return self.graph is not None
        if deciding:
            start = time.perf_counter_ns()
        if deciding and self.defer:
            self.report = _reuse_or_defer(self.model, optimizer, x, self.dtype, self.compact_pool,
                                          self.previous, self.expected_steps)
        if (not self.checked and isinstance(self.model, _RegisteredClassifier)
                and (not self.defer or self.report["chosen"]["policy"] != "eager")):
            self.model.check_capture(x, y, self.dtype)
            self.checked = True
        if self.monitor and self.monitor.pending:
            # The last epoch has synchronized. Drop borrowed gradients and
            # the previous graph pool before the independent probe copies.
            optimizer.zero_grad(set_to_none=True)
            self.graph = self.previous = None
            self.policy = "auto"
            self.expected_steps = self.monitor.remaining
            self.monitor.pending = False
            self.monitor.reprofiles += 1
        if self.policy == "auto" and not self.defer:
            try:
                self.report = calibrate_training_graph(
                    self.model, optimizer, x, y, amp_dtype=self.dtype,
                    expected_steps=self.expected_steps, memory_budget_bytes=self.budget,
                    compact_pool=self.compact_pool, previous=self.previous)
            except torch.cuda.OutOfMemoryError:
                if not self.monitor or not self.monitor.reprofiles or self.report is None:
                    raise
                # Only the optional probe failed. Retry the previously
                # measured policy, never repeat a live training step.
                self.report = dict(self.report, expected_steps=self.expected_steps,
                                   calibration_us=0., reprofile_oom=True)
                warnings.warn("Reprofiling ran out of memory. Keeping the previous policy.",
                              RuntimeWarning)
        if deciding:
            selected = time.perf_counter_ns()
            chosen = self.report["chosen"]
            self.policy = chosen["policy"]
            # A different horizon can switch eager/graph/SGD. Each measured
            # graph owns its own bounded size hint, even if it lost last time.
            if isinstance(chosen.get("pool_plan"), dict):
                self.pool_plan = chosen["pool_plan"]
            if not self.report["fits_budget"]:
                warnings.warn("No execution policy met the budget. Using the lowest measured peak.",
                              RuntimeWarning)
        if self.policy != "eager" and self.graph is None:
            options = {"optimizer": optimizer} if self.policy == "sgd" else {}
            if self.compact_pool:
                options.update(compact_pool=True, pool_plan=self.pool_plan)
            self.graph = PackedTrainingGraph(self.model, x, y, amp_dtype=self.dtype, **options)
        if deciding and self.report.get("version") == 1:
            capture_us = 0.
            if self.graph is not None:
                # Include pending warmup and buffer restoration once, never on replay.
                torch.cuda.current_stream(x.device).synchronize()
                capture_us = (time.perf_counter_ns() - selected) * .001
            _payback(self.report, (selected - start) * .001, capture_us)
        return self.graph is not None


def _epoch(a, model, loader, encoder, *, optimizer=None, scaler=None, calibrate=False,
           previous=None, training_graph=None):
    training = optimizer is not None
    model.train(training)
    monitor = training_graph.monitor if training and training_graph is not None else None
    limit = a.max_train_batches if training else a.max_eval_batches
    dtype = torch.bfloat16 if a.amp == "bf16" else torch.float16
    total = torch.zeros(3, dtype=torch.float64, device=a.device)
    samples, batches, graph_batches, captured_steps, calibration = 0, 0, 0, 0, None
    start = time.perf_counter()
    defer = calibrate or (training and training_graph is not None)
    with torch.set_grad_enabled(training), _batches(
            loader, limit, getattr(a, "async_prefetch", False), defer_first=defer) as inputs:
        for images, labels, _ in inputs:
            _wait_for_cooling()
            x = _encode(a, images.to(a.device, non_blocking=True), encoder)
            y = labels.to(a.device, non_blocking=True)
            full_graph = training and training_graph is not None and len(y) == a.batch_size
            if training and (not full_graph or (calibrate and batches == 0)
                             or training_graph.policy in ("eager", "auto")):
                optimizer.zero_grad(set_to_none=True)
            if training and calibrate and batches == 0:
                with torch.autocast(a.device, enabled=a.amp != "off", dtype=dtype):
                    calibration = _schedule(a, model, x, previous)
                optimizer.zero_grad(set_to_none=True)
            stop_timing = None
            if full_graph:
                full_graph = training_graph.prepare(optimizer, x, y)
                if monitor:
                    stop_timing = monitor.start()
            captured_step = full_graph and training_graph.policy == "sgd"
            if full_graph:
                # Graph replay owns autocast and replaces every parameter's
                # gradient. Only full training batches use its static buffers.
                loss, logits = training_graph.graph(x, y)
                graph_batches += 1
            else:
                with torch.autocast(a.device, enabled=a.amp != "off", dtype=dtype):
                    logits = _forward(a, model, x)
                    loss = F.cross_entropy(logits, y)
            if not captured_step and not torch.isfinite(loss):
                raise FloatingPointError("nonfinite CIFAR loss")
            if captured_step:
                # The captured update already checked the loss. No Python
                # optimizer hooks run during CUDA replay.
                captured_steps += 1
            elif full_graph:
                optimizer.step()
            elif training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            if stop_timing is not None:
                stop_timing.record()
            matches = logits.detach().topk(5, dim=1).indices.eq(y[:, None])
            total[0] += loss.detach() * len(y)
            total[1] += matches[:, 0].sum()
            total[2] += matches.sum()
            samples += len(y)
            batches += 1
    if not samples:
        raise RuntimeError("empty CIFAR split")
    loss_sum, correct1, correct5 = total.tolist()
    timing = monitor.finish(training_graph.report) if monitor else None
    return dict(samples=samples, batches=batches, graph_batches=graph_batches,
                captured_optimizer_steps=captured_steps,
                eager_batches=batches - graph_batches, loss=loss_sum / samples,
                top1=100 * correct1 / samples, top5=100 * correct5 / samples,
                seconds=time.perf_counter() - start,
                **({"execution_monitor": timing} if timing else {})), calibration


def _output(a):
    previous = a.resume.resolve() if a.resume else None
    if a.output is None:
        if previous and previous.name == "last.pt":
            a.output = previous.parent
        else:
            a.output = Path("runs") / datetime.now().strftime("cifar-%Y%m%d-%H%M%S-%f")
    a.output.mkdir(parents=True, exist_ok=True)
    metrics = a.output / "metrics.jsonl"
    if previous != a.output.resolve() / "last.pt":
        if any(a.output.iterdir()):
            raise FileExistsError(f"expected empty --output directory: {a.output}")
        metrics.touch(exist_ok=False)
    elif not metrics.is_file() or metrics.is_symlink() or (a.output / "best.pt").is_symlink():
        raise FileExistsError("resume into a fresh --output directory for copied checkpoints")
    return metrics


def _save(state, path):
    # Keep the previous complete checkpoint available until serialization succeeds.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        torch.save(state, staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def main(argv=None):
    return _execute(*_arguments(argv))


def _execute(a, saved, *, verbose=True, model=None, on_epoch_end=None):
    previous = torch.backends.cudnn.deterministic
    try:
        if a.deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
        return _run(a, saved, verbose=verbose, model=model, on_epoch_end=on_epoch_end)
    finally:
        torch.backends.cudnn.deterministic = previous


def _run(a, saved, *, verbose=True, model=None, on_epoch_end=None):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.random.default_generator.manual_seed(a.seed)
    if a.device == "cuda":
        torch.cuda.manual_seed(a.seed)
    shuffle = torch.Generator().manual_seed(a.seed + 1)
    encoder = torch.Generator(device=a.device).manual_seed(a.seed + 2)
    validation = _loader(a, False, _eval_rng(a, loader=True))
    train = None if a.eval_only else _loader(a, True, shuffle)
    config = {key: getattr(a, key) for key in _CONFIG}
    config["data"] = str(a.data)
    attached = model is not None
    if not attached:
        model = _build_model(a, saved)
    custom = _custom(a.model)
    model_config = _custom_config(model, _classes(a)) if custom else _model_config(a)
    completed = getattr(model, "_cifar_epoch", 0) if a.eval_only else 0
    best = -1.
    if saved is not None:
        completed, best = saved["epoch"], saved["best_top1"]
    info = dict(seed=a.seed, validation_seed=a.validation_seed, dataset=a.dataset, fake=a.fake,
                profile=a.profile, model=a.model,
                eval_split="validation" if a.val_size and not a.test else "test",
                limited=bool(a.max_train_batches or a.max_eval_batches))

    def evaluate():
        rng = _eval_rng(a)
        return _epoch(a, model, validation, rng)[0]

    if a.eval_only:
        result = dict(**info, epoch=completed, eval=evaluate())
        if verbose:
            print(json.dumps(result), flush=True)
        return result

    metrics = _output(a)
    if attached:
        # Accept the caller's initialized weights on a fresh run. Explicit
        # resume restores the same state as the CLI, including calibration.
        if saved is not None:
            if custom:
                _load_custom(model, _classes(a), saved)
            else:
                model.load_state_dict(saved["model"], strict=True)
        if not custom:
            model.clear_schedule_()
    optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum,
                                weight_decay=a.weight_decay)
    updates = 0

    def count_update(*_):
        nonlocal updates
        updates += 1

    optimizer.register_step_post_hook(count_update)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    # Keep the standard dynamic scaler unless a controlled comparison
    # explicitly requests a stable starting scale. Retain inf detection,
    # skipped updates and backoff, even after a checkpoint restart.
    options = (dict(init_scale=float(a.amp_scale), growth_interval=2**31 - 1)
               if a.amp_scale is not None else {})
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp == "fp16", **options)
    calibration = execution = pool_plan = None
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        if scheduler.T_max != a.epochs:
            # An explicitly changed horizon starts the next epoch at the
            # corresponding point of the new cosine, even after reaching zero.
            scheduler.T_max = a.epochs
            for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = base * .5 * (1 + math.cos(math.pi * completed / a.epochs))
        _restore_rng(saved["rng"], shuffle, encoder)
        calibration = saved["calibration"]
        if not a.reprofile_execution:
            execution = saved.get("execution_calibration")
            pool_plan = saved.get("graph_pool_plan")
        del saved
    if verbose:
        print(json.dumps(dict(output=str(a.output), config=config, model_config=model_config)), flush=True)
    stop = min(a.epochs, completed + a.stop_after) if a.stop_after else a.epochs
    training_graph = None
    if a.training_graph:
        full_batches = len(train.dataset) // a.batch_size
        if a.max_train_batches:
            full_batches = min(full_batches, a.max_train_batches)
        target = _RegisteredClassifier(model, a.model, _classes(a)) if custom else model
        training_graph = _GraphRunner(target, a.amp, a.graph_policy,
                                      max(1, (stop - completed) * full_batches),
                                      a.memory_budget_mib * 2**20 if a.memory_budget_mib else None,
                                      a.compact_pool, execution, pool_plan,
                                      force_profile=getattr(a, "force_profile", False))
    for epoch in range(completed + 1, stop + 1):
        updates = 0
        old_report = training_graph.report if training_graph else None
        lr = optimizer.param_groups[0]["lr"]
        try:
            scores, report = _epoch(a, model, train, encoder, optimizer=optimizer, scaler=scaler,
                                    calibrate=a.calibrate and epoch == completed + 1,
                                    previous=calibration, training_graph=training_graph)
        finally:
            if attached:
                # Gradients can borrow the complete graph-private pool.
                # Do not pin that storage through a caller-owned parameter.
                model.zero_grad(set_to_none=True)
        if report is not None:
            calibration = report
        # _epoch synchronizes the training stream for its metric totals.
        # Retain only bounded, tensor-free metadata once no replay remains.
        # Never release the pool between epochs that can reuse the graph.
        graph_stats = graph_plan = None
        if training_graph is not None and training_graph.graph is not None:
            graph_stats = training_graph.graph.reuse_stats
            graph_plan = training_graph.graph.pool_plan
            if epoch == stop:
                if not attached:
                    model.zero_grad(set_to_none=True)
                training_graph.graph = None
        updates += scores["captured_optimizer_steps"]
        if scaler.is_enabled():
            scores["loss_scale"] = scaler.get_scale()
        scores["optimizer_steps"] = updates
        scores["skipped_steps"] = scores["batches"] - updates
        val = evaluate()
        scheduler.step()
        improved = val["top1"] > best
        best = max(best, val["top1"])
        result = dict(**info, epoch=epoch, lr=lr, train=scores, eval=val, best_top1=best)
        if training_graph is not None:
            result["graph_policy"] = training_graph.policy
            changed = training_graph.report is not old_report
            if graph_stats is not None and a.compact_pool and (changed or epoch == completed + 1):
                result["graph_pool"] = graph_stats
            if changed:
                result["execution_calibration"] = training_graph.report
        if report is not None:
            result["calibration"] = report
        state = dict(format=_CUSTOM_FORMAT if custom else "snngrow-cifar-v1",
                     epoch=epoch, best_top1=best, config=config, model_config=model_config,
                     model=_custom_state(model) if custom else model.state_dict(), calibration=calibration,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(), rng=_rng_state(a, shuffle, encoder))
        if training_graph is not None:
            if training_graph.report is not None:
                state["execution_calibration"] = training_graph.report
            if graph_plan is not None:
                state["graph_pool_plan"] = graph_plan
        if improved:
            _save(state, a.output / "best.pt")
        _save(state, a.output / "last.pt")
        with metrics.open("a", encoding="utf8") as log:
            log.write(json.dumps(result) + "\n")
        if verbose:
            print(json.dumps(result), flush=True)
        if on_epoch_end is not None:
            on_epoch_end(result)
    return result
