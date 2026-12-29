# SPDX-License-Identifier: Apache-2.0
"""Python entry points for the same packed models, splits and trainer as the CLI."""
import argparse
import copy
from contextlib import contextmanager
import random
from pathlib import Path

import numpy as np
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from . import cifar
from .registry import _custom


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _options(**options):
    # The CLI owns defaults, choices, checkpoint migrations and cross-option
    # validation. Never read sys.argv, abbreviate a flag or invoke a subprocess.
    flags, overrides = [], {}
    for key, value in options.items():
        if key not in cifar._CONFIG and key not in (
                "resume", "output", "data", "stop_after", "eval_only", "test", "download",
                "reprofile_execution"):
            raise TypeError(f"unknown CIFAR option {key!r}")
        if value is None:
            continue
        name = key.replace("_", "-")
        if key in ("compact_pool", "training_graph", "deterministic_cudnn", "fp32_readout",
                   "fake", "calibrate", "download", "eval_only", "test", "reprofile_execution",
                   "async_prefetch"):
            if not isinstance(value, bool):
                raise TypeError(f"{key} must be a bool")
            if value:
                flags.append("--" + name)
            elif key in ("compact_pool", "training_graph", "deterministic_cudnn", "fp32_readout",
                         "async_prefetch"):
                flags.append("--no-" + name)
            elif key in ("fake", "calibrate"):
                # Explicit False must take precedence over a checkpoint default.
                overrides[key] = False
        elif isinstance(value, bool) and key == "memory_efficient":
            flags.append("--memory-efficient=" + str(value).lower())
        else:
            flags.append(f"--{name}={value}")
    return cifar._arguments(flags, parser=_Parser, overrides=overrides)


@contextmanager
def _preserve_rng(device):
    # Trainer calls are independent runs. Avoid perturbing a caller's
    # augmentation, dropout or initialization sequence, even on failure.
    py, np_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def _architecture(model):
    if _custom(model._cifar_options["model"]):
        # User modules can maintain counters and other nonstructural fields.
        modules = tuple((k, type(m)) for k, m in model.named_modules())
        layout = tuple((k, tuple(t.shape), t.dtype, t.device, t.requires_grad)
                       for k, t in (*model.named_parameters(), *model.named_buffers()))
        return modules, layout
    # A v1 checkpoint can reconstruct the factory architecture and weights,
    # but not arbitrary module replacements, neuron settings or tied tensors.
    # Per-block dispatch options are mutable during automatic scheduling.
    scalars = (str, int, float, bool, type(None), tuple)
    modules = tuple((name, type(m), tuple((k, v) for k, v in vars(m).items()
                    if not k.startswith("_") and k != "training" and type(v) in scalars
                    and (not name or k not in ("memory_efficient", "add_backend"))))
                    for name, m in model.named_modules())
    layout = tuple((name, tuple(t.shape), t.dtype, t.device) for name, t in
                   (*model.named_parameters(), *model.named_buffers()))
    return modules, layout


def _remember_run(model, args, epoch):
    # Keep only scalar input defaults for a later live evaluation. Never
    # attach an optimizer, checkpoint, RNG tensor or graph to the model.
    keys = ("steps", "encoding", "amp", "batch_size", "val_size", "seed",
            "validation_seed", "fake", "deterministic_cudnn", "max_eval_batches")
    model._cifar_inputs = {k: getattr(args, k) for k in keys}
    model._cifar_epoch = epoch


def _factory_model(args, saved=None):
    model = cifar._build_model(args, saved)
    keys = ("model", "dataset", "profile", "neuron", "cnf", "bn_mode", "memory_efficient",
            "add_backend", "device", "fp32_readout")
    model._cifar_options = {k: getattr(args, k) for k in keys}
    model._cifar_structure = _architecture(model)
    if saved is not None:
        _remember_run(model, args, saved["epoch"])
    return model


def _check_model(model):
    if not isinstance(model, torch.nn.Module) or not hasattr(model, "_cifar_structure"):
        raise TypeError("pass the model name or an instance from create_model or load_model")
    if _architecture(model) != model._cifar_structure:
        raise ValueError("model architecture, dtype or device changed since creation")
    param = next(model.parameters())
    if param.is_cuda and param.device.index != torch.cuda.current_device():
        raise ValueError("select the model's CUDA device before using Trainer")


@contextmanager
def _preserve_mode(model, *, training=False):
    # Preserve mixed train/eval trees. A shape-specific forward can also
    # reconfigure block dispatch. Keep the existing plan on read-only calls.
    if model is None:
        yield
        return
    modes = [(m, m.training) for m in model.modules()]
    keep_dispatch = not training and isinstance(model, PackedResNet)
    if keep_dispatch:
        active = model._active_schedule
        settings = [(m, name, getattr(m, name)) for m, _ in modes
                    for name in ("memory_efficient", "add_backend") if hasattr(m, name)]
    try:
        yield
    finally:
        for m, flag in modes:
            m.training = flag
        if keep_dispatch:
            model._active_schedule = active
            for m, name, value in settings:
                setattr(m, name, value)


def create_model(name="spiking_resnet18", *, dataset="cifar10", profile="full", neuron="if",
                 cnf="ADD", bn_mode="fused", memory_efficient="auto", add_backend="auto",
                 fp32_readout=False, device="cpu"):
    """Build a built-in or registered packed classifier for 10 or 100 classes.

    fp32_readout=True keeps the built-in classifier in FP32 under AMP.
    Registered factories define their own architecture. Only dataset and
    device are passed through to select num_classes and backend.
    """
    args, _ = _options(model=name, dataset=dataset, profile=profile, neuron=neuron,
                       cnf=cnf, bn_mode=bn_mode, memory_efficient=memory_efficient,
                       add_backend=add_backend, device=device, fp32_readout=fp32_readout)
    return _factory_model(args)


class CIFARData:
    """Reproducible train, validation and test loaders plus packed spike encoding.

    Images stay on the CPU until encode(). The validation split uses only
    training images. Each call to loader() starts a new sequence of batches.
    """

    def __init__(self, dataset="cifar10", *, root="data", batch_size=64, val_size=5000,
                 steps=4, encoding="rate", seed=2026, validation_seed=None,
                 workers=0, device="cpu", download=False, fake=False, cifar_loader="batch"):
        self._options = dict(dataset=dataset, data=Path(root), batch_size=batch_size,
                             val_size=val_size, steps=steps, encoding=encoding, seed=seed,
                             validation_seed=validation_seed, workers=workers, device=device,
                             download=download, fake=fake, cifar_loader=cifar_loader)
        self._args, _ = _options(**self._options)

    @property
    def num_classes(self):
        return 10 if self._args.dataset == "cifar10" else 100

    def loader(self, split):
        """Return NCHW float batches, augmenting only the training split.

        The default batch collator reads raw CIFAR bytes. Select
        cifar_loader="torchvision" for per-item dataset transforms.
        """
        if split not in ("train", "validation", "test"):
            raise ValueError("expected train, validation or test")
        if split == "validation" and not self._args.val_size:
            raise ValueError("validation requires val_size > 0")
        args = argparse.Namespace(**vars(self._args))
        args.test = split == "test"
        train = split == "train"
        shuffle = (torch.Generator().manual_seed(args.seed + 1)
                   if train else cifar._eval_rng(args, loader=True))
        return cifar._loader(args, train, shuffle)

    def generator(self, split="validation"):
        """Keep this generator across batches to match the trainer's rate draws."""
        if split in ("validation", "test"):
            return cifar._eval_rng(self._args)
        if split == "train":
            return torch.Generator(device=self._args.device).manual_seed(self._args.seed + 2)
        raise ValueError("expected train, validation or test")

    def encode(self, images, generator=None):
        """Map a floating [N,C,H,W] batch to packed [T,N,C,H,W] spikes."""
        images = images.to(self._args.device, non_blocking=True)
        return cifar._encode(self._args, images, generator)


class Trainer:
    """Train and evaluate a packed CIFAR model using the installed package.

    Pass a CIFARData object or a dataset root. model may be a built-in or
    locally registered name (use register_model for a custom classifier) or
    the actual classifier returned by create_model or load_model. For the
    latter, the architecture, dataset and device are inferred. Extra keyword
    arguments use CLI option names in snake_case. Use the target device
    when creating the model. Changing its architecture, moving the model
    to a different backend or freezing parameters requires a custom loop.

    Example with a synthetic dataset and a fresh output directory:

        data = CIFARData(fake=True, batch_size=2, val_size=8, steps=2)
        model = create_model("sew_resnet18", profile="tiny")
        trainer = Trainer(model=model, data=data, epochs=2, max_train_batches=1)
        history = []
        trainer.fit(stop_after=1, on_epoch_end=history.append)
        trainer.fit(resume=trainer.output / "last.pt", on_epoch_end=history.append)
        scores = trainer.evaluate()
        logits = next(trainer.predict_batches(data.loader("validation")))
    """

    def __init__(self, *, model=None, data=None, verbose=False, **options):
        if model is not None:
            options["model"] = model
        if isinstance(data, CIFARData):
            overlap = data._options.keys() & options.keys()
            # An energy plan records the measured loader. Enforce agreement
            # with the dataset without rejecting a matching explicit policy.
            if "cifar_loader" in overlap and options["cifar_loader"] == data._options["cifar_loader"]:
                overlap.discard("cifar_loader")
            if overlap:
                raise TypeError(f"set {sorted(overlap)} on CIFARData only")
            options.update(data._options)
        elif data is not None:
            options["data"] = Path(data)
        for key in options:
            if key not in (*cifar._CONFIG, "data", "download", "reprofile_execution"):
                raise TypeError(f"unknown trainer option {key!r}")
        self._model = None
        if model is not None and not isinstance(model, str):
            self._model = options.pop("model")
            _check_model(self.model)
            for key, expected in self.model._cifar_options.items():
                actual = options.get(key)
                if key == "memory_efficient" and isinstance(actual, bool):
                    actual = str(actual).lower()
                if actual is not None and actual != expected:
                    raise ValueError(f"model conflicts with {key}={actual!r}")
                options[key] = expected
        self._options = options
        self._data_root = None
        self.verbose = verbose
        self.output = None

    @property
    def model(self):
        """Caller-owned model, or None for training by name."""
        return self._model

    def fit(self, *, output=None, resume=None, stop_after=None, on_epoch_end=None):
        """Train in place when a model was supplied. Resume also restores weights.

        Each callback receives an independent metrics dict after checkpoint
        and log writes. Exceptions propagate. Training clears parameter
        gradients at epoch boundaries, including borrowed CUDA Graph storage.
        """
        if on_epoch_end is not None and not callable(on_epoch_end):
            raise TypeError("on_epoch_end must be callable")
        if self.model is not None:
            _check_model(self.model)
            if (not _custom(self._options["model"])
                    and not all(p.requires_grad for p in self.model.parameters())):
                raise ValueError("v1 training requires all model parameters to be trainable")
        args, saved = _options(**self._options, resume=resume, output=output, stop_after=stop_after)

        def notify(metrics):
            self.output = args.output
            self._data_root = args.data
            if self.model is not None:
                _remember_run(self.model, args, metrics["epoch"])
            if on_epoch_end is not None:
                with _preserve_rng(args.device):
                    on_epoch_end(copy.deepcopy(metrics))

        with _preserve_rng(args.device), _preserve_mode(self.model, training=True):
            return cifar._execute(args, saved, verbose=self.verbose, model=self.model, on_epoch_end=notify)

    def _evaluation(self, checkpoint, test=False):
        if not isinstance(test, bool):
            raise TypeError("test must be a bool")
        if checkpoint is None and self.model is not None:
            _check_model(self.model)
            options = dict(getattr(self.model, "_cifar_inputs", {}), **self._options)
            if self._data_root is not None:
                options.setdefault("data", self._data_root)
            args, _ = _options(**options)
            args.eval_only, args.test = True, test
            args.graph_policy, args.training_graph = "eager", False
            return args, None, self.model
        if checkpoint is None:
            if self.output is None:
                raise ValueError("pass a checkpoint or bind a model before evaluation")
            checkpoint = self.output / "last.pt"
        args, saved = _options(**self._options, resume=checkpoint, eval_only=True, test=test)
        return args, saved, None

    def evaluate(self, checkpoint=None, *, test=False):
        """Evaluate the live model, the last fit, or an explicit checkpoint.

        An explicit checkpoint runs on an independent model. No model
        weights, training flags, gradients or checkpoint files are changed.
        """
        args, saved, model = self._evaluation(checkpoint, test)
        with _preserve_rng(args.device), _preserve_mode(model):
            return cifar._execute(args, saved, verbose=self.verbose, model=model)

    def predict(self, batch, *, checkpoint=None, generator=None):
        """Return detached [N,K] logits from images or [T,N,C,H,W] PackedSpikes.

        By default each call starts the validation encoding sequence. Pass
        an explicit generator to advance it across calls. Packed inputs
        bypass encoding entirely and may provide their own sequence length.
        To reproduce the trainer's tie handling for top-1, take the first
        column of logits.topk(5, dim=1).indices on the same device.
        """
        return next(self.predict_batches((batch,), checkpoint=checkpoint, generator=generator))

    def predict_batches(self, batches, *, checkpoint=None, generator=None):
        """Yield logits for image batches, packed batches or CIFAR loader pairs.

        Load an optional checkpoint once. Use a single encoding stream and
        restore model mode and RNG before each yield, even on early exit.
        The iterator never concatenates or holds previous outputs.
        """
        args, saved, model = self._evaluation(checkpoint)
        if model is None:
            with _preserve_rng(args.device):
                model = cifar._build_model(args, saved)
            del saved
        if generator is None:
            generator = cifar._eval_rng(args)
        dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
        for batch in batches:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                batch = batch[0]
            with torch.no_grad(), _preserve_rng(args.device), _preserve_mode(model):
                if isinstance(batch, PackedSpikes):
                    x = batch.to(args.device, non_blocking=True)
                else:
                    if (not isinstance(batch, torch.Tensor) or batch.ndim != 4
                            or batch.shape[1] != 3 or not batch.is_floating_point()):
                        raise TypeError("expected floating [N,3,H,W] images or PackedSpikes")
                    x = cifar._encode(args, batch.to(args.device, non_blocking=True), generator)
                model.eval()
                with torch.autocast(args.device, enabled=args.amp != "off", dtype=dtype):
                    logits = cifar._forward(args, model, x).detach()
            del x, batch
            yield logits
            del logits

    def load_model(self, checkpoint):
        """Load the trained classifier and compatible calibration for inference."""
        args, saved = _options(**self._options, resume=checkpoint, eval_only=True)
        with _preserve_rng(args.device):
            return _factory_model(args, saved).eval()
