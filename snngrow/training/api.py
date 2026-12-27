# SPDX-License-Identifier: Apache-2.0
"""Python entry points for the same packed models, splits and trainer as the CLI."""
import argparse
from contextlib import contextmanager
import random
from pathlib import Path

import numpy as np
import torch

from . import cifar


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _options(**options):
    # The CLI owns defaults, choices, checkpoint migrations and cross-option
    # validation. Never read sys.argv, abbreviate a flag or invoke a subprocess.
    flags, overrides = [], {}
    for key, value in options.items():
        if key not in cifar._CONFIG and key not in (
                "resume", "output", "data", "stop_after", "eval_only", "test", "download"):
            raise TypeError(f"unknown CIFAR option {key!r}")
        if value is None:
            continue
        name = key.replace("_", "-")
        if key in ("compact_pool", "training_graph", "deterministic_cudnn",
                   "fake", "calibrate", "download", "eval_only", "test"):
            if not isinstance(value, bool):
                raise TypeError(f"{key} must be a bool")
            if value:
                flags.append("--" + name)
            elif key in ("compact_pool", "training_graph", "deterministic_cudnn"):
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


def create_model(name="spiking_resnet18", *, dataset="cifar10", profile="full", neuron="if",
                 cnf="ADD", bn_mode="fused", memory_efficient="auto", add_backend="auto",
                 device="cpu"):
    """Build a packed CIFAR classifier. The dataset selects 10 or 100 logits."""
    args, _ = _options(model=name, dataset=dataset, profile=profile, neuron=neuron,
                       cnf=cnf, bn_mode=bn_mode, memory_efficient=memory_efficient,
                       add_backend=add_backend, device=device)
    return cifar._build_model(args)


class CIFARData:
    """Reproducible train, validation and test loaders plus packed spike encoding.

    Images stay on the CPU until encode(). The validation split uses only
    training images. Each call to loader() starts a new sequence of batches.
    """

    def __init__(self, dataset="cifar10", *, root="data", batch_size=64, val_size=5000,
                 steps=4, encoding="rate", seed=2026, validation_seed=None,
                 workers=0, device="cpu", download=False, fake=False):
        self._options = dict(dataset=dataset, data=Path(root), batch_size=batch_size,
                             val_size=val_size, steps=steps, encoding=encoding, seed=seed,
                             validation_seed=validation_seed, workers=workers, device=device,
                             download=download, fake=fake)
        self._args, _ = _options(**self._options)

    @property
    def num_classes(self):
        return 10 if self._args.dataset == "cifar10" else 100

    def loader(self, split):
        """Return a torchvision loader. Only the training split is augmented."""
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

    Pass a CIFARData object or a dataset root. Extra keyword arguments use
    the CLI's snake_case option names. Without explicit settings a checkpoint
    restores the original training options. fit() returns the last epoch's
    metrics and evaluate() reads a checkpoint without writing files.
    """

    def __init__(self, *, data=None, verbose=False, **options):
        if isinstance(data, CIFARData):
            overlap = data._options.keys() & options.keys()
            if overlap:
                raise TypeError(f"set {sorted(overlap)} on CIFARData only")
            options.update(data._options)
        elif data is not None:
            options["data"] = Path(data)
        for key in options:
            if key not in (*cifar._CONFIG, "data", "download"):
                raise TypeError(f"unknown trainer option {key!r}")
        self._options = options
        self.verbose = verbose
        self.output = None

    def fit(self, *, output=None, resume=None, stop_after=None):
        """Run until epochs or stop_after. Resume from last.pt at an epoch boundary."""
        args, saved = _options(**self._options, resume=resume, output=output, stop_after=stop_after)
        with _preserve_rng(args.device):
            result = cifar._execute(args, saved, verbose=self.verbose)
        self.output = args.output
        return result

    def evaluate(self, checkpoint, *, test=False):
        """Evaluate the checkpoint on its validation split or the official test set."""
        args, saved = _options(**self._options, resume=checkpoint, eval_only=True, test=test)
        with _preserve_rng(args.device):
            return cifar._execute(args, saved, verbose=self.verbose)

    def load_model(self, checkpoint):
        """Load the trained classifier and compatible calibration for inference."""
        args, saved = _options(**self._options, resume=checkpoint, eval_only=True)
        with _preserve_rng(args.device):
            return cifar._build_model(args, saved).eval()
