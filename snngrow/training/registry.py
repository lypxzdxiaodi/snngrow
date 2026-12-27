# SPDX-License-Identifier: Apache-2.0
"""Process-local factories for packed CIFAR classifiers."""
import copy
from contextlib import contextmanager
import random
import re

import numpy as np
import torch
from torch import nn

from snngrow.experimental import PackedSpikes
from snngrow.experimental.training_graph import _ClassifierAdapter, _pool_key


_DEPTH = {"18": (2, 2, 2, 2), "34": (3, 4, 6, 3)}
_BUILTINS = tuple(f"{family}_resnet{depth}" for family in ("spiking", "sew") for depth in _DEPTH)
_FACTORIES = {}


def register_model(name, factory=None, *, graph_safe=False):
    """Register a trusted class or factory in this process.

    A factory receives num_classes and backend ("reference" or "cuda") as
    keyword arguments. Return a fresh nn.Module taking one [T,N,3,H,W]
    PackedSpikes sequence and producing floating [N,num_classes] logits.
    Keep sequence state local to forward, or implement reset_sequence()
    to clear it before each batch. Use a new name for incompatible changes.

    Opt in with graph_safe=True only for deterministic, fixed-shape CUDA
    training. The model must be deepcopy-safe, use all FP32 parameters and
    keep sequence state local to forward. No host synchronization, Python
    side effects, hooks, RNG draws or data-dependent control flow. Persist
    state such as BN statistics in fixed-address buffers. Capturing runs
    Python once and replays device work only. These are caller guarantees,
    not properties that can be established by a single preflight batch.

    Trainer(graph_policy="auto") times eager, graph and graph with SGD.
    Explicit "graph", "sgd" and adaptive "dynamic" are also supported.
    Use FP32 or BF16. Partial batches and validation always run eagerly.

    Register the same builder before loading a checkpoint in a new process.
    No source path, module object or factory is saved or imported on load.
    """
    if type(graph_safe) is not bool:
        raise TypeError("graph_safe must be a bool")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
        raise ValueError("expected a lowercase model name such as my_snn_v1")

    def bind(builder):
        if not callable(builder) or isinstance(builder, nn.Module):
            raise TypeError("pass a callable factory, not an existing module")
        if name in _BUILTINS or name in _FACTORIES:
            raise ValueError(f"model name already registered: {name}")
        _FACTORIES[name] = (builder, graph_safe)
        return builder

    return bind if factory is None else bind(factory)


def list_models():
    """Return built-in and locally registered names accepted by create_model."""
    return (*_BUILTINS, *sorted(_FACTORIES))


def _custom(name):
    return name in _FACTORIES


def _graph_safe(name):
    return _FACTORIES[name][1]


def _build_custom(name, classes, device):
    model = _FACTORIES[name][0](num_classes=classes, backend="cuda" if device == "cuda" else "reference")
    if not isinstance(model, nn.Module):
        raise TypeError("a registered factory must return an nn.Module")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("a registered classifier needs trainable parameters")
    if hasattr(model, "reset_sequence") and not callable(model.reset_sequence):
        raise TypeError("reset_sequence must be callable")
    # Fail before training starts if a checkpoint cannot represent the model.
    _custom_state(model)
    return model.to(device)


def _custom_config(model, classes):
    # Optimizer restoration is positional even if state_dict keys match.
    return dict(num_classes=classes, parameters=[(k, p.requires_grad)
                                                 for k, p in model.named_parameters()])


def _custom_state(model):
    state = model.state_dict()
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("registered models require tensor-only state_dict entries")
    return state


def _load_custom(model, classes, saved):
    own, state = _custom_state(model), saved["model"]
    if (_custom_config(model, classes) != saved["model_config"] or own.keys() != state.keys()
            or any(not isinstance(state[k], torch.Tensor) or state[k].shape != t.shape
                   or state[k].dtype != t.dtype for k, t in own.items())):
        raise ValueError("checkpoint does not match registered model structure or parameter order")
    model.load_state_dict(state, strict=True)


def _custom_forward(model, x, classes):
    if not isinstance(x, PackedSpikes) or len(x.shape) != 5 or x.shape[2] != 3 or min(x.shape) < 1:
        raise ValueError("registered classifiers expect [T,N,3,H,W] PackedSpikes")
    reset = getattr(model, "reset_sequence", None)
    if reset is not None:
        reset()
    logits = model(x)
    if (not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
            or logits.shape != (x.shape[1], classes) or logits.device != x.device):
        raise ValueError(f"expected floating [{x.shape[1]},{classes}] logits on {x.device}")
    return logits


def _host_rng():
    # NumPy holds its MT19937 keys in an ndarray. Compare contents directly.
    name, keys, pos, gaussian, cached = np.random.get_state()
    return random.getstate(), name, keys.tobytes(), pos, gaussian, cached


@contextmanager
def _fork_host_rng():
    # A rejected warm-up must not consume future data augmentation draws.
    python, numpy = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


class _RegisteredClassifier(_ClassifierAdapter):
    """Share live parameter objects and reuse the common packed graph engine."""

    def __init__(self, model, name, classes):
        super().__init__()
        self.model = model
        self.registration = name
        self.num_classes = classes

    def forward(self, x):
        return _custom_forward(self.model, x, self.num_classes)

    def check_capture(self, x, labels, dtype):
        # Fail before recording any kernels or mutating the real network.
        m = self.model
        if (not _graph_safe(self.registration) or hasattr(m, "reset_sequence")
                or any(not p.requires_grad or p.dtype != torch.float32 for p in m.parameters())
                or any(u._forward_hooks or u._forward_pre_hooks or u._backward_hooks
                       or u._backward_pre_hooks for u in m.modules())
                or any(p._backward_hooks or getattr(p, "_post_accumulate_grad_hooks", None)
                       for p in m.parameters())):
            raise ValueError("graph_safe training needs a stateless forward, trainable FP32 "
                             "parameters and no user hooks")
        with _fork_host_rng(), torch.random.fork_rng(devices=[x.device.index]):
            host, cpu, gpu = _host_rng(), torch.get_rng_state(), torch.cuda.get_rng_state(x.device)
            net = copy.deepcopy(self)
            before = _pool_key(net, x.shape, dtype, (), 0)

            def bindings():
                # BN updates buffer contents by design. A forward must never
                # replace buffers or write trainable tensors during capture.
                return (tuple((id(t), t.data_ptr()) for t in net.buffers()),
                        tuple((id(t), t.data_ptr(), t._version) for t in net.parameters()))

            original = bindings()
            with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype, cache_enabled=False):
                loss = nn.functional.cross_entropy(net(x), labels)
            torch.autograd.grad(loss, tuple(net.parameters()))
            if (host != _host_rng()
                    or not torch.equal(cpu, torch.get_rng_state())
                    or not torch.equal(gpu, torch.cuda.get_rng_state(x.device))
                    or before != _pool_key(net, x.shape, dtype, (), 0)
                    or original != bindings()):
                raise ValueError("graph_safe forward changed RNG, module options, "
                                 "trainable parameters or buffer storage")
