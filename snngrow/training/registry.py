# SPDX-License-Identifier: Apache-2.0
"""Process-local factories for packed CIFAR classifiers."""
import re

import torch
from torch import nn

from snngrow.experimental import PackedSpikes


_DEPTH = {"18": (2, 2, 2, 2), "34": (3, 4, 6, 3)}
_BUILTINS = tuple(f"{family}_resnet{depth}" for family in ("spiking", "sew") for depth in _DEPTH)
_FACTORIES = {}


def register_model(name, factory=None):
    """Register a trusted class or factory in this process.

    A factory receives num_classes and backend ("reference" or "cuda") as
    keyword arguments. Return a fresh nn.Module taking one [T,N,3,H,W]
    PackedSpikes sequence and producing floating [N,num_classes] logits.
    Keep sequence state local to forward, or implement reset_sequence()
    to clear it before each batch. Use a new name for incompatible changes.

    Register the same builder before loading a checkpoint in a new process.
    No source path, module object or factory is saved or imported on load.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
        raise ValueError("expected a lowercase model name such as my_snn_v1")

    def bind(builder):
        if not callable(builder) or isinstance(builder, nn.Module):
            raise TypeError("pass a callable factory, not an existing module")
        if name in _BUILTINS or name in _FACTORIES:
            raise ValueError(f"model name already registered: {name}")
        _FACTORIES[name] = builder
        return builder

    return bind if factory is None else bind(factory)


def list_models():
    """Return built-in and locally registered names accepted by create_model."""
    return (*_BUILTINS, *sorted(_FACTORIES))


def _custom(name):
    return name in _FACTORIES


def _build_custom(name, classes, device):
    model = _FACTORIES[name](num_classes=classes, backend="cuda" if device == "cuda" else "reference")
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
