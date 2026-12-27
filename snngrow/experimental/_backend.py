# SPDX-License-Identifier: Apache-2.0
"""Lazy loading keeps CPU-only installations usable."""
from functools import lru_cache
import importlib

import torch


def trace_edge(cls):
    """Let AOTAutograd trace the complete VJP, including stride-zero edges.

    Dynamo 2.5 can infer requires_grad=False from the empty scalar created
    inside a Function's forward and drop its consumers' gradient. Restrict
    this to functions with explicit tensor inputs and no captured state.
    """
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "allow_in_graph"):
        return torch.compiler.allow_in_graph(cls)
    return cls


@lru_cache(None)
def _load_extension():
    try:
        ext = importlib.import_module("snngrow_backend")
    except ModuleNotFoundError as exc:
        if exc.name != "snngrow_backend":
            raise
        return None
    return ext if hasattr(ext, "packed_conv2d_cuda") else None


def cuda_extension():
    # Dynamo must see schema-backed calls. Keep pybind and the optional
    # extension import out of the traced program and off CPU-only imports.
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return torch.ops.snngrow
    return _load_extension()


def use_cuda(weight, backend):
    if backend not in ("auto", "cuda", "reference"):
        raise ValueError("backend must be 'auto', 'cuda' or 'reference'")
    if backend == "reference":
        return False
    available = weight.is_cuda and weight.dtype == torch.float32 and cuda_extension() is not None
    if backend == "cuda" and not available:
        raise RuntimeError("backend='cuda' requires float32 CUDA weights and the packed "
                           "SNNGrow extension. Build with FORCE_CUDA=1 and --no-build-isolation.")
    return available
