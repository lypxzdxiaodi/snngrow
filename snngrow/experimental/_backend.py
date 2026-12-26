# SPDX-License-Identifier: Apache-2.0
"""Lazy loading keeps CPU-only installations usable."""
from functools import lru_cache
import importlib

import torch


@lru_cache(None)
def cuda_extension():
    try:
        ext = importlib.import_module("snngrow_backend")
    except ModuleNotFoundError as exc:
        if exc.name != "snngrow_backend":
            raise
        return None
    return ext if hasattr(ext, "packed_conv2d_cuda") else None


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
