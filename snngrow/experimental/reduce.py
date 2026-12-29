# SPDX-License-Identifier: Apache-2.0
"""Spatial counts and average firing rates over packed [..., C, H, W] spikes."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, trace_edge
from .linear import _as_packed
from .packed import PackedSpikes


def _byte_counts(x):
    # Count adjacent pairs, then nibbles, then both halves of each byte.
    x = x - ((x >> 1) & 0x55)
    x = (x & 0x33) + ((x >> 2) & 0x33)
    return (x + (x >> 4)) & 0x0f


def _reference(data, planes, pixels):
    if not planes or pixels % 8 == 0:
        return _byte_counts(data).reshape(planes, pixels // 8).sum(1)
    # Prefix counts at the bit positions of plane boundaries. Two planes
    # may share a byte, even when the last byte of the stream is complete.
    prefix = data.new_zeros(data.numel() + 1, dtype=torch.int64)
    torch.cumsum(_byte_counts(data), 0, out=prefix[1:])
    boundary = torch.arange(planes + 1, device=data.device) * pixels
    index = boundary // 8
    mask = ((1 << (boundary % 8)) - 1).to(torch.uint8)
    partial = _byte_counts(data[index.clamp_max(data.numel() - 1)] & mask)
    counts = prefix[index] + partial
    return counts[1:] - counts[:-1]


@trace_edge
class _SpatialReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, counts, shape, keepdim, average):
        ctx.shape = shape
        ctx.divisor = shape[-2] * shape[-1] if average else 1
        values = counts.to(torch.float32 if edge is None else edge.dtype)
        if average:
            values.div_(ctx.divisor)
        return values.reshape(shape[:-2] + ((1, 1) if keepdim else ()))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        # The derivative is independent of the bits. Scale before expanding
        # so even the average requires just one gradient value per plane.
        if ctx.divisor != 1:
            grad = grad / ctx.divisor
        dx = grad.reshape(*ctx.shape[:-2], 1, 1).expand(ctx.shape)
        return dx, None, None, None, None


def _reduce(spikes, keepdim, backend, average):
    if not isinstance(keepdim, bool):
        raise TypeError("keepdim must be a bool")
    if backend not in ("auto", "reference", "cuda"):
        raise ValueError("backend must be 'auto', 'reference' or 'cuda'")
    spikes, edge = _as_packed(spikes)
    shape = spikes.shape
    if len(shape) < 3 or min(shape[-3:]) <= 0:
        raise ValueError("expected [..., C, H, W] with positive C, H, W")
    planes, pixels = math.prod(shape[:-2]), shape[-2] * shape[-1]
    ext = cuda_extension() if backend != "reference" and spikes._data.is_cuda else None
    if hasattr(ext, "packed_spatial_count_cuda"):
        counts = ext.packed_spatial_count_cuda(spikes._data, planes, pixels)
    elif backend == "cuda":
        raise RuntimeError("backend='cuda' requires CUDA spikes and the spatial count extension")
    else:
        counts = _reference(spikes._data, planes, pixels)
    return _SpatialReduce.apply(edge, counts, shape, keepdim, average)


def packed_global_sum_pool2d(spikes, keepdim=True, *, backend="auto"):
    """Count spikes over H and W. Return FP32 or the upstream gradient dtype."""
    return _reduce(spikes, keepdim, backend, False)


def packed_global_avg_pool2d(spikes, keepdim=True, *, backend="auto"):
    """Return the spatial firing fraction per channel, preserving time and batch."""
    return _reduce(spikes, keepdim, backend, True)


class _GlobalPool2d(nn.Module):
    def __init__(self, keepdim=True, *, backend="auto"):
        super().__init__()
        self.keepdim = keepdim
        self.backend = backend


class PackedGlobalSumPool2d(_GlobalPool2d):
    """Reduce packed spike maps to per-channel floating-point counts."""
    def forward(self, input):
        return packed_global_sum_pool2d(input, self.keepdim, backend=self.backend)


class PackedGlobalAvgPool2d(_GlobalPool2d):
    """Reduce packed spike maps to per-channel floating-point firing rates."""
    def forward(self, input):
        return packed_global_avg_pool2d(input, self.keepdim, backend=self.backend)


class _AddPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, shape, *edges):
        ctx.shape = shape
        ctx.pixels = shape[-2] * shape[-1]
        out = cuda_extension().packed_add_pool_cuda(data, math.prod(shape[:-2]), ctx.pixels)
        return out.view(shape[:-2])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dx = (grad / ctx.pixels)[..., None, None].expand(ctx.shape)
        return None, None, *(dx if need else None for need in ctx.needs_input_grad[2:])


def _readout(terms, pool):
    # Preserve per-stream module calls for custom pools, hooks and tracing.
    if (type(pool) is PackedGlobalAvgPool2d and not pool.keepdim
            and pool.backend in ("auto", "cuda") and len(terms) <= 8
            and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
            and all(isinstance(t, PackedSpikes) for t in terms)
            and not (pool._forward_hooks or pool._forward_pre_hooks or pool._backward_hooks
                     or getattr(pool, "_backward_pre_hooks", None) or "forward" in vars(pool))
            and not any(getattr(nn.modules.module, name, None) for name in (
                "_global_forward_hooks", "_global_forward_pre_hooks",
                "_global_backward_hooks", "_global_backward_pre_hooks"))):
        shape = terms[0].shape
        pixels = shape[-2] * shape[-1]
        if (terms[0]._data.is_cuda and 8 <= pixels <= 1024 and not pixels & (pixels - 1)
                and all(t.shape == shape and (t._carrier is None or t._carrier.dtype == torch.float32)
                        for t in terms)
                and hasattr(cuda_extension(), "packed_add_pool_cuda")):
            from .terms import _ProjectionTerms
            edges = ((terms.gradient,) if isinstance(terms, _ProjectionTerms)
                     else tuple(t._carrier for t in terms))
            return _AddPool.apply(tuple(t._data for t in terms), shape, *edges)
    pooled = pool(terms[0])
    for term in terms[1:]:
        pooled = pooled + pool(term)
    return pooled
