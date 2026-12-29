# SPDX-License-Identifier: Apache-2.0
"""Apply one bias-free filter to the exact sum of independent packed streams."""
import math

import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, use_cuda
from .amp import autocast_weight
from .tensorcore import _ACTIVE, _policy, _TensorConv
from .conv import _geometry, _input_grad
from .linear import _validate
from .packed import PackedSpikes


def _supports(weight, geometry, terms):
    (batch, c, h, w), (stride, pad, dilation, groups), out = geometry
    k = weight.size(2)
    return (2 <= terms <= 8 and batch <= 65535 and groups == 1 and k in (1, 3)
            and weight.size(3) == k and stride in ((1, 1), (2, 2))
            and pad == (k // 2, k // 2) and dilation == (1, 1)
            and max(weight.numel(), batch * c * h * w,
                    batch * weight.size(0) * math.prod(out)) <= 2147483647)


class _ProjectionGradient(torch.autograd.Function):
    """One gradient accumulator for the two consumers of the same ADD tuple."""

    @staticmethod
    def forward(ctx, *edges):
        # The carrier has no forward values. Alias one existing edge instead
        # of materializing the sum or allocating a full floating-point map.
        return edges[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, dx):
        return (dx,) * len(ctx.needs_input_grad)


class _ProjectionTerms(tuple):
    """Keep the original payloads. Only fused consumers use the shared edge."""


class _TileTerms(tuple):
    """A single block invocation owns the scratch, never the graph or model."""


def _tile_terms(terms):
    stats = _ACTIVE.get()
    if (stats is None or not stats.reuse_tiles or len(terms) not in (2, 3)
            or not terms[0]._data.is_cuda or not torch.is_autocast_enabled()):
        return terms
    result = _TileTerms(terms)
    result.edges = ((terms.gradient,) if isinstance(terms, _ProjectionTerms)
                    else tuple(x._carrier for x in terms))
    result.pair = []
    return result


def _projection_terms(terms):
    # A and B each see the very same sum. Every live term needs A' + B'.
    # Keep per-use accumulation order when a carrier appears twice.
    if (not torch.is_grad_enabled() or not 2 <= len(terms) <= 8
            or not terms[0]._data.is_cuda
            or (hasattr(torch, "compiler") and torch.compiler.is_compiling())):
        return terms
    edges = tuple(x._carrier for x in terms if x.requires_grad)
    if (len(edges) < 2 or len({id(e) for e in edges}) != len(edges)
            or any(e.dtype != torch.float32 for e in edges)):
        return terms
    result = _ProjectionTerms(terms)
    result.gradient = _ProjectionGradient.apply(*edges)
    return result


def _extend_projection(previous, terms):
    """Join the new residual edge to the existing sum without touching its bits.

    For (a,b) -> (a,b,c), the next projection contributes g to all
    three terms. Only a and b also receive the current block's dX. Add
    g + dX once, then distribute through the previous edge. A projection
    resets the prefix. Never group a repeated edge or a partial prefix.
    """
    if (not isinstance(previous, _ProjectionTerms) or len(terms) != len(previous) + 1
            or not all(t is p for t, p in zip(terms, previous))):
        return _projection_terms(terms)
    tail = terms[-1]._carrier
    if (len(terms) > 8 or not terms[-1].requires_grad or tail.dtype != torch.float32
            or any(t._carrier is tail for t in previous)):
        return terms
    result = _ProjectionTerms(terms)
    result.gradient = _ProjectionGradient.apply(previous.gradient, tail)
    return result


class _Terms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, physical, logical, geometry, mode, *edges):
        shape, params, spatial = geometry
        w = autocast_weight(weight)
        ext = cuda_extension()
        if mode == "ordered":
            op = ext.packed_ordered_cuda
        else:
            op = ext.packed_counted_cuda if mode == "counted" else ext.packed_terms_cuda
        y = op(physical, w, shape, *params)
        ctx.save_for_backward(w, *physical)
        ctx.logical, ctx.geometry = logical, geometry
        return y.reshape(*logical[:-3], w.size(0), *spatial)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        w, *physical = ctx.saved_tensors
        shape, params, spatial = ctx.geometry
        grad = grad.reshape(shape[0], w.size(0), *spatial)
        needs = ctx.needs_input_grad[5:]
        # Every term sees exactly W^T dY. Autograd sums repeated edges.
        dx = _input_grad(grad, w, ctx.logical, shape, params, True) if any(needs) else None
        dw = None
        if ctx.needs_input_grad[0]:
            dw = cuda_extension().packed_terms_dw_cuda(
                physical, grad, shape, tuple(w.shape[2:]), *params)
        return (dw, None, None, None, None, *(dx if need else None for need in needs))


def _auto_ordered(weight, geometry, terms):
    """Called only for eligible CUDA convolutions. Keep decisions off the host
    data path. The kernel selects its sparse loop from each warp's ballots.
    """
    (batch, channels, h, w), (stride, _, _, _), _ = geometry
    outputs = weight.size(0)
    return (terms == 3 and h == w == 32 and weight.size(2) == 3
            and stride == (2, 2) and batch >= 32 and channels % 32 == 0
            and outputs % 16 == 0 and batch * outputs >= 8192)


def sum_current(terms, conv, mode):
    if mode not in ("auto", "fused", "separate", "counted", "ordered"):
        raise ValueError("add_backend must be auto, fused, counted, ordered or separate")
    if conv.bias is not None:
        raise ValueError("packed term convolution requires a bias-free filter")
    if not isinstance(terms, (tuple, list)) or not terms:
        raise ValueError("expected a nonempty sequence of packed spikes")
    for x in terms:
        if not isinstance(x, PackedSpikes):
            raise TypeError("every term must be PackedSpikes")
        if x.shape != terms[0].shape or x.device != terms[0].device:
            raise ValueError("all terms must have matching shapes and devices")
    first = terms[0]
    _validate(first, conv.weight, None, 4)
    geometry = _geometry(first.shape, conv.weight, conv.stride, conv.padding,
                         conv.dilation, conv.groups)
    eligible = (mode != "separate" and _supports(conv.weight, geometry, len(terms))
                and use_cuda(conv.weight, conv.backend)
                and hasattr(cuda_extension(), "packed_terms_cuda")
                and hasattr(cuda_extension(), "packed_terms_dw_cuda"))
    if mode == "ordered" and len(terms) > 1 and (
            not eligible or not hasattr(cuda_extension(), "packed_ordered_cuda")):
        raise RuntimeError("unsupported ordered packed ADD geometry or missing CUDA kernels")
    if mode == "counted" and len(terms) > 1 and (
            not eligible or not hasattr(cuda_extension(), "packed_counted_cuda")):
        raise RuntimeError("unsupported counted packed ADD geometry or missing CUDA kernels")
    if eligible:
        if (mode == "auto" and _auto_ordered(conv.weight, geometry, len(terms))
                and hasattr(cuda_extension(), "packed_ordered_cuda")):
            mode = "ordered"
        physical = tuple(x._data for x in terms)
        route = mode if mode in ("counted", "ordered") else True
        # Preserve the exact choice across activation replay, even if the
        # caller changes the schedule in between forward and backward.
        edges = ((terms.gradient,) if isinstance(terms, _ProjectionTerms)
                 else tuple(x._carrier for x in terms))
        stats = _policy(conv.weight, geometry, len(terms))
        if stats is not None and (conv.weight.size(2) == 3 or mode == "ordered"
                                  or isinstance(terms, _TileTerms)):
            pair = None
            if isinstance(terms, _TileTerms):
                edges, pair = terms.edges, terms.pair
            return _TensorConv.apply(conv.weight, None, physical, first.shape,
                                     geometry, stats, pair, *edges), route
        return _Terms.apply(conv.weight, physical, first.shape, geometry, mode, *edges), route
    if mode == "fused" and len(terms) > 1:
        raise RuntimeError("unsupported packed ADD fusion geometry or missing CUDA kernels")
    y = conv(first)
    for x in terms[1:]:
        y = y + conv(x)
    return y, False


def packed_terms_conv2d(terms, conv, *, add_backend="auto"):
    """Convolve an exact additive shortcut. Output is one numeric current.

    The terms have equal logical shapes. The supplied PackedConv2d is bias-free.
    'auto' uses ordered CUDA for large three-stream 32x32 stride-two
    3x3 kernels. Unsupported shapes and CPU retain per-term gating.
    'ordered' changes the CUDA tile but retains the addition order of 'fused'.
    'counted' requires CUDA for multiple streams. It combines coincident
    bits before the FP32 update, so its rounding can differ from 'fused'.
    """
    return sum_current(terms, conv, add_backend)[0]
