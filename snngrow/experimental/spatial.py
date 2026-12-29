# SPDX-License-Identifier: Apache-2.0
"""Adaptive spatial readouts and multi-input Boolean residuals."""
import math
import operator
from functools import reduce

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, trace_edge
from .linear import _as_packed
from .multiply import _reference as _gate
from .packed import PackedSpikes


def _native(x, backend, pool):
    if backend not in ("auto", "reference", "cuda"):
        raise ValueError("expected backend='auto', 'reference' or 'cuda'")
    ext = cuda_extension() if x.is_cuda and backend != "reference" else None
    available = (hasattr(ext, "packed_adaptive_pool2d_cuda") and
                 hasattr(ext, "packed_adaptive_pool2d_dx_cuda") if pool else
                 hasattr(ext, "packed_logic_cuda") and hasattr(ext, "packed_logic_dx_cuda"))
    if backend == "cuda" and not available:
        raise RuntimeError("expected CUDA spikes and the updated packed spatial extension")
    return available


def _size(value, spatial):
    pair = value if isinstance(value, (tuple, list)) else (value, value)
    if value is None or len(pair) != 2:
        raise ValueError("output_size must be an integer or a pair of optional integers")
    size = tuple(d if s is None else operator.index(s) for s, d in zip(pair, spatial))
    if min(size) < 1:
        raise ValueError("expected positive output dimensions")
    return size


def _reference(data, shape, size, maximum, dtype, grad=None):
    """Walk bounded sets of output windows and their row-major tap positions."""
    planes, h, w = shape
    oh, ow = size
    n = planes * oh * ow
    if grad is not None:
        grad = grad.reshape(-1)
        result = grad.new_zeros(planes * h * w)
        device = grad.device
    else:
        device = data.device
        result = data.new_empty((n + 7) // 8) if maximum else data.new_empty(n, dtype=dtype)
    # Each adaptive interval is at most ceil(input/output)+1 pixels long.
    max_area = min(h, (h + oh - 1) // oh + 1) * min(w, (w + ow - 1) // ow + 1)
    chunk = max(8, 4096 // max_area // 8 * 8)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        i = torch.arange(start, end, device=device)
        y, x = i // ow % oh, i % ow
        y0, x0 = y * h // oh, x * w // ow
        height = ((y + 1) * h + oh - 1) // oh - y0
        width = ((x + 1) * w + ow - 1) // ow - x0
        area = height * width
        first = i // (oh * ow) * (h * w) + y0 * w + x0
        count = torch.zeros_like(i)
        winner = first
        for offset in range(0, max_area, 512):
            tap = torch.arange(offset, min(offset + 512, max_area), device=device)
            valid = tap < area[:, None]
            address = first[:, None] + tap // width[:, None] * w + tap % width[:, None]
            address = torch.where(valid, address, 0)
            if grad is not None and not maximum:
                share = (grad[start:end] / area)[:, None]
                result.scatter_add_(0, address.flatten(), torch.where(valid, share, 0.).flatten())
                continue
            fired = valid & ((data[address // 8] >> (address % 8).to(torch.uint8)) & 1).bool()
            if grad is not None:
                hit = torch.where(fired, address, planes * h * w).amin(1)
                winner = torch.where((count == 0) & (hit < planes * h * w), hit, winner)
            count += fired.sum(1)
        if grad is not None:
            if maximum:
                result.scatter_add_(0, winner, grad[start:end])
        elif maximum:
            bits = data.new_zeros(((end - start + 7) // 8) * 8)
            bits[:end - start] = count != 0
            shifts = torch.arange(8, dtype=torch.uint8, device=device)
            result[start // 8:(end + 7) // 8] = (bits.view(-1, 8) << shifts).sum(1)
        else:
            result[start:end] = count.to(dtype) / area
    return result


@trace_edge
class _Adaptive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, data, logical, size, maximum, native, tracing):
        shape = (math.prod(logical[:-2]), *logical[-2:])
        dtype = torch.float32 if edge is None else edge.dtype
        ctx.save_for_backward(data if maximum else None)
        ctx.params = logical, shape, size, native, tracing
        if native:
            ops = torch.ops.snngrow if tracing else cuda_extension()
            out = ops.packed_adaptive_pool2d_cuda(data, shape, size, maximum, dtype == torch.float64)
        else:
            out = _reference(data, shape, size, maximum, dtype)
        target = (*logical[:-2], *size)
        if maximum:
            return out, data.new_empty((), dtype=dtype).expand(target)
        return out.view(target)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        data, = ctx.saved_tensors
        logical, shape, size, native, tracing = ctx.params
        grad = grads[-1]
        if native:
            ops = torch.ops.snngrow if tracing else cuda_extension()
            dx = ops.packed_adaptive_pool2d_dx_cuda(data, grad.reshape(shape[0], *size), shape, size)
        else:
            dx = _reference(data, shape, size, data is not None, grad.dtype, grad)
        return dx.view(logical), None, None, None, None, None, None


def _adaptive(spikes, output_size, maximum, backend):
    x, edge = _as_packed(spikes)
    if len(x.shape) < 3 or min(x.shape[-3:]) <= 0:
        raise ValueError("expected [..., C, H, W] with positive C, H, W")
    size = _size(output_size, x.shape[-2:])
    native = _native(x._data, backend, True)
    tracing = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    result = _Adaptive.apply(edge, x._data, x.shape, size, maximum, native, tracing)
    if not maximum:
        return result
    bits, carrier = result
    needs_edge = torch.is_grad_enabled() and edge is not None and edge.requires_grad
    return PackedSpikes._owned(bits, (*x.shape[:-2], *size), carrier if needs_edge else None)


def packed_adaptive_avg_pool2d(spikes, output_size, *, backend="auto"):
    """Floating-point firing fractions on an adaptive grid. None keeps an axis."""
    return _adaptive(spikes, output_size, False, backend)


def packed_adaptive_max_pool2d(spikes, output_size, return_indices=False, *, backend="auto"):
    """Packed adaptive maxima with first row-major winner gradients, including ties."""
    if return_indices:
        raise NotImplementedError("packed adaptive max pooling does not export indices")
    return _adaptive(spikes, output_size, True, backend)


class PackedAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    def __init__(self, output_size, *, backend="auto"):
        super().__init__(output_size)
        self.backend = backend

    def forward(self, input):
        return packed_adaptive_avg_pool2d(input, self.output_size, backend=self.backend)


class PackedAdaptiveMaxPool2d(nn.AdaptiveMaxPool2d):
    def __init__(self, output_size, return_indices=False, *, backend="auto"):
        super().__init__(output_size, return_indices)
        self.backend = backend

    def forward(self, input):
        return packed_adaptive_max_pool2d(input, self.output_size, self.return_indices,
                                         backend=self.backend)


_MODES = {"AND": 0, "OR": 1, "XOR": 2}
_OPS = (operator.and_, operator.or_, operator.xor)


@trace_edge
class _LogicEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, mode, shape, dtype, native, tracing, *edges):
        ctx.save_for_backward(*data)
        ctx.params = mode, shape, native, tracing
        return data[0].new_empty((), dtype=dtype).expand(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        data = ctx.saved_tensors
        mode, shape, native, tracing = ctx.params
        needed = [i for i, need in enumerate(ctx.needs_input_grad[6:]) if need]
        result = [None] * len(data)
        if native:
            ops = torch.ops.snngrow if tracing else cuda_extension()
            rows = ops.packed_logic_dx_cuda(data, grad, mode, needed)
            for j, i in enumerate(needed):
                result[i] = rows[j].view(shape)
        else:
            for i in needed:
                others = reduce(_OPS[mode], data[:i] + data[i+1:])
                gate = _gate(~others if mode == 1 else others, shape, grad)
                result[i] = grad - gate - gate if mode == 2 else gate
        return (None,) * 6 + tuple(result)


def _logic(terms, mode, backend):
    inputs = [_as_packed(x) for x in terms]
    first = inputs[0][0]
    if any(x.device != first.device or x.shape != first.shape for x, _ in inputs):
        raise ValueError("residual inputs must share shape and device")
    data = tuple(x._data for x, _ in inputs)
    native = _native(data[0], backend, False)
    bits = (cuda_extension().packed_logic_cuda(data, first.numel, mode)
            if native else reduce(_OPS[mode], data))
    edges = tuple(edge for _, edge in inputs)
    carrier = None
    if torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in edges):
        fp64 = any(x is not None and x.dtype == torch.float64 for x in edges)
        dtype = torch.float64 if fp64 else torch.float32
        tracing = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        carrier = _LogicEdge.apply(data, mode, first.shape, dtype, native, tracing, *edges)
    return PackedSpikes._owned(bits, first.shape, carrier)


def packed_residual_many(terms, mode="AND", *, backend="auto"):
    """Combine two or more equal-shaped spike streams into one packed result.

    AND differentiates the product, OR the complement of the product of
    complements, and XOR uses (1 - product(1 - 2*x)) / 2. The latter sends
    a negative gradient when an odd number of the other inputs fired.
    """
    if mode not in _MODES:
        raise ValueError("expected AND, OR or XOR")
    if not isinstance(terms, (tuple, list)) or len(terms) < 2:
        raise ValueError("expected at least two packed residual inputs")
    while len(terms) > 8:
        terms = [_logic(terms[i:i+8], _MODES[mode], backend) if len(terms) - i > 1 else terms[i]
                 for i in range(0, len(terms), 8)]
    return _logic(terms, _MODES[mode], backend)


class PackedResidualMany(nn.Module):
    def __init__(self, mode="AND", *, backend="auto"):
        super().__init__()
        self.mode, self.backend = mode, backend

    def forward(self, terms):
        return packed_residual_many(terms, self.mode, backend=self.backend)
