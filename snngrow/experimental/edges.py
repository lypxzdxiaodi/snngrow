# SPDX-License-Identifier: Apache-2.0
"""Packed residual edges and dropout, with explicit numeric readout."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, trace_edge
from .linear import _as_packed
from .multiply import packed_mul
from .packed import PackedSpikes


_MODES = {"AND": 0, "IAND": 1, "OR": 2}


def _cuda(spikes, backend):
    if backend not in ("auto", "reference", "cuda"):
        raise ValueError("unsupported edge backend")
    ext = cuda_extension() if spikes.device.type == "cuda" and backend != "reference" else None
    if backend == "cuda" and not hasattr(ext, "dropout_mask_cuda"):
        raise RuntimeError("packed edges require CUDA spikes and the updated extension")
    return ext if hasattr(ext, "dropout_mask_cuda") else None


def _pair(a, b):
    if a.shape != b.shape or a.device != b.device:
        raise ValueError("spike shapes and devices must match")


def _can_fuse(ext, *carriers):
    return (hasattr(ext, "edge_gate_cuda") and hasattr(ext, "edge_gate_backward_cuda")
            and hasattr(ext, "dropout_fused_cuda")
            and all(x is None or x.dtype == torch.float32 for x in carriers))


def _launch(a, b, mode, numeric, scale, p, save_mask):
    ext = cuda_extension()
    if b is None:
        return ext.dropout_fused_cuda(a._data, a.numel, p, numeric, save_mask)
    out = ext.edge_gate_cuda(a._data, b._data, a.numel, b.numel, mode, scale, numeric)
    return out, b._data


@trace_edge
class _FusedGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, data, other, shape, period, mode, numeric, scale, p, tracing):
        ctx.set_materialize_grads(False)
        need_left, need_right = ctx.needs_input_grad[:2]
        ext = torch.ops.snngrow if tracing else cuda_extension()
        count = math.prod(shape)
        if other is None:
            out, mask = ext.dropout_fused_cuda(data, count, p, numeric, need_left)
        else:
            out = ext.edge_gate_cuda(data, other, count, period, mode, scale, numeric)
            mask = other
        ctx.save_for_backward(data if need_right else None, mask if need_left else None)
        ctx.period, ctx.tracing = period, tracing
        ctx.mode, ctx.scale = mode, scale
        if numeric:
            return out.view(shape)
        # The only real-valued object at this boundary is a one-element
        # surrogate edge. The forward spikes themselves stay in uint8.
        edge = left if left is not None else right
        return out, edge.new_empty(()).expand(shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        a, b = ctx.saved_tensors
        ext = torch.ops.snngrow if ctx.tracing else cuda_extension()
        da, db = ext.edge_gate_backward_cuda(
            a, b, grads[-1], ctx.period, ctx.mode, ctx.scale)
        return da if b is not None else None, db if a is not None else None, *([None] * 9)


def _fused(left, right, a, b, mode, numeric, scale=1., p=0.):
    edge = None
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (left, right)):
        result = _FusedGate.apply(
            left, right, a._data, b._data if b is not None else None, a.shape,
            b.numel if b is not None else a.numel, _MODES[mode], numeric, scale, p,
            hasattr(torch, "compiler") and torch.compiler.is_compiling())
        if numeric:
            return result
        bits, edge = result
    else:
        bits, _ = _launch(a, b, _MODES[mode], numeric, scale, p, False)
        if numeric:
            return bits.view(a.shape)
    return PackedSpikes._owned(bits, a.shape, edge)


class _NumericAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, a, b, backend):
        ext = _cuda(a, backend)
        if ext and all(x is None or x.dtype == torch.float32 for x in (left, right)):
            return ext.residual_add_cuda(a._data, b._data, a.numel).view(a.shape)
        return packed_mul(a, 1., backend=backend) + packed_mul(b, 1., backend=backend)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return (grad if ctx.needs_input_grad[0] else None,
                grad if ctx.needs_input_grad[1] else None, None, None, None)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, a, b, op, backend):
        ctx.shape, ctx.op, ctx.backend = a.shape, op, backend
        ctx.save_for_backward(a._data if ctx.needs_input_grad[1] else None,
                              b._data if ctx.needs_input_grad[0] else None)
        # Only the graph edge has the logical shape. It shares one scalar.
        edge = left if left is not None else right
        if left is not None and right is not None and left.dtype != right.dtype:
            return left.new_empty((), dtype=torch.promote_types(left.dtype, right.dtype)).expand(a.shape)
        return edge.new_empty(()).expand(a.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b = ctx.saved_tensors

        def gate(data, negate):
            operand = PackedSpikes._owned(~data if negate else data, ctx.shape)
            return packed_mul(operand, grad, backend=ctx.backend)

        da = gate(b, ctx.op in ("OR", "IAND")) if b is not None else None
        db = gate(a, ctx.op == "OR") if a is not None else None
        if db is not None and ctx.op == "IAND":
            db = -db
        return da, db, None, None, None, None


def packed_residual(x, y, mode="ADD", *, readout=False, backend="auto"):
    """Equal-shape SEW residual. ADD returns real counts; other modes return bits.

    AND is x*y, IAND is x*(1-y), OR uses x+y-x*y for its surrogate
    derivative. With readout=True these gates return numeric 0/1 currents,
    equivalent to multiplying their packed output by 1. ADD always counts.
    """
    if mode not in ("ADD", "AND", "IAND", "OR"):
        raise ValueError("expected ADD, AND, IAND or OR")
    a, left = _as_packed(x)
    b, right = _as_packed(y)
    _pair(a, b)
    ext = _cuda(a, backend)
    if mode == "ADD":
        return _NumericAdd.apply(left, right, a, b, backend)
    if _can_fuse(ext, left, right):
        return _fused(left, right, a, b, mode, readout)
    bits = (a._data | b._data if mode == "OR" else
            a._data & (~b._data if mode == "IAND" else b._data))
    edge = None
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (left, right)):
        edge = _Gate.apply(left, right, a, b, mode, backend)
    out = PackedSpikes._owned(bits, a.shape, edge)
    return packed_mul(out, 1., backend=backend) if readout else out


class PackedResidual(nn.Module):
    def __init__(self, mode="ADD", *, readout=False, backend="auto"):
        super().__init__()
        self.mode, self.readout, self.backend = mode, readout, backend

    def forward(self, x, y):
        return packed_residual(x, y, self.mode, readout=self.readout, backend=self.backend)


def _draw(x, shape, p, ext):
    count = math.prod(shape)
    storage = x._data[:(count + 7) // 8]
    if p == 0 or p == 1:
        return PackedSpikes._owned(torch.zeros_like(storage), shape) if p else PackedSpikes(
            torch.full_like(storage, 255), shape)
    if ext:
        data = ext.dropout_mask_cuda(storage, count, p)
    else:
        data = torch.zeros_like(storage)
        # Keep the reference path's largest random temporary byte-sized.
        for bit in range(min(count, 8)):
            n = (count - bit + 7) // 8
            rnd = torch.empty(n, device=x.device, dtype=torch.uint8).bernoulli_(1 - p)
            data[:n] |= rnd << bit
    return PackedSpikes._owned(data, shape)


def _repeat_mask(mask, x):
    """Reference path for a time-locked mask. Repeat bits across byte seams."""
    if mask.shape == x.shape:
        return mask
    if mask.numel % 8 == 0:
        return PackedSpikes._owned(mask._data.repeat(x.shape[0]), x.shape)
    result = torch.zeros_like(x._data)
    starts = torch.arange(result.numel(), device=x.device) * 8
    for shift in range(8):
        index = (starts + shift) % mask.numel
        gate = (mask._data[index // 8] >> (index % 8).to(torch.uint8)) & 1
        result |= gate << shift
    if x.numel % 8:
        result[-1] &= (1 << (x.numel % 8)) - 1
    return PackedSpikes._owned(result, x.shape)


class PackedDropout(nn.Module):
    """Drop individual events. Default output stays binary, without rescaling.

    inverted=True returns a floating-point current with the same scaling as
    torch.nn.Dropout. With locked=True, call reset() between independent
    sequences. step_mode='s' takes one step per call. step_mode='m' accepts
    [T, ...] and reuses one [...] keep mask across T when locked. A supplied
    mask overrides sampling and may cover the full sequence or one step.
    """
    def __init__(self, p=.5, *, inverted=False, locked=False, step_mode="s", backend="auto"):
        super().__init__()
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        if step_mode not in ("s", "m"):
            raise ValueError("step_mode must be 's' or 'm'")
        self.p, self.inverted, self.locked = float(p), inverted, locked
        self.step_mode = step_mode
        self.backend = backend
        self.reset()

    def reset(self):
        self._mask = None

    def _apply(self, fn, *args, **kwargs):
        self.reset()
        return super()._apply(fn, *args, **kwargs)

    def train(self, mode=True):
        if mode != self.training:
            self.reset()
        return super().train(mode)

    def forward(self, spikes, *, mask=None):
        x, carrier = _as_packed(spikes)
        if carrier is not None and x._carrier is None:
            x = PackedSpikes._owned(x._data, x.shape, carrier)
        ext = _cuda(x, self.backend)
        if self.step_mode == "m" and not x.shape:
            raise ValueError("multi-step dropout needs a time axis")
        step_shape = x.shape[1:] if self.step_mode == "m" else x.shape
        if not self.training or self.p == 0:
            return packed_mul(x, 1., backend=self.backend) if self.inverted else x
        if mask is not None:
            if not isinstance(mask, PackedSpikes) or mask.requires_grad:
                raise TypeError("mask must be a detached PackedSpikes keep mask")
            if mask.shape not in (x.shape, step_shape) or mask.device != x.device:
                raise ValueError("mask must match a step or the full input on the same device")
        if x.numel == 0:
            return packed_mul(x, 1., backend=self.backend) if self.inverted else x
        fused = _can_fuse(ext, carrier)
        if self.p == 1:
            mask = _draw(x, step_shape, 1., ext)
        elif mask is None:
            if self.locked and self._mask is not None:
                mask = self._mask
                if mask.shape != step_shape or mask.device != x.device:
                    raise ValueError("locked mask no longer matches the input, call reset()")
            elif fused and not self.locked:
                # The native RNG writes output directly. Only backward needs
                # a persistent byte-packed keep mask.
                mask = None
            else:
                mask = _draw(x, step_shape if self.locked else x.shape, self.p, ext)
                if self.locked:
                    self._mask = mask
        if fused:
            scale = (0. if self.p == 1 else 1. / (1. - self.p)) if self.inverted else 1.
            return _fused(carrier, None, x, mask, "AND", self.inverted, scale, self.p)
        mask = _repeat_mask(mask, x)
        kept = packed_residual(x, mask, "AND", backend=self.backend)
        if self.inverted:
            return packed_mul(kept, 0. if self.p == 1 else 1. / (1. - self.p), backend=self.backend)
        return kept
