# SPDX-License-Identifier: Apache-2.0
"""Packed linear projection, with independent reference and CUDA backends.

Forward and weight backward consume packed bits through conditional addition.
Input gradients remain floating point. The optional legacy SpikeTensor bridge
preserves its surrogate-gradient edge but does not make that wrapper 1-bit.
"""
from functools import reduce
import operator

import torch
from torch.autograd.function import once_differentiable

from .packed import PackedSpikes
from ._backend import use_cuda, cuda_extension


def _as_packed(spikes):
    if isinstance(spikes, PackedSpikes):
        return spikes, spikes._carrier
    from snngrow.base import SpikeTensor
    if isinstance(spikes, SpikeTensor):
        return PackedSpikes.from_bool(spikes.elem), spikes
    return PackedSpikes.from_bool(spikes), None


def _column(data, row_starts, k):
    indices = row_starts + k
    return ((data[indices // 8] >> (indices % 8).to(torch.uint8)) & 1).bool()


def _validate(spikes, weight, bias, ndim):
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (
            torch.float32, torch.float64):
        raise TypeError("weights must be float32 or float64")
    if weight.layout != torch.strided or weight.ndim != ndim:
        raise ValueError(f"expected a strided {ndim}-D weight tensor")
    if spikes.device != weight.device:
        raise ValueError("spikes and weight must be on the same device")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a Tensor or None")
        if bias.layout != torch.strided or tuple(bias.shape) != (weight.shape[0],):
            raise ValueError("bias must have shape [out_features]")
        if bias.dtype != weight.dtype or bias.device != weight.device:
            raise ValueError("bias dtype and device must match weight")


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, carrier, data, weight, bias, shape, cuda):
        rows = reduce(operator.mul, shape[:-1], 1)
        n, k_size = weight.shape
        ctx.cuda = cuda
        if cuda:
            output = cuda_extension().packed_linear_cuda(data, weight, rows)
        else:
            starts = torch.arange(rows, device=data.device) * k_size
            output = weight.new_zeros((rows, n))
            zero = weight.new_zeros(())
            for k in range(k_size):
                gate = _column(data, starts, k)[:, None]
                output.add_(torch.where(gate, weight[:, k], zero))
        if bias is not None:
            output.add_(bias)
        ctx.save_for_backward(data, weight)
        ctx.shape = shape
        return output.reshape(shape[:-1] + (n,))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        data, weight = ctx.saved_tensors
        shape = ctx.shape
        rows = reduce(operator.mul, shape[:-1], 1)
        n, k_size = weight.shape
        grad = grad_output.reshape(rows, n)
        grad_carrier = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            dx = cuda_extension().packed_linear_dx_cuda(grad, weight) if ctx.cuda else grad @ weight
            grad_carrier = dx.reshape(shape)
        if ctx.needs_input_grad[2] and ctx.cuda:
            grad_weight = cuda_extension().packed_linear_dw_cuda(data, grad, k_size)
        elif ctx.needs_input_grad[2]:
            grad_weight = torch.zeros_like(weight)
            starts = torch.arange(rows, device=data.device) * k_size
            zero = grad.new_zeros(())
            for k in range(k_size):
                gate = _column(data, starts, k)[:, None]
                grad_weight[:, k] = torch.where(gate, grad, zero).sum(0)
        if ctx.needs_input_grad[3]:
            grad_bias = grad.sum(0)
        return grad_carrier, None, grad_weight, grad_bias, None, None


def packed_linear(spikes, weight, bias=None, *, backend="auto"):
    """Packed/bool/legacy SpikeTensor input -> floating-point synaptic current.

    Supports arbitrary leading batch/time dimensions and first-order gradients.
    packed_sigmoid and legacy SpikeTensor inputs preserve the surrogate gradient.
    Plain bool and imported bytes have no upstream gradient.
    Numeric inputs are rejected, never silently thresholded or cast to bool.
    Intended for finite weights/gradients; IEEE 0*NaN/Inf dense-GEMM semantics
    are not promised. No AMP, torch.compile, vmap or double-backward guarantee.
    """
    spikes, carrier = _as_packed(spikes)
    _validate(spikes, weight, bias, 2)
    if not spikes.shape or spikes.shape[-1] != weight.shape[1]:
        raise ValueError("spikes must have shape [..., in_features]")
    return _PackedLinear.apply(carrier, spikes._data, weight, bias, spikes.shape,
                               use_cuda(weight, backend))


def linear_reference(spikes, weight, bias=None):
    """Force the column-wise conditional-add implementation on any device."""
    return packed_linear(spikes, weight, bias, backend="reference")


class PackedLinear(torch.nn.Linear):
    """Same parameter shapes and state_dict keys as nn.Linear."""
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None,
                 *, backend="auto"):
        super().__init__(in_features, out_features, bias, device=device, dtype=dtype)
        self.backend = backend

    def forward(self, input):
        return packed_linear(input, self.weight, self.bias, backend=self.backend)
