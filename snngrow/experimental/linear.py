# SPDX-License-Identifier: Apache-2.0
"""Correctness reference, NOT an accelerated CUDA implementation.

Forward and weight backward consume packed bits through conditional addition.
Input gradients remain floating point. The optional legacy SpikeTensor bridge
preserves its surrogate-gradient edge but does not make that wrapper 1-bit.
"""
from functools import reduce
import operator

import torch
from torch.autograd.function import once_differentiable

from .packed import PackedSpikes


def _column(data, row_starts, k):
    indices = row_starts + k
    return ((data[indices // 8] >> (indices % 8).to(torch.uint8)) & 1).bool()


def _validate(spikes, weight, bias):
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (
            torch.float32, torch.float64):
        raise TypeError("reference weights must be float32 or float64")
    if weight.layout != torch.strided or weight.ndim != 2:
        raise ValueError("weight must be a strided [out_features, in_features] tensor")
    if not spikes.shape or spikes.shape[-1] != weight.shape[1]:
        raise ValueError("spikes must have shape [..., in_features]")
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
    def forward(ctx, carrier, data, weight, bias, shape):
        rows = reduce(operator.mul, shape[:-1], 1)
        n, k_size = weight.shape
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
            grad_carrier = (grad @ weight).reshape(shape)
        if ctx.needs_input_grad[2]:
            grad_weight = torch.zeros_like(weight)
            starts = torch.arange(rows, device=data.device) * k_size
            zero = grad.new_zeros(())
            for k in range(k_size):
                gate = _column(data, starts, k)[:, None]
                grad_weight[:, k] = torch.where(gate, grad, zero).sum(0)
        if ctx.needs_input_grad[3]:
            grad_bias = grad.sum(0)
        return grad_carrier, None, grad_weight, grad_bias, None


def linear_reference(spikes, weight, bias=None):
    """Packed/bool/legacy SpikeTensor input -> floating-point synaptic current.

    Supports arbitrary leading batch/time dimensions and first-order gradients.
    PackedSpikes and bool inputs have weight/bias gradients, not spike gradients.
    Existing SpikeTensor inputs preserve the upstream surrogate gradient path.
    Numeric inputs are rejected, never silently thresholded or cast to bool.
    Intended for finite weights/gradients; IEEE 0*NaN/Inf dense-GEMM semantics
    are not promised. No AMP, torch.compile, vmap or double-backward guarantee.
    """
    carrier = None
    if not isinstance(spikes, PackedSpikes):
        from snngrow.base import SpikeTensor
        if isinstance(spikes, SpikeTensor):
            carrier = spikes
            spikes = PackedSpikes.from_bool(spikes.elem)
        else:
            spikes = PackedSpikes.from_bool(spikes)
    _validate(spikes, weight, bias)
    return _PackedLinear.apply(carrier, spikes._data, weight, bias, spikes.shape)
