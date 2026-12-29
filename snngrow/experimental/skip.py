# SPDX-License-Identifier: Apache-2.0
"""An identity shortcut adds 0/1 to a real current before thresholding."""
import torch
from ._backend import cuda_extension, use_cuda
from .linear import _as_packed


class _SkipAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, edge, data, native):
        if native:
            return cuda_extension().packed_skip_cuda(current, data)
        y = current.contiguous().clone().view(-1)
        for shift in range(min(y.numel(), 8)):
            dst = y[shift::8]
            dst.add_((data[:dst.numel()] >> shift) & 1)
        return y.view_as(current)

    @staticmethod
    def backward(ctx, grad):
        return (grad if ctx.needs_input_grad[0] else None,
                grad if ctx.needs_input_grad[1] else None, None, None)


def packed_skip_add(current, spikes, *, backend="auto"):
    """Add a packed identity directly to its matching numeric current."""
    x, edge = _as_packed(spikes)
    if (not isinstance(current, torch.Tensor) or current.dtype not in (torch.float32, torch.float64)
            or current.layout != torch.strided):
        raise TypeError("expected a floating-point strided current")
    if current.shape != x.shape or current.device != x.device:
        raise ValueError("identity and current must have matching shapes and devices")
    return _SkipAdd.apply(current, edge, x._data, use_cuda(current, backend))
