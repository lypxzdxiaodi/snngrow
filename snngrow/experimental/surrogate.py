# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import use_cuda, cuda_extension, trace_edge
from .packed import PackedSpikes


@trace_edge
class _SigmoidEdge(torch.autograd.Function):
    """Logical shape for dL/dspike, backed by a single scalar and never read.

    The voltage is saved for the derivative. Forward values live exclusively
    in PackedSpikes._data, independently of this private autograd edge.
    """
    @staticmethod
    def forward(ctx, voltage, alpha):
        ctx.save_for_backward(voltage)
        ctx.alpha = alpha
        return voltage.new_empty(()).expand_as(voltage)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        voltage, = ctx.saved_tensors
        s = (voltage * ctx.alpha).sigmoid()
        return grad * (1 - s) * s * ctx.alpha, None


def packed_sigmoid(voltage, alpha=4.0, *, backend="auto"):
    """Fire at voltage >= 0. Use the sigmoid surrogate only in backward."""
    if not isinstance(voltage, torch.Tensor) or voltage.layout != torch.strided or (
            voltage.dtype not in (torch.float32, torch.float64)):
        raise TypeError("voltage must be a strided float32 or float64 tensor")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    if use_cuda(voltage, backend):
        data = cuda_extension().threshold_pack_cuda(voltage)
        spikes = PackedSpikes._owned(data, tuple(voltage.shape))
    else:
        spikes = PackedSpikes.from_bool(voltage >= 0)
    if torch.is_grad_enabled() and voltage.requires_grad:
        spikes._carrier = _SigmoidEdge.apply(voltage, alpha)
    return spikes


class PackedSigmoid(nn.Module):
    """Packed counterpart of the hard forward and Sigmoid surrogate gradient."""
    def __init__(self, alpha=4.0, *, backend="auto"):
        super().__init__()
        self.alpha = alpha
        self.backend = backend

    def forward(self, voltage):
        return packed_sigmoid(voltage, self.alpha, backend=self.backend)
