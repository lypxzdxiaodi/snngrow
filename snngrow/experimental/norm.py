# SPDX-License-Identifier: Apache-2.0
"""Batch normalization of binary NCHW activations, producing real currents."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .linear import _as_packed


def _bits(data, shape):
    # Only the reference path materializes a bool mask. No float spike copy.
    shifts = torch.arange(8, dtype=torch.uint8, device=data.device)
    mask = ((data[:, None] >> shifts) & 1).bool()
    return mask.flatten()[:math.prod(shape)].view(shape)


def _channel(x):
    return x.view(1, -1, 1, 1)


def _reference(data, shape, running_mean, running_var, weight, bias, training, eps, dtype):
    fired = _bits(data, shape)
    samples = shape[0] * shape[2] * shape[3]
    if not samples:
        zero = torch.zeros(shape[1], device=data.device, dtype=dtype)
        return zero.new_empty(shape), zero, zero, zero
    if training:
        count = fired.sum((0, 2, 3))
        p = count.double() / samples
        centered_sum = p * (samples - count)
        variance = centered_sum / samples
        inv = torch.where(variance + eps == 0, 0., (variance + eps).rsqrt())
        mean, inv = p.to(dtype), inv.to(dtype)
        unbiased = (centered_sum / (samples - 1)).to(dtype)
    else:
        mean, inv = running_mean.clone(), (running_var + eps).rsqrt()
        unbiased = None
    scale = inv if weight is None else inv * weight
    offset = 0 if bias is None else bias
    low, high = -mean * scale + offset, (1 - mean) * scale + offset
    return torch.where(fired, _channel(high), _channel(low)), mean, inv, unbiased


def _reference_grad(data, grad, mean, inv, weight, training, need_input):
    fired = _bits(data, grad.shape)
    pos = torch.where(fired, grad, 0.).sum((0, 2, 3), dtype=torch.float64)
    neg = torch.where(fired, 0., grad).sum((0, 2, 3), dtype=torch.float64)
    db = (pos + neg).to(grad.dtype)
    dw = (((1 - mean) * pos - mean * neg) * inv).to(grad.dtype)
    dx = None
    if need_input:
        samples = grad.numel() // mean.numel()
        if training and samples:
            projection = dw * inv
            low = (db - mean * projection) / samples
            high = (db + (1 - mean) * projection) / samples
            grad = grad - torch.where(fired, _channel(high), _channel(low))
        dx = grad * _channel(inv if weight is None else inv * weight)
    return dx, dw, db


class _BatchNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, data, weight, bias, running_mean, running_var,
                logical, training, momentum, eps, dtype, cuda):
        shape = (math.prod(logical[:-3]), *logical[-3:])
        args = (data, shape, running_mean, running_var, weight, bias, training, eps)
        if cuda:
            y, mean, inv, unbiased = cuda_extension().packed_batch_norm2d_cuda(*args)
        else:
            y, mean, inv, unbiased = _reference(*args, dtype)
        if training and running_mean is not None and y.numel():
            running_mean.lerp_(mean, momentum)
            running_var.lerp_(unbiased, momentum)
        ctx.save_for_backward(data, mean, inv, weight)
        ctx.info = logical, shape, training, cuda
        return y.reshape(logical)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        data, mean, inv, weight = ctx.saved_tensors
        logical, shape, training, cuda = ctx.info
        need_input = ctx.needs_input_grad[0]
        args = (data, grad.reshape(shape), mean, inv, weight, training, need_input)
        if cuda:
            dx, dw, db = cuda_extension().packed_batch_norm2d_backward_cuda(*args)
        else:
            dx, dw, db = _reference_grad(*args)
        return (dx.reshape(logical) if need_input else None, None,
                dw if ctx.needs_input_grad[2] else None,
                db if ctx.needs_input_grad[3] else None,
                None, None, None, None, None, None, None, None)


def packed_batch_norm2d(spikes, running_mean=None, running_var=None, weight=None, bias=None,
                        training=False, momentum=0.1, eps=1e-5, *, backend="auto"):
    """Normalize [N,C,H,W] or [T,N,C,H,W] spikes over all non-channel axes.

    Returns floating currents. The argument order follows F.batch_norm.
    Training uses the population variance for normalization and updates the
    optional running buffers with the unbiased sample variance.
    """
    packed, edge = _as_packed(spikes)
    shape = packed.shape
    if len(shape) not in (4, 5) or min(shape[-3:]) <= 0:
        raise ValueError("expected [N,C,H,W] or [T,N,C,H,W] with positive C,H,W")
    channels = shape[-3]
    if training and packed.numel // channels == 1:
        raise ValueError("expected more than one value per channel when training")
    if (running_mean is None) != (running_var is None) or (not training and running_mean is None):
        raise ValueError("supply both running statistics for evaluation")
    if backend not in ("auto", "cuda", "reference"):
        raise ValueError("backend must be 'auto', 'cuda' or 'reference'")
    eps, momentum = float(eps), float(momentum)
    if not math.isfinite(eps) or eps < 0 or not math.isfinite(momentum):
        raise ValueError("expected non-negative finite eps and finite momentum")
    dtype = None
    for value in (weight, bias, running_mean, running_var):
        if value is None:
            continue
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided or
                value.dtype not in (torch.float32, torch.float64)):
            raise TypeError("batch norm parameters must be strided float32 or float64 tensors")
        if tuple(value.shape) != (channels,) or value.device != packed.device:
            raise ValueError("expected [C] tensors on the spike device")
        if dtype is not None and value.dtype != dtype:
            raise TypeError("batch norm parameters and buffers must have the same dtype")
        dtype = value.dtype
    if running_mean is not None and (running_mean.requires_grad or running_var.requires_grad):
        raise ValueError("running statistics cannot require gradients")
    if dtype is None:
        dtype = edge.dtype if edge is not None else torch.float32
    ext = cuda_extension() if backend != "reference" and packed.device.type == "cuda" else None
    cuda = (dtype == torch.float32 and hasattr(ext, "packed_batch_norm2d_cuda")
            and hasattr(ext, "packed_batch_norm2d_backward_cuda"))
    if backend == "cuda" and not cuda:
        raise RuntimeError("backend='cuda' requires CUDA float32 and the batch norm extension")
    return _BatchNorm.apply(edge, packed._data, weight, bias, running_mean, running_var,
                            shape, training, momentum, eps, dtype, cuda)


class PackedBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d-compatible state, packed spikes in and real currents out.

    Five-dimensional input combines T and N for a single statistics update.
    Call the module once per step for independent per-step normalization.
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                 track_running_stats=True, device=None, dtype=None, *, backend="auto"):
        super().__init__(num_features, eps, momentum, affine, track_running_stats,
                         device=device, dtype=dtype)
        self.backend = backend

    def forward(self, input):
        shape = getattr(input, "shape", ())
        if len(shape) not in (4, 5) or shape[-3] != self.num_features:
            raise ValueError("expected [N,C,H,W] or [T,N,C,H,W] with C=num_features")
        factor = self.momentum if self.momentum is not None else 0.
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1. / float(self.num_batches_tracked)
        use_batch = self.training or self.running_mean is None
        track = self.track_running_stats or not self.training
        return packed_batch_norm2d(
            input, self.running_mean if track else None, self.running_var if track else None,
            self.weight, self.bias, use_batch, factor, self.eps, backend=self.backend)
