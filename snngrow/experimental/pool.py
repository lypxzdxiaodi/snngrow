# SPDX-License-Identifier: Apache-2.0
"""Boolean maximum pooling with first-max gradients on packed spike payloads."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, trace_edge
from .conv import _pair
from .linear import _as_packed
from .packed import PackedSpikes


def _options(kernel_size, stride, padding, dilation, ceil_mode, return_indices, backend):
    if _pair(dilation, "dilation") != (1, 1) or ceil_mode or return_indices:
        raise NotImplementedError("packed pooling requires dilation=1, ceil_mode=False "
                                  "and return_indices=False")
    if backend not in ("auto", "cuda", "reference"):
        raise ValueError("backend must be 'auto', 'cuda' or 'reference'")
    kernel = _pair(kernel_size, "kernel_size")
    stride = kernel if stride is None else _pair(stride, "stride")
    padding = _pair(padding, "padding", 0)
    if any(2 * p > k for p, k in zip(padding, kernel)):
        raise ValueError("padding cannot exceed half the kernel size")
    return kernel, stride, padding


def _reference(data, shape, params, spatial, grad=None):
    """Read bits by tap in bounded chunks. Only backward computes winners."""
    n, c, h, w = shape
    oh, ow = spatial
    (kh, kw), (sy, sx), (py, px) = params
    total = n * c * oh * ow
    if grad is None:
        out = data.new_zeros((total + 7) // 8)
        shifts = torch.arange(8, device=data.device, dtype=torch.uint8)
    else:
        out = grad.new_zeros(n * c * h * w)
        grad = grad.reshape(-1)

    for start in range(0, total, 4096):
        end = min(start + 4096, total)
        i = torch.arange(start, end, device=data.device)
        base = (i // (oh * ow)) * (h * w)
        y0 = (i // ow % oh) * sy - py
        x0 = (i % ow) * sx - px
        active = torch.zeros_like(i, dtype=torch.bool)
        if grad is not None:
            # An all-zero window routes its gradient to the first valid pixel.
            winner = base + y0.clamp_min(0) * w + x0.clamp_min(0)
        for r in range(kh):
            y = y0 + r
            for s in range(kw):
                x = x0 + s
                valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                address = base + torch.where(valid, y * w + x, 0)
                bit = (data[address // 8] >> (address % 8).to(torch.uint8)) & 1
                fired = valid & bit.bool()
                if grad is not None:
                    winner = torch.where(fired & ~active, address, winner)
                active |= fired
        if grad is None:
            block = data.new_zeros(((end - start + 7) // 8) * 8)
            block[:end - start] = active
            out[start // 8:(end + 7) // 8] = (block.view(-1, 8) << shifts).sum(1)
        else:
            out.scatter_add_(0, winner, grad[start:end])
    return out if grad is None else out.view(shape)


@trace_edge
class _PoolEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, data, shape, params, spatial, cuda, tracing):
        ctx.save_for_backward(data)
        ctx.geometry = shape, params, spatial, cuda
        ctx.tracing = tracing
        ctx.logical = tuple(edge.shape)
        dummy = torch.empty((), dtype=edge.dtype, device=edge.device)
        return dummy.expand(*ctx.logical[:-2], *spatial)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        data, = ctx.saved_tensors
        shape, params, spatial, cuda = ctx.geometry
        if cuda:
            grad = grad.reshape(*shape[:2], *spatial)
            ext = torch.ops.snngrow if ctx.tracing else cuda_extension()
            dx = ext.packed_max_pool2d_dx_cuda(data, grad, shape, *params)
        else:
            dx = _reference(data, shape, params, spatial, grad)
        return dx.reshape(ctx.logical), None, None, None, None, None, None


def packed_max_pool2d(spikes, kernel_size, stride=None, padding=0, dilation=1,
                      ceil_mode=False, return_indices=False, *, backend="auto"):
    """Pool [..., C, H, W] spikes by window OR, returning PackedSpikes.

    Gradients follow the first valid maximum in row-major order, including
    all-zero windows. Padding is excluded. Dilation, ceil mode and exported
    indices are unsupported. Arbitrary leading batch/time axes are preserved.
    """
    params = _options(kernel_size, stride, padding, dilation, ceil_mode, return_indices, backend)
    spikes, edge = _as_packed(spikes)
    if len(spikes.shape) < 3 or min(spikes.shape[-3:]) <= 0:
        raise ValueError("expected [..., C, H, W] with positive C, H, W")
    shape = (math.prod(spikes.shape[:-3]), *spikes.shape[-3:])
    spatial = tuple((d + 2 * p - k) // s + 1 for d, k, s, p in zip(shape[-2:], *params))
    if min(spatial) <= 0:
        raise ValueError("pool window exceeds padded input")
    ext = cuda_extension() if backend != "reference" and spikes._data.is_cuda else None
    cuda = hasattr(ext, "packed_max_pool2d_cuda") and hasattr(ext, "packed_max_pool2d_dx_cuda")
    if backend == "cuda" and not cuda:
        raise RuntimeError("backend='cuda' requires CUDA spikes and the packed pooling extension")
    if cuda:
        data = ext.packed_max_pool2d_cuda(spikes._data, shape, *params)
    else:
        data = _reference(spikes._data, shape, params, spatial)
    carrier = None
    if torch.is_grad_enabled() and edge is not None and edge.requires_grad:
        tracing = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        carrier = _PoolEdge.apply(edge, spikes._data, shape, params, spatial, cuda, tracing)
    return PackedSpikes._owned(data, (*spikes.shape[:-2], *spatial), carrier)


class PackedMaxPool2d(nn.MaxPool2d):
    """nn.MaxPool2d parameter order, packed spike inputs and outputs."""
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1,
                 return_indices=False, ceil_mode=False, *, backend="auto"):
        _options(kernel_size, stride, padding, dilation, ceil_mode, return_indices, backend)
        super().__init__(kernel_size, stride, padding, dilation, return_indices, ceil_mode)
        self.backend = backend

    def forward(self, input):
        return packed_max_pool2d(input, self.kernel_size, self.stride, self.padding,
                                 self.dilation, self.ceil_mode, self.return_indices,
                                 backend=self.backend)
