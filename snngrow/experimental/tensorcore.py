# SPDX-License-Identifier: Apache-2.0
"""Experimental packed MMA convolution for SM80+ CUDA autocast."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .amp import autocast_weight

_ACTIVE = ContextVar("snngrow_tensor_cores", default=None)


@contextmanager
def packed_tensor_cores():
    """Opt in for eligible CUDA AMP convolutions. Yields dispatch counters.

    Only the forward needs to be inside the context. Backward reuses the
    recorded precision and policy. The 3x3 path packs counts along channels,
    expands only register fragments and accumulates in FP32. It rounds dY
    to the AMP dtype, so use appropriate loss scaling and check finiteness.
    The numeric 3x3 dInput follows the native AMP convolution gradient.
    A 1x1 projection uses cuBLAS for dInput with FP32 accumulation.

    Use eager mode or CUDA Graph capture with memory_efficient=False.
    Unsupported shapes, FP32, CPU and torch.compile retain existing kernels.
    Counts record dispatch during execution/capture, not graph replays.
    """
    counts = dict(forward=0, dinput=0, dweight=0, cublas=0)
    token = _ACTIVE.set(counts)
    try:
        yield counts
    finally:
        _ACTIVE.reset(token)


def _check_replay(conv):
    # Refuse before updating running statistics. A backward replay outside
    # this context would otherwise reconstruct currents with another kernel.
    if (conv.weight.is_cuda and conv.backend != "reference" and torch.is_autocast_enabled()
            and _ACTIVE.get() is not None):
        raise RuntimeError("packed Tensor Cores require memory_efficient=False for training")


def _policy(weight, geometry, streams):
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return None
    stats = _ACTIVE.get()
    if stats is None or not torch.is_autocast_enabled() or streams > 3:
        return None
    (n, ci, h, w), (stride, pad, dilation, groups), spatial = geometry
    co, _, kh, kw = weight.shape
    if not (1 <= n <= 65535 and h == w and w in (8, 16, 32)
            and 64 <= ci <= 1024 and 64 <= co <= 1024 and ci % 64 == co % 64 == 0
            and groups == 1 and kh == kw and kh in (1, 3)
            and stride in ((1, 1), (2, 2)) and pad == (kh // 2,) * 2
            and dilation == (1, 1) and n * max(ci, co) * w * w <= 2147483647
            and torch.cuda.get_device_capability(weight.device)[0] >= 8):
        return None
    if not hasattr(cuda_extension(), "packed_tc_cuda"):
        raise RuntimeError("rebuild the CUDA extension for packed Tensor Core support")
    return stats


class _TensorConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, bias, data, logical, geometry, stats, *edges):
        ext = cuda_extension()
        shape, params, spatial = geometry
        w = autocast_weight(weight)
        ctx.point = w.size(2) == 1
        if ctx.point:
            if len(data) == 1:
                y = ext.packed_conv2d_amp_cuda(data[0], w, shape, *params)
            else:
                y = ext.packed_ordered_cuda(data, w, shape, *params)
        else:
            w = w.contiguous(memory_format=torch.channels_last)
            y = ext.packed_tc_cuda(data, w, shape, params[0][0], False)
            stats["forward"] += 1
        if bias is not None:
            y.add_(bias[None, :, None, None])
        ctx.save_for_backward(w, *data)
        ctx.geometry, ctx.logical, ctx.stats = geometry, logical, stats
        return y.reshape(*logical[:-3], w.size(0), *spatial)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        ext = cuda_extension()
        w, *data = ctx.saved_tensors
        shape, params, spatial = ctx.geometry
        stride = params[0][0]
        grad = grad.reshape(shape[0], w.size(0), *spatial)
        edges = ctx.needs_input_grad[6:]
        dx = dw = None
        if ctx.point:
            if any(edges):
                partial = ext.packed_tc_point_dx_cuda(grad.to(w.dtype), w)
                if stride == 2:
                    dx = partial.new_zeros(shape)
                    dx[:, :, ::2, ::2].copy_(partial)
                else:
                    dx = partial
                ctx.stats["cublas"] += 1
            if ctx.needs_input_grad[0]:
                if len(data) == 1:
                    dw = ext.packed_conv2d_dw_cuda(data[0], grad, shape, (1, 1), *params)
                else:
                    dw = ext.packed_terms_dw_cuda(data, grad, shape, (1, 1), *params)
        else:
            g = grad.to(w.dtype)
            if any(edges):
                with torch.autocast("cuda", enabled=False):
                    dx = torch.nn.grad.conv2d_input(shape, w, g, *params).float()
                ctx.stats["dinput"] += 1
            if ctx.needs_input_grad[0]:
                dw = ext.packed_tc_cuda(data, g, shape, stride, True)
                ctx.stats["dweight"] += 1
        db = grad.sum((0, 2, 3)) if ctx.needs_input_grad[1] else None
        if dx is not None:
            dx = dx.reshape(ctx.logical)
        return (dw, db, None, None, None, None, *(dx if need else None for need in edges))
