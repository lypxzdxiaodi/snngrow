# SPDX-License-Identifier: Apache-2.0
"""Experimental packed MMA convolution for SM80+ CUDA autocast."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .amp import autocast_weight

_ACTIVE = ContextVar("snngrow_tensor_cores", default=None)


class _Counters(dict):
    def __init__(self, reuse_tiles, match_amp):
        super().__init__(forward=0, dinput=0, dweight=0, cublas=0)
        self.reuse_tiles = reuse_tiles
        self.match_amp = match_amp


def _match_amp():
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    stats = _ACTIVE.get()
    return stats is not None and stats.match_amp and torch.is_autocast_enabled()


@contextmanager
def packed_tensor_cores(*, reuse_tiles=False, match_amp=False):
    """Opt in for eligible CUDA AMP convolutions. Yields dispatch counters.

    Only the forward needs to be inside the context. Backward reuses the
    recorded precision and policy. The 3x3 path packs counts along channels,
    expands only register fragments and accumulates in FP32. It rounds dY
    to the AMP dtype, so use appropriate loss scaling and check finiteness.
    The numeric 3x3 dInput follows the native AMP convolution gradient.
    A 1x1 projection uses cuBLAS for dInput with FP32 accumulation.

    reuse_tiles=True shares packed channel counts between the main 3x3
    and shortcut 1x1 in stock SEW-ADD projection blocks. The shortcut
    uses MMA with a different summation order. match_amp=True rounds the
    current, torch BN and standard hard-reset IF trajectory as in native
    AMP. Neither option promises equivalence to cuDNN reduction order.

    Use eager mode or CUDA Graph capture with memory_efficient=False.
    Unsupported shapes, FP32, CPU and torch.compile retain existing kernels.
    Counts record dispatch during execution/capture, not graph replays.
    """
    if type(reuse_tiles) is not bool or type(match_amp) is not bool:
        raise TypeError("reuse_tiles and match_amp must be bool")
    counts = _Counters(reuse_tiles, match_amp)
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
    def forward(ctx, weight, bias, data, logical, geometry, stats, pair, *edges):
        ext = cuda_extension()
        shape, params, spatial = geometry
        w = autocast_weight(weight)
        ctx.point = w.size(2) == 1
        if not ctx.point:
            w = w.contiguous(memory_format=torch.channels_last)
        if pair is not None and (not ctx.point or pair):
            if ctx.point:
                tiles = pair.pop()
                stats["layout_reuses"] = stats.get("layout_reuses", 0) + 1
            else:
                tiles = ext.packed_tc_tiles_cuda(data, shape)
                pair.append(tiles)
                stats["forward"] += 1
            y = ext.packed_tc_from_tiles_cuda(tiles, w, params[0][0])
        elif ctx.point:
            if len(data) == 1:
                y = ext.packed_conv2d_amp_cuda(data[0], w, shape, *params)
            else:
                y = ext.packed_ordered_cuda(data, w, shape, *params)
        else:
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
        edges = ctx.needs_input_grad[7:]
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
        return (dw, db, None, None, None, None, None, *(dx if need else None for need in edges))
