# SPDX-License-Identifier: Apache-2.0
"""Optional training VJP for numeric BN followed by a packed IF sequence."""

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .neurons import PackedIFCell
from .packed import PackedSpikes


def eligible(x, bn, cell):
    # Keep custom modules and hooks on their own forward/backward paths.
    if (not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous()
            or x.ndim != 5 or x.shape[0] != 4 or not 1 <= x.shape[1] <= 32
            or x.shape[3:] not in ((16, 16), (32, 32)) or x.numel() > 2**31 - 1
            or torch.is_autocast_enabled() or not torch.is_grad_enabled()
            or type(cell) is not PackedIFCell or cell.backend == "reference"
            or type(bn) is not nn.BatchNorm2d or not bn.training or not bn.affine
            or not bn.track_running_stats or bn.momentum is None
            or bn.num_batches_tracked is None or "forward" in vars(bn)
            or bn._forward_hooks or bn._forward_pre_hooks or bn._backward_hooks
            or getattr(bn, "_backward_pre_hooks", None)):
        return False
    if any(getattr(nn.modules.module, key, None) for key in (
            "_global_forward_hooks", "_global_forward_pre_hooks",
            "_global_backward_hooks", "_global_backward_pre_hooks")):
        return False
    return (all(t is not None and t.device == x.device and t.dtype == x.dtype
                and t.shape == (x.shape[2],) and t.is_contiguous()
                for t in (bn.weight, bn.bias, bn.running_mean, bn.running_var))
            and (x.requires_grad or bn.weight.requires_grad or bn.bias.requires_grad)
            and hasattr(torch.ops.aten, "_batch_norm_impl_index")
            and hasattr(torch.ops.aten, "_batch_norm_impl_index_backward")
            and hasattr(cuda_extension(), "if_bn_backward_cuda"))


class _FusedIFBN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, normalized, mean, inv, reserve, config):
        ctx.set_materialize_grads(False)
        threshold, reset, *_ = config
        bits, final, voltage, _ = cuda_extension().temporal_forward_cuda(
            normalized, None, None, None, None, False, threshold, reset, True, False)
        ctx.config = config
        ctx.save_for_backward(x, gamma, voltage, bits, mean, inv, reserve)
        return bits, x.new_empty(()).expand_as(x), final

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, ds, dv):
        x, gamma, voltage, bits, mean, inv, reserve = ctx.saved_tensors
        threshold, reset, alpha, detach, impl, eps = ctx.config
        ext = cuda_extension()
        if dv is None and ds is not None and ds.is_contiguous():
            grads = ext.if_bn_backward_cuda(
                x, voltage, bits, ds, mean, inv, gamma, threshold, reset, alpha, detach)
        else:
            # Final-state cotangents, pooled and broadcast gradients keep
            # the original temporal VJP. Use the actual forward's BN reserve.
            dy = ext.temporal_backward_cuda(
                voltage, None, None, None, None, ds, dv, False, threshold, reset,
                alpha, detach, True, False, False, False, False)[0]
            dx, dg, db = torch.ops.aten._batch_norm_impl_index_backward(
                impl, x.flatten(0, 1), dy.flatten(0, 1), gamma, torch.zeros_like(mean),
                torch.ones_like(inv), mean, inv, True, eps, [True, True, True], reserve)
            grads = dx.view_as(x), dg, db
        return (*(g if need else None for g, need in zip(grads, ctx.needs_input_grad)),
                None, None, None, None, None)


def apply_if_bn(x, bn, cell):
    # Invoke the same training BN once. Keep its save_mean/invstd rather
    # than introducing a second reduction that can flip a threshold.
    with torch.no_grad():
        z, mu, inv, reserve, impl = torch.ops.aten._batch_norm_impl_index(
            x.flatten(0, 1), bn.weight, bn.bias, bn.running_mean, bn.running_var,
            True, bn.momentum, bn.eps, torch.backends.cudnn.enabled)
        bn.num_batches_tracked.add_(1)
    config = cell.v_threshold, cell.v_reset, cell.alpha, cell.detach_reset, impl, bn.eps
    bits, edge, final = _FusedIFBN.apply(
        x, bn.weight, bn.bias, z.view_as(x), mu, inv, reserve, config)
    return PackedSpikes._owned(bits, tuple(x.shape), edge), final
