# SPDX-License-Identifier: Apache-2.0
"""Activation rematerialization for a packed Conv2d -> BN -> IF/PLIF block."""
from contextvars import ContextVar

import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, trace_edge
from .conv import _geometry
from .neurons import PackedPLIFCell
from .packed import PackedSpikes
from .temporal import _forward

# Used only while recording a compact training graph. Keep the unnormalized
# current for native BN, and regenerate voltages without repeating convolution.
_CACHE_CURRENT = ContextVar("snngrow_cache_current", default=None)


@trace_edge
class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, data, weight, bias, initial, w, gamma, beta,
                mean, invstd, scale, offset, geometry, config, dtype, training, tracing,
                identity, identity_edge, normalized, bn_config):
        ctx.set_materialize_grads(False)
        # The original Conv2d graph receives dCurrent in backward. Save
        # either the packed replay inputs or one numeric BN input. No
        # pre-reset voltage, slope or normalized map crosses the block.
        if geometry is None:
            data = (current,)
            stats = _CACHE_CURRENT.get()
            stats["current_cache_layers"] += 1
            stats["cached_current_bytes"] += current.nbytes
            stats["released_trajectory_bytes"] += current.nbytes * (1 if w is None else 2)
        recipe = mean, invstd, scale, offset
        ctx.geometry, ctx.config, ctx.dtype = geometry, config, dtype
        ctx.training, ctx.tracing = training, tracing
        ctx.bn_config = bn_config
        if bn_config:
            current = normalized
            scale = offset = None
        if identity is None:
            bits, last, _, _ = _forward(current, initial, w, scale, offset, config[:3],
                                        False, False, tracing)
        else:
            ext = torch.ops.snngrow if tracing else cuda_extension()
            bits, last, _, _ = ext.temporal_skip_forward_cuda(
                current, initial, w, scale, offset, *config[:3], False, False, identity)
        # Reuse the actual packed forward decisions in both the reset and
        # its VJP. The payload already exists, so this needs no new copy.
        fired = bits if bn_config and bn_config[3] is not None else None
        ctx.save_for_backward(weight, bias, initial, w, *recipe, identity,
                              gamma if bn_config else None, beta if bn_config else None,
                              fired, *data)
        return bits, current.new_empty(()).expand_as(current), last

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, ds, dv):
        (weight, bias, initial, w, mean, invstd, scale, offset,
         identity, gamma, beta, fired, *data) = ctx.saved_tensors
        ext = torch.ops.snngrow if ctx.tracing else cuda_extension()
        if ctx.geometry is None:
            current, = data
        else:
            shape, params, steps, fused_terms = ctx.geometry
            # Match the forward gate kernel and weight rounding, even when
            # backward is entered outside the original autocast context.
            op = ext.packed_conv2d_cuda if ctx.dtype == torch.float32 else ext.packed_conv2d_amp_cuda
            filt = weight.to(ctx.dtype)
            if fused_terms:
                # Preserve the forward reduction order, even if a schedule was
                # changed between this graph's forward and backward.
                if fused_terms == "ordered":
                    terms_op = ext.packed_ordered_cuda
                else:
                    terms_op = ext.packed_counted_cuda if fused_terms == "counted" else ext.packed_terms_cuda
                current = terms_op(data, filt, shape, *params)
            else:
                current = op(data[0], filt, shape, *params)
                for term in data[1:]:
                    current.add_(op(term, filt, shape, *params))
            if bias is not None:
                current.add_(bias[None, :, None, None])
            current = current.unflatten(0, (steps, shape[0] // steps))
        need = ctx.needs_input_grad
        if ctx.bn_config:
            # Recreate the native training expression. Produce and consume
            # the backend index and opaque reserve as a pair, using private
            # running buffers so replay cannot change any module state.
            eps, cudnn, track, impl = ctx.bn_config
            flat = current.flatten(0, 1)
            rm = flat.new_zeros(flat.size(1)) if track else None
            rv = flat.new_ones(flat.size(1)) if track else None
            if impl is not None:
                mu, inv, flags, reserve = mean, invstd, scale, offset
                dy, di, dw = ext.replay_stats_cuda(
                    current, initial, w, ds, dv, *ctx.config, identity,
                    [mu, inv, gamma, beta, flags, fired])
            else:
                norm, mu, inv, reserve, impl = torch.ops.aten._batch_norm_impl_index(
                    flat, gamma, beta, rm, rv, True, 0., eps, cudnn)
                norm = norm.reshape_as(current)
                if ctx.geometry is None and w is not None:
                    # PLIF's saved-activation path reduces dW in 256-thread
                    # tiles. The smaller replay tiles can change its low
                    # bits. Regenerate the trajectory in transient storage
                    # and use the original BPTT kernel and reduction tree.
                    args = norm, initial, w, None, None, *ctx.config[:3], True, True
                    if identity is None:
                        bits, last, voltage, slope = ext.temporal_forward_cuda(*args)
                    else:
                        bits, last, voltage, slope = ext.temporal_skip_forward_cuda(*args, identity)
                    del args, bits, last
                    dy, di, dw, _, _ = ext.temporal_backward_cuda(
                        voltage, slope, w, None, None, ds, dv, *ctx.config,
                        True, need[4], need[5], False, False)
                    del voltage, slope
                else:
                    dy, di, dw = ext.replay_normalized_cuda(
                        norm, initial, w, ds, dv, *ctx.config, identity)
                del norm
            if gamma is None:
                # Without an affine weight PyTorch uses native BN. Asking
                # for dgamma here would dereference an undefined tensor.
                dx, dgamma, db = torch.ops.aten.native_batch_norm_backward(
                    dy.flatten(0, 1), flat, None, rm, rv, mu, inv, True, eps,
                    [True, False, False])
            else:
                dx, dgamma, db = torch.ops.aten._batch_norm_impl_index_backward(
                    impl, flat, dy.flatten(0, 1), gamma, rm, rv, mu, inv, True, eps,
                    [True, True, beta is not None], reserve)
            dx = dx.reshape_as(current)
        else:
            args = current, initial, w, scale, offset, ds, dv, *ctx.config
            if identity is None:
                dy, di, dw, da, db = ext.replay_backward_cuda(*args)
            else:
                dy, di, dw, da, db = ext.replay_skip_backward_cuda(*args, identity)
            # Preserve dy when the shortcut needs it. Use a functional call
            # for AOTAutograd to avoid observable mutation during tracing.
            finish = (ext.packed_bn_grad_cuda if ctx.tracing or need[18]
                      else ext.packed_bn_grad_inplace_cuda)
            dx, dgamma = finish(dy, current, scale, mean, invstd, da, db, ctx.training)
        return (dx if need[0] else None, None, None, None, di if need[4] else None,
                dw if need[5] else None, dgamma if need[6] else None, db if need[7] else None,
                None, None, None, None, None, None, None, None, None, None,
                dy if need[18] else None, None, None)


def replay_block(x, current, block, state, stats, identity=None, fused_terms=False,
                 normalized=None, bn_impl=None, cache_current=False):
    conv, bn, cell = block.conv, block.bn, block.cell
    plif = isinstance(cell, PackedPLIFCell)
    w = cell.w if plif else None
    config = (cell.decay_input if plif else False, cell.v_threshold, cell.v_reset,
              cell.alpha, cell.detach_reset)
    terms = x if isinstance(x, tuple) else (x,)
    shape, params, _ = _geometry(terms[0].shape, conv.weight, conv.stride, conv.padding,
                                 conv.dilation, conv.groups)
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
    geometry = None if cache_current else (shape, params, terms[0].shape[0], fused_terms)
    bits, edge, last = _Replay.apply(
        current, tuple(t._data for t in terms), conv.weight, conv.bias, state, w,
        bn.weight, bn.bias, *stats, geometry,
        config, dtype, bn.training or bn.running_mean is None,
        hasattr(torch, "compiler") and torch.compiler.is_compiling(),
        None if identity is None else identity._data,
        None if identity is None else identity._carrier, normalized,
        (bn.eps, torch.backends.cudnn.enabled, bn.track_running_stats, bn_impl)
        if normalized is not None else None)
    return PackedSpikes._owned(bits, tuple(current.shape), edge if edge.requires_grad else None), last
