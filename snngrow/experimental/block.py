# SPDX-License-Identifier: Apache-2.0
"""Packed spatial filtering, joint T*N BatchNorm and recurrent IF/PLIF."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._backend import cuda_extension, use_cuda
from .conv import PackedConv2d
from .tensorcore import _ChannelSpikes, _channel_output, _check_replay, _match_amp
from . import _if_bn, _tc_if
from .linear import _as_packed
from .neurons import PackedIFCell, PackedPLIFCell
from .packed import PackedSpikes
from .temporal import packed_temporal
from .replay import _CACHE_CURRENT, replay_block
from .skip import packed_skip_add


def _coefficients(x, bn, *, replay=False):
    # Training needs a reduction before any threshold decisions can be made.
    # Keep stats differentiable. Only the running buffers use detached values.
    if bn.training or bn.running_mean is None:
        count = x.numel() // x.size(2)
        if count <= 1:
            raise ValueError("expected more than one value per channel in training")
        var, mean = torch.var_mean(x, dim=(0, 1, 3, 4), unbiased=False)
        if bn.training and bn.track_running_stats:
            with torch.no_grad():
                # Replay has its own BN VJP. Its forward needs no autograd
                # intermediates from the per-channel transform or updates.
                if (replay and x.is_cuda and x.dtype == torch.float32
                        and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
                        and bn.running_mean.is_contiguous() and bn.running_var.is_contiguous()
                        and not bn.running_mean.is_neg() and not bn.running_var.is_neg()
                        and hasattr(cuda_extension(), "packed_bn_coefficients_cuda")):
                    buffers = bn.running_mean, bn.running_var, bn.num_batches_tracked
                    values = cuda_extension().packed_bn_coefficients_cuda(
                        mean, var, bn.weight, bn.bias, *buffers, count, bn.eps, bn.momentum)
                    torch.autograd.graph.increment_version(buffers)
                    return mean, *values.unbind(0)
                bn.num_batches_tracked.add_(1)
                factor = (bn.num_batches_tracked.to(x.dtype).reciprocal()
                          if bn.momentum is None else bn.momentum)
                bn.running_mean.lerp_(mean.detach(), factor)
                bn.running_var.lerp_(var.detach() * (count / (count - 1)), factor)
    else:
        var, mean = bn.running_var, bn.running_mean
    invstd = torch.rsqrt(var + bn.eps)
    scale = invstd
    if bn.weight is not None:
        scale = scale * bn.weight
    offset = -mean * scale
    if bn.bias is not None:
        offset = offset + bn.bias
    return mean, invstd, scale, offset


class PackedConvBNNeuron(nn.Module):
    """Compose existing modules without copying their parameters.

    Input spikes have shape [T,N,C,H,W]. The convolution covers all T*N
    samples in parallel. BatchNorm operates on numeric synaptic currents
    across T,N,H,W. Its affine transform runs inside the recurrent kernel.
    Return packed spikes and the final [N,Cout,Hout,Wout] membrane voltage.
    For supported no-grad inference shapes, direct_eval() also fuses Conv2d.

    memory_efficient=True replays CUDA convolution and the voltage trajectory
    during backward. The extra computation avoids retaining sequence-sized
    currents, voltages and PLIF slopes. BN running statistics update only once.

    Under packed_tensor_cores(match_amp=True), a CUDA torch-BN block
    rounds currents before BN and uses native AMP IF (including the returned
    voltage). This requires default IF settings, no state, replay or fused
    backward. Fused BN, reference backends and CPU retain their usual paths.
    """
    def __init__(self, conv, bn, cell, *, memory_efficient=False, bn_mode="fused"):
        super().__init__()
        if not isinstance(conv, PackedConv2d) or not isinstance(bn, nn.BatchNorm2d):
            raise TypeError("expected PackedConv2d and numeric nn.BatchNorm2d")
        if bn.num_features != conv.out_channels:
            raise ValueError("BN channels must match convolution outputs")
        if not isinstance(cell, (PackedIFCell, PackedPLIFCell)):
            raise TypeError("expected PackedIFCell or PackedPLIFCell")
        if bn_mode not in ("fused", "torch", "stats"):
            raise ValueError("bn_mode must be 'fused', 'torch' or 'stats'")
        self.bn_mode = bn_mode
        self.fused_if_bn_backward = False
        self.conv, self.bn, self.cell = conv, bn, cell
        self.memory_efficient = memory_efficient

    def forward(self, spikes, state=None):
        if isinstance(spikes, _ChannelSpikes):
            return self._torch_bn(spikes, state)
        x, edge = _as_packed(spikes)
        if len(x.shape) != 5 or min(x.shape) <= 0:
            raise ValueError("expected nonempty [T,N,C,H,W]")
        if self.bn_mode in ("torch", "stats"):
            return self._torch_bn(PackedSpikes._owned(x._data, x.shape, edge), state)
        current = self.conv(PackedSpikes._owned(x._data, x.shape, edge))
        return self._finish(x, current, state)

    def _torch_bn(self, x, state=None, identity=None):
        """Match nn.BatchNorm2d rounding near a spike threshold in eager mode.

        Replay from the original packed edges. Capture the convolution policy
        before forward so a subsequent schedule change cannot affect backward.
        """
        from .terms import sum_current

        bn, training = self.bn, self.bn.training
        add = getattr(self, "add_backend", "auto")

        tracing = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if training and self.memory_efficient and torch.is_grad_enabled() and not tracing:
            _check_replay(self.conv)
        # Keep an overridden BN.forward on its original autograd path.
        cache = (not self.memory_efficient and not tracing and type(bn) is nn.BatchNorm2d
                 and _CACHE_CURRENT.get() is not None)
        match_amp = (not tracing and _match_amp() and self.conv.weight.is_cuda
                     and self.conv.backend != "reference" and self.cell.backend != "reference")
        if match_amp:
            _tc_if.check(self, state, identity, cache)
        if (training and (self.memory_efficient or cache) and torch.is_grad_enabled()
                and use_cuda(self.conv.weight, self.conv.backend) and self.cell.backend != "reference"
                and hasattr(cuda_extension(), "replay_normalized_cuda")
                and hasattr(torch.ops.aten, "_batch_norm_impl_index")
                and hasattr(torch.ops.aten, "_batch_norm_impl_index_backward")):
            if isinstance(x, tuple):
                current, fused = sum_current(x, self.conv, add)
            else:
                current, fused = self.conv(x), False
            with torch.no_grad():
                # Preserve the original training reduction and backend reserve.
                # Only a T*N*C*H*W / 8 byte selector is needed to distinguish
                # centered and folded arithmetic during the backward replay.
                if (not cache and self.bn_mode == "stats" and bn.track_running_stats
                        and bn.momentum is not None and bn.affine
                        and bn.weight is not None and bn.bias is not None
                        and current.is_contiguous() and current.numel()
                        and current.numel() // current.shape[2] > 1
                        and not tracing and hasattr(cuda_extension(), "bn_rounding_cuda")):
                    flat = current.flatten(0, 1)
                    normalized, mean, inv, reserve, impl = torch.ops.aten._batch_norm_impl_index(
                        flat, bn.weight, bn.bias, bn.running_mean, bn.running_var,
                        True, bn.momentum, bn.eps, torch.backends.cudnn.enabled)
                    bn.num_batches_tracked.add_(1)
                    normalized = normalized.view_as(current)
                    flags = cuda_extension().bn_rounding_cuda(
                        current, normalized, mean, inv, bn.weight, bn.bias)
                    recipe = (mean, inv, flags, reserve)
                else:
                    recipe, impl = (None,) * 4, None
                    normalized = bn(current.flatten(0, 1)).reshape_as(current)
            return replay_block(x, current, self, state, recipe, identity, fused, normalized, impl,
                                cache_current=cache)

        class Replay:
            active = False

            def __enter__(self):
                self.active = True

            def __exit__(self, *exc):
                self.active = False

        replay = Replay()

        def run():
            current = sum_current(x, self.conv, add)[0] if isinstance(x, tuple) else self.conv(x)
            if (self.fused_if_bn_backward and not tracing and not self.memory_efficient
                    and identity is None and state is None and self.conv.backend != "reference"
                    and _if_bn.eligible(current, bn, self.cell)):
                return _if_bn.apply_if_bn(current, bn, self.cell)
            flat = current.flatten(0, 1)
            if match_amp:
                flat = flat.to(torch.get_autocast_dtype("cuda"))
                channel = _channel_output(self, current)
                return _tc_if.apply(bn(flat).reshape_as(current), channel=channel)
            if replay.active:
                # Feed private running buffers to the same training kernel.
                # Only the original call may advance num_batches_tracked.
                track = bn.running_mean is not None
                norm = nn.functional.batch_norm(
                    flat, bn.running_mean.clone() if track else None,
                    bn.running_var.clone() if track else None, bn.weight, bn.bias,
                    training or not track, 0., bn.eps)
            else:
                norm = bn(flat)
            norm = norm.reshape_as(current)
            if identity is not None:
                norm = packed_skip_add(norm, identity, backend=self.conv.backend)
            return packed_temporal(norm, self.cell, state)

        if training and self.memory_efficient and torch.is_grad_enabled():
            return checkpoint(run, use_reentrant=False, preserve_rng_state=False,
                              context_fn=lambda: (nullcontext(), replay))
        return run()

    def _finish(self, x, current, state=None, identity=None, fused_terms=False):
        if (self.memory_efficient and torch.is_grad_enabled() and
                use_cuda(current, self.conv.backend) and self.cell.backend != "reference"):
            if not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
                _check_replay(self.conv)
            if state is not None and (not isinstance(state, torch.Tensor) or
                                      state.shape != current.shape[1:] or
                                      state.dtype != current.dtype or state.device != current.device):
                raise ValueError("state must match one frame of convolution output")
            with torch.no_grad():
                stats = _coefficients(current, self.bn, replay=True)
                if self.bn.running_mean is not None and not self.bn.training:
                    # Never let a future running-stat update affect this graph.
                    stats = (stats[0].clone(), *stats[1:])
            return replay_block(x, current, self, state, stats, identity, fused_terms)
        if identity is not None:
            normalized = self.bn(current.flatten(0, 1)).view_as(current)
            total = packed_skip_add(normalized, identity, backend=self.conv.backend)
            return packed_temporal(total, self.cell, state)
        _, _, scale, offset = _coefficients(current, self.bn)
        return packed_temporal(current, self.cell, state, scale=scale, offset=offset)

    def direct_eval(self, spikes, state=None):
        """Single FP32 CUDA kernel, selected explicitly for memory-bound inference.

        Requires eval(), no gradients or autocast, frozen BN statistics,
        stride-one same-size 1x1/3x3 convolution, H*W divisible by eight.
        No cached weights or statistics. Use forward() for other geometries.
        """
        conv, bn, cell = self.conv, self.bn, self.cell
        if self.training or bn.training or bn.running_mean is None or torch.is_grad_enabled():
            raise RuntimeError("direct_eval requires eval(), tracked statistics and no_grad()")
        if torch.is_autocast_enabled() or not use_cuda(conv.weight, conv.backend) or cell.backend == "reference":
            raise RuntimeError("direct_eval requires the FP32 CUDA backend without autocast")
        x, _ = _as_packed(spikes)
        k = conv.kernel_size[0]
        if (len(x.shape) != 5 or min(x.shape) <= 0 or x.shape[-2] * x.shape[-1] % 8 or
                conv.kernel_size not in ((1, 1), (3, 3)) or conv.dilation != (1, 1) or
                conv.stride != (1, 1) or conv.padding != (k // 2, k // 2)):
            raise ValueError("expected [T,N,C,H,W], H*W divisible by 8 and same-size 1x1/3x3")
        plif = isinstance(cell, PackedPLIFCell)
        data, final = cuda_extension().packed_block_cuda(
            x._data, conv.weight, conv.bias, bn.running_mean, bn.running_var,
            bn.weight, bn.bias, state, cell.w if plif else None, x.shape,
            conv.groups, bn.eps, cell.decay_input if plif else False,
            cell.v_threshold, cell.v_reset)
        return PackedSpikes._owned(data, (x.shape[0], *final.shape)), final
