# SPDX-License-Identifier: Apache-2.0
"""Native AMP IF for the eager torch-BN packed Tensor Core policy."""
import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .neurons import PackedIFCell
from .packed import PackedSpikes
from .tensorcore import _ChannelSpikes


def check(unit, state, identity, cache):
    """Validate before a training BN has a chance to update running stats."""
    cell = unit.cell
    if (unit.bn_mode != "torch" or unit.memory_efficient or cache or unit.fused_if_bn_backward
            or type(unit.bn) is not nn.BatchNorm2d or type(cell) is not PackedIFCell
            or cell.v_threshold != 1. or cell.v_reset != 0. or cell.alpha != 4.
            or cell.detach_reset or state is not None or identity is not None):
        raise ValueError("match_amp requires torch BN and default IF without state, identity, "
                         "activation replay, current caching or IF-BN backward fusion")
    ext = cuda_extension()
    if not hasattr(ext, "packed_tc_if_cuda") or not hasattr(ext, "packed_tc_if_backward_cuda"):
        raise RuntimeError("rebuild the CUDA extension with packed AMP IF kernels")


class _IF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, channel):
        op = cuda_extension().packed_tc_channel_if_cuda if channel else cuda_extension().packed_tc_if_cuda
        bits, final, voltage = op(current, True)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(voltage)
        # Keep the shared SEW-ADD gradient accumulator. Its forward carrier
        # is a scalar expanded with zero strides, never a dense spike map.
        edge = current.new_empty((), dtype=torch.float32).expand_as(current)
        return bits, edge, final

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, ds, dv):
        voltage, = ctx.saved_tensors
        if ds is None:
            ds = voltage.new_empty(0)
        if dv is None:
            dv = voltage.new_empty(0)
        return cuda_extension().packed_tc_if_backward_cuda(voltage, ds, dv), None


def apply(current, *, channel=False):
    if torch.is_grad_enabled() and current.requires_grad:
        bits, edge, final = _IF.apply(current, channel)
    else:
        op = cuda_extension().packed_tc_channel_if_cuda if channel else cuda_extension().packed_tc_if_cuda
        bits, final, _ = op(current, False)
        edge = None
    if channel:
        return _ChannelSpikes(bits, current.shape, edge), final
    return PackedSpikes._owned(bits, tuple(current.shape), edge), final
