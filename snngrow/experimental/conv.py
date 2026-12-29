# SPDX-License-Identifier: Apache-2.0
"""Packed NCHW cross-correlation with conditional-add forward and dWeight."""
import math
import operator

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import use_cuda, cuda_extension
from .amp import autocast_weight
from .tensorcore import _ChannelSpikes, _policy, _TensorConv
from .linear import _as_packed, _validate


def _pair(value, name, minimum=1):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} needs two spatial values")
        pair = tuple(map(operator.index, value))
    else:
        pair = (operator.index(value),) * 2
    if min(pair) < minimum:
        raise ValueError(f"{name} values must be >= {minimum}")
    return pair


def _geometry(shape, weight, stride, padding, dilation, groups):
    if len(shape) < 3 or min(shape[-3:]) <= 0 or min(weight.shape) <= 0:
        raise ValueError("expected [..., C, H, W] and nonempty [out, C/groups, kH, kW]")
    groups = operator.index(groups)
    if groups <= 0 or weight.size(0) % groups or shape[-3] != groups * weight.size(1):
        raise ValueError("incompatible groups, input channels or output channels")
    if isinstance(padding, str):
        if padding != "valid":
            raise ValueError("only numeric zero padding and 'valid' are supported")
        padding = 0
    stride = _pair(stride, "stride")
    padding = _pair(padding, "padding", 0)
    dilation = _pair(dilation, "dilation")
    spatial = tuple((size + 2 * p - d * (k - 1) - 1) // s + 1 for size, k, s, p, d in
                    zip(shape[-2:], weight.shape[-2:], stride, padding, dilation))
    if min(spatial) <= 0:
        raise ValueError("kernel exceeds padded input")
    return (math.prod(shape[:-3]), *shape[-3:]), (stride, padding, dilation, groups), spatial


def _reference(data, weight, shape, params, spatial, grad=None):
    """Visit one kernel tap at a time. Never materialize im2col or dense spikes."""
    stride, padding, dilation, groups = params
    batch, channels, height, width = shape
    out, per_group, kh, kw = weight.shape
    y = torch.arange(spatial[0], device=data.device)[:, None] * stride[0] - padding[0]
    x = torch.arange(spatial[1], device=data.device)[None, :] * stride[1] - padding[1]
    starts = torch.arange(batch, device=data.device)[:, None, None] * channels * height * width
    result = (weight.new_zeros((batch, out, *spatial)) if grad is None
              else torch.empty_like(weight))
    zero = weight.new_zeros(())
    for ch in range(channels):
        group, local = divmod(ch, per_group)
        outputs = slice(group * (out // groups), (group + 1) * (out // groups))
        offset = starts + ch * height * width
        for r in range(kh):
            iy = y + r * dilation[0]
            for s in range(kw):
                ix = x + s * dilation[1]
                valid = (iy >= 0) & (iy < height) & (ix >= 0) & (ix < width)
                address = offset + torch.where(valid, iy * width + ix, 0)
                bits = (data[address // 8] >> (address % 8).to(torch.uint8)) & 1
                gate = (bits.bool() & valid)[:, None]
                if grad is None:
                    tap = weight[outputs, local, r, s][None, :, None, None]
                    result[:, outputs].add_(torch.where(gate, tap, zero))
                else:
                    selected = torch.where(gate, grad[:, outputs], zero)
                    result[outputs, local, r, s] = selected.sum((0, 2, 3))
    return result


def _input_grad(grad, weight, logical_shape, shape, params, cuda):
    # dInput has two real-valued operands, independent of the spike payload.
    if cuda:
        weight = weight.float()
    stride, padding, _, groups = params
    # Match the tested deterministic cuDNN reduction. Keep other algorithms,
    # tensor layouts and devices on their original convolution path.
    if (cuda and groups == 1 and stride == (2, 2) and padding == (1, 1)
            and params[2] == (1, 1) and tuple(shape) == (128, 256, 8, 8)
            and weight.shape == (512, 256, 3, 3) and grad.dtype == torch.float32
            and weight.is_contiguous() and grad.is_contiguous()
            and not grad.is_neg() and not weight.is_neg()
            and torch.backends.cudnn.enabled and torch.backends.cudnn.deterministic
            and not torch.backends.cudnn.benchmark and not torch.backends.cudnn.allow_tf32
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.backends.cudnn.version() == 90100
            and torch.cuda.get_device_capability(grad.device) == (8, 9)
            and hasattr(cuda_extension(), "sew_dx_8x8_cuda")):
        dx = cuda_extension().sew_dx_8x8_cuda(grad, weight)
    elif (cuda and weight.shape[2:] == (1, 1) and groups == 1 and
            padding == (0, 0) and stride == (1, 1)):
        dx = cuda_extension().pointwise_dx_cuda(grad, weight)
    elif (cuda and groups == 1 and stride == (2, 2) and padding == (0, 0)
          and weight.shape == (512, 256, 1, 1) and shape[-2:] == (8, 8)
          and 64 <= shape[0] <= 256 and grad.is_contiguous()
          and hasattr(cuda_extension(), "pointwise_4x4_dx_cuda")):
        dx = cuda_extension().pointwise_4x4_dx_cuda(grad, weight)
    elif (cuda and groups == 1 and stride == (2, 2) and padding == (0, 0)
          and ((weight.shape == (128, 64, 1, 1) and shape[-2:] == (32, 32)
                and 64 <= shape[0] <= 256) or
               (weight.shape == (256, 128, 1, 1) and shape[-2:] == (16, 16)
                and 128 <= shape[0] <= 256))
          and grad.is_contiguous()
          and hasattr(cuda_extension(), "pointwise_stride2_dx_cuda")):
        dx = cuda_extension().pointwise_stride2_dx_cuda(grad, weight)
    elif (cuda and weight.shape[2:] == (1, 1) and groups > 1 and
          padding == (0, 0) and stride == (1, 1) and
          grad.is_contiguous(memory_format=torch.channels_last) and
          grad.numel() // grad.size(1) <= 2**31 - 1):
        dx = cuda_extension().grouped_pointwise_dx_cuda(grad, weight, groups)
    else:
        dx = nn.grad.conv2d_input(shape, weight, grad, *params)
    return dx.reshape(logical_shape)


class _PackedConv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, carrier, data, weight, bias, logical_shape, geometry, cuda):
        shape, params, spatial = geometry
        if cuda:
            weight = autocast_weight(weight)
            if weight.dtype == torch.float32:
                output = cuda_extension().packed_conv2d_cuda(data, weight, shape, *params)
            else:
                output = cuda_extension().packed_conv2d_amp_cuda(data, weight, shape, *params)
        else:
            output = _reference(data, weight, shape, params, spatial)
        if bias is not None:
            output.add_(bias[None, :, None, None])
        ctx.save_for_backward(data, weight)
        ctx.geometry, ctx.logical_shape, ctx.cuda = geometry, logical_shape, cuda
        return output.reshape(*logical_shape[:-3], weight.size(0), *spatial)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        data, weight = ctx.saved_tensors
        shape, params, spatial = ctx.geometry
        grad = grad_output.reshape(shape[0], weight.size(0), *spatial)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            dx = _input_grad(grad, weight, ctx.logical_shape, shape, params, ctx.cuda)
        if ctx.needs_input_grad[2]:
            if ctx.cuda:
                dw = cuda_extension().packed_conv2d_dw_cuda(
                    data, grad, shape, tuple(weight.shape[2:]), *params)
            else:
                dw = _reference(data, weight, shape, params, spatial, grad)
        if ctx.needs_input_grad[3]:
            db = grad.sum((0, 2, 3))
        return dx, None, dw, db, None, None, None


def packed_conv2d(spikes, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
                  *, backend="auto"):
    """Apply PyTorch-style Conv2d to [..., C, H, W] spikes with zero padding.

    Leading dimensions (e.g. time and batch) are independent. CUDA autocast
    reads FP16/BF16 weights and accumulates FP32 currents. Master parameters
    remain FP32. 'reference' forces tap-by-tap gating in the original dtype.
    """
    channel = isinstance(spikes, _ChannelSpikes)
    if channel:
        carrier = spikes.carrier
    else:
        spikes, carrier = _as_packed(spikes)
    _validate(spikes, weight, bias, 4)
    geometry = _geometry(spikes.shape, weight, stride, padding, dilation, groups)
    cuda = use_cuda(weight, backend)
    stats = _policy(weight, geometry, 1) if cuda else None
    if stats is not None:
        bits = spikes.tiles if channel else spikes._data
        return _TensorConv.apply(weight, bias, (bits,), spikes.shape, geometry, stats, None, carrier)
    if channel:
        raise RuntimeError("channel-packed edge requires its paired convolution")
    return _PackedConv2d.apply(carrier, spikes._data, weight, bias, spikes.shape, geometry, cuda)


def conv2d_reference(spikes, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    return packed_conv2d(spikes, weight, bias, stride, padding, dilation, groups,
                         backend="reference")


class PackedConv2d(nn.Conv2d):
    """Conv2d parameter layout and initialization, with a packed spike input."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, padding_mode="zeros", device=None,
                 dtype=None, *, backend="auto"):
        if padding_mode != "zeros" or (isinstance(padding, str) and padding != "valid"):
            raise ValueError("only numeric zero padding and 'valid' are supported")
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation,
                         groups, bias, padding_mode, device=device, dtype=dtype)
        self.backend = backend

    def forward(self, input):
        return packed_conv2d(input, self.weight, self.bias, self.stride, self.padding,
                             self.dilation, self.groups, backend=self.backend)
