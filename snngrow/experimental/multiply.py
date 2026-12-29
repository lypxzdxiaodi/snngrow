# SPDX-License-Identifier: Apache-2.0
"""Numeric multiplication gated by packed spikes, with PyTorch broadcasting."""
import math
from numbers import Real

import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .linear import _as_packed


def _reference(data, shape, value):
    """Read at most one bit per payload byte at a time on common shapes."""
    output_shape = torch.broadcast_shapes(shape, value.shape)
    out = value.new_empty(math.prod(output_shape))
    if not out.numel():
        return out.reshape(output_shape)
    if out.numel() == math.prod(shape) and value.numel() in (1, out.numel()):
        flat = value.reshape(-1)
        for bit in range(min(out.numel(), 8)):
            target = out[bit::8]
            gate = ((data[:target.numel()] >> bit) & 1).bool()
            target.copy_(torch.where(gate, flat if flat.numel() == 1 else flat[bit::8], 0.))
    else:
        # General broadcasting: index both operands in bounded output tiles.
        sizes = (1,) * (len(output_shape) - len(shape)) + shape
        expanded = value.expand(output_shape)
        for begin in range(0, out.numel(), 8192):
            end = min(begin + 8192, out.numel())
            idx = torch.arange(begin, end, device=data.device)
            address = torch.zeros_like(idx)
            coords = []
            stride = 1
            for size, extent in zip(reversed(sizes), reversed(output_shape)):
                coord = idx % extent
                coords.append(coord)
                if size != 1:
                    address.add_(coord, alpha=stride)
                idx = idx // extent
                stride *= size
            bits = (data[address // 8] >> (address % 8).to(torch.uint8)) & 1
            out[begin:end] = torch.where(bits.bool(), expanded[tuple(reversed(coords))], 0.)
    return out.reshape(output_shape)


class _PackedMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, data, value, shape, cuda):
        scalar = not isinstance(value, torch.Tensor)
        ctx.scalar = value if scalar else None
        ctx.shape, ctx.cuda = shape, cuda
        ctx.value_shape = None if scalar else tuple(value.shape)
        # dSpikes uses only the multiplier. dValue uses only the bit payload.
        ctx.save_for_backward(data if ctx.needs_input_grad[2] else None,
                              value if ctx.needs_input_grad[0] and not scalar else None)
        if scalar:
            dtype = torch.float32 if edge is None else edge.dtype
            if cuda:
                return cuda_extension().packed_scale_cuda(data, value, shape, dtype == torch.float64)
            value = torch.tensor(value, device=data.device, dtype=dtype)
        elif cuda:
            return cuda_extension().packed_mul_cuda(data, value, shape, False)
        return _reference(data, shape, value)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        data, value = ctx.saved_tensors
        dx = dv = None
        if ctx.needs_input_grad[0]:
            factor = value if ctx.scalar is None else ctx.scalar
            dx = (grad * factor).sum_to_size(ctx.shape)
        if ctx.needs_input_grad[2]:
            scalar = math.prod(ctx.value_shape) == 1
            if ctx.cuda:
                gated = cuda_extension().packed_mul_cuda(data, grad, ctx.shape, scalar)
                if scalar:
                    return dx, None, gated.reshape(ctx.value_shape), None, None
            else:
                gated = _reference(data, ctx.shape, grad)
            dv = gated.sum_to_size(ctx.value_shape)
        return dx, None, dv, None, None


def packed_mul(spikes, value, *, backend="auto"):
    """Gate a real multiplier by spike bits. Return a floating-point tensor.

    The result is zero at inactive sites and the multiplier at active sites.
    A Python scalar yields FP32 or the surrogate edge's dtype. A tensor sets
    the output dtype and can broadcast in either direction. Gradients follow
    numeric multiplication for finite inputs, including dSpike at zero.
    """
    from snngrow.base import SpikeTensor

    if backend not in ("auto", "reference", "cuda"):
        raise ValueError("backend must be 'auto', 'reference' or 'cuda'")
    spikes, edge = _as_packed(spikes)
    if isinstance(value, torch.Tensor):
        if (isinstance(value, SpikeTensor) or value.layout != torch.strided or
                value.dtype not in (torch.float32, torch.float64)):
            raise TypeError("expected strided float32 or float64 multiplier")
        if value.device != spikes.device:
            raise ValueError("spikes and multiplier must be on the same device")
    elif isinstance(value, Real) and not isinstance(value, bool):
        value = float(value)
    else:
        raise TypeError("multiplier must be a real scalar or floating-point tensor")
    ext = cuda_extension() if backend != "reference" and spikes._data.is_cuda else None
    cuda = ext is not None and hasattr(ext, "packed_mul_cuda") and hasattr(ext, "packed_scale_cuda")
    if backend == "cuda" and not cuda:
        raise RuntimeError("backend='cuda' requires CUDA spikes and the packed mul extension")
    return _PackedMul.apply(edge, spikes._data, value, spikes.shape, cuda)
