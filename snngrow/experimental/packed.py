# SPDX-License-Identifier: Apache-2.0
"""Explicit, experimental 1-bit spike payloads. No implicit numeric coercion."""
import operator
from functools import reduce

import torch
from ._backend import cuda_extension

_OWNED = object()


class _MoveEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, device):
        ctx.source = edge.device
        return torch.empty((), device=device, dtype=edge.dtype).expand(edge.shape)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.source), None


def _shape_and_numel(shape):
    shape = tuple(operator.index(d) for d in shape)
    if any(d < 0 for d in shape):
        raise ValueError("shape dimensions must be non-negative")
    return shape, reduce(operator.mul, shape, 1)


class PackedSpikes:
    """Row-major logical bool tensor, flattened and packed LSB-first in uint8.

    Storage is ceil(numel / 8) bytes; Python metadata and temporary allocations
    are not included. Padding bits are zero. A packed_sigmoid result can also
    carry a private gradient edge. Public payload import and export copy storage.
    Boolean algebra requires equal shapes. Numeric scaling returns real currents.
    """
    __slots__ = ("_data", "_shape", "_numel", "_carrier")

    def __init__(self, payload, shape, *, _owner=None, _edge=None):
        if _owner is _OWNED:
            self._shape, self._numel = _shape_and_numel(shape)
            self._data, self._carrier = payload, _edge
            return
        if not isinstance(payload, torch.Tensor):
            raise TypeError("payload must be a torch.Tensor")
        if payload.dtype != torch.uint8 or payload.layout != torch.strided:
            raise TypeError("payload must be a strided uint8 tensor")
        shape, numel = _shape_and_numel(shape)
        if payload.ndim != 1 or payload.numel() != (numel + 7) // 8:
            raise ValueError("payload must be 1-D with ceil(numel / 8) bytes")
        self._shape, self._numel = shape, numel
        self._carrier = None
        self._data = payload.detach().contiguous().clone()
        if numel % 8:
            self._data[-1] &= (1 << (numel % 8)) - 1

    @classmethod
    def _owned(cls, data, shape, carrier=None):
        """Internal, canonical bytes only. The payload is immutable after creation."""
        # A normal constructor is traceable by Dynamo, unlike object.__new__.
        return cls(data, shape, _owner=_OWNED, _edge=carrier)

    @classmethod
    def from_bool(cls, spikes):
        if not isinstance(spikes, torch.Tensor):
            raise TypeError("spikes must be a torch.Tensor")
        if spikes.dtype != torch.bool or spikes.layout != torch.strided:
            raise TypeError("expected strided bool spikes; threshold explicitly")
        if spikes.is_cuda and cuda_extension() is not None:
            return cls._owned(cuda_extension().pack_cuda(spikes), tuple(spikes.shape))
        n = spikes.numel()
        padded = torch.zeros(((n + 7) // 8) * 8,
                             dtype=torch.uint8, device=spikes.device)
        padded[:n] = spikes.reshape(-1)
        shifts = torch.arange(8, dtype=torch.uint8, device=spikes.device)
        payload = (padded.reshape(-1, 8) << shifts).sum(-1).to(torch.uint8)
        return cls._owned(payload, tuple(spikes.shape))

    @property
    def shape(self):
        return self._shape

    @property
    def device(self):
        return self._data.device

    @property
    def numel(self):
        return self._numel

    @property
    def storage_nbytes(self):
        return self._data.numel()

    @property
    def payload(self):
        """Independent copy, safe for transport/serialization and inspection."""
        return self._data.clone()

    def unpack(self):
        """Return bool values for inspection. No gradient exists on bool tensors."""
        if self._data.is_cuda and cuda_extension() is not None:
            return cuda_extension().unpack_cuda(self._data, self.numel).reshape(self.shape)
        shifts = torch.arange(8, dtype=torch.uint8, device=self.device)
        bits = ((self._data[:, None] >> shifts) & 1).bool().reshape(-1)
        return bits[:self.numel].reshape(self.shape)

    def to(self, device, non_blocking=False):
        data = self._data.to(device=device, non_blocking=non_blocking)
        edge = self._carrier
        if edge is not None and data.device != self.device:
            edge = _MoveEdge.apply(edge, data.device)
        return self._owned(data, self.shape, edge)

    @property
    def requires_grad(self):
        return self._carrier is not None and self._carrier.requires_grad

    def detach(self):
        return self._owned(self._data, self.shape)

    def flatten(self, start_dim=0, end_dim=-1):
        """Collapse adjacent logical dimensions without touching the bits."""
        ndim = max(1, len(self.shape))
        start_dim, end_dim = operator.index(start_dim), operator.index(end_dim)
        if not (-ndim <= start_dim < ndim and -ndim <= end_dim < ndim):
            raise IndexError("flatten dimension out of range")
        start, end = start_dim % ndim, end_dim % ndim
        if start > end:
            raise ValueError("start_dim must not follow end_dim")
        size = reduce(operator.mul, self.shape[start:end + 1], 1)
        shape = self.shape[:start] + (size,) + self.shape[end + 1:]
        edge = self._carrier.reshape(shape) if self._carrier is not None else None
        return self._owned(self._data, shape, edge)

    def _check_logic(self):
        if torch.is_grad_enabled() and self.requires_grad:
            raise RuntimeError("boolean logic has no surrogate gradient. Call detach() explicitly.")

    def _binary(self, other, operation):
        if not isinstance(other, PackedSpikes):
            raise TypeError("boolean operations require another PackedSpikes")
        if self.shape != other.shape:
            raise ValueError("packed boolean operations do not broadcast")
        if self.device != other.device:
            raise ValueError("packed operands must be on the same device")
        self._check_logic()
        other._check_logic()
        return self._owned(operation(self._data, other._data), self.shape)

    def __and__(self, other):
        return self._binary(other, torch.bitwise_and)

    def __mul__(self, value):
        from .multiply import packed_mul
        return packed_mul(self, value)

    __rmul__ = __mul__

    def __or__(self, other):
        return self._binary(other, torch.bitwise_or)

    def __xor__(self, other):
        return self._binary(other, torch.bitwise_xor)

    def __invert__(self):
        self._check_logic()
        return PackedSpikes(torch.bitwise_not(self._data), self.shape)

    def __repr__(self):
        return "PackedSpikes(shape={}, bytes={}, device={})".format(
            self.shape, self.storage_nbytes, self.device)
