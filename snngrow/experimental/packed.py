# SPDX-License-Identifier: Apache-2.0
"""Explicit, experimental 1-bit spike payloads. No implicit numeric coercion."""
import operator
from functools import reduce

import torch


def _shape_and_numel(shape):
    shape = tuple(operator.index(d) for d in shape)
    if any(d < 0 for d in shape):
        raise ValueError("shape dimensions must be non-negative")
    return shape, reduce(operator.mul, shape, 1)


class PackedSpikes:
    """Row-major logical bool tensor, flattened and packed LSB-first in uint8.

    Storage is ceil(numel / 8) bytes; Python metadata and temporary allocations
    are not included. Padding bits are zero. This is NOT a Tensor subclass or
    an autograd carrier. Construction and ``payload`` access copy storage.
    Only exact-shape boolean algebra is supported; addition is not logical OR.
    """
    __slots__ = ("_data", "_shape", "_numel")

    def __init__(self, payload, shape):
        if not isinstance(payload, torch.Tensor):
            raise TypeError("payload must be a torch.Tensor")
        if payload.dtype != torch.uint8 or payload.layout != torch.strided:
            raise TypeError("payload must be a strided uint8 tensor")
        shape, numel = _shape_and_numel(shape)
        if payload.ndim != 1 or payload.numel() != (numel + 7) // 8:
            raise ValueError("payload must be 1-D with ceil(numel / 8) bytes")
        self._shape, self._numel = shape, numel
        self._data = payload.detach().contiguous().clone()
        if numel % 8:
            self._data[-1] &= (1 << (numel % 8)) - 1

    @classmethod
    def from_bool(cls, spikes):
        if not isinstance(spikes, torch.Tensor):
            raise TypeError("spikes must be a torch.Tensor")
        if spikes.dtype != torch.bool or spikes.layout != torch.strided:
            raise TypeError("expected strided bool spikes; threshold explicitly")
        n = spikes.numel()
        padded = torch.zeros(((n + 7) // 8) * 8,
                             dtype=torch.uint8, device=spikes.device)
        padded[:n] = spikes.reshape(-1)
        shifts = torch.arange(8, dtype=torch.uint8, device=spikes.device)
        payload = (padded.reshape(-1, 8) << shifts).sum(-1).to(torch.uint8)
        return cls(payload, tuple(spikes.shape))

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
        shifts = torch.arange(8, dtype=torch.uint8, device=self.device)
        bits = ((self._data[:, None] >> shifts) & 1).bool().reshape(-1)
        return bits[:self.numel].reshape(self.shape)

    def to(self, device, non_blocking=False):
        return PackedSpikes(self._data.to(device=device, non_blocking=non_blocking),
                            self.shape)

    def _binary(self, other, operation):
        if not isinstance(other, PackedSpikes):
            raise TypeError("boolean operations require another PackedSpikes")
        if self.shape != other.shape:
            raise ValueError("packed boolean operations do not broadcast")
        if self.device != other.device:
            raise ValueError("packed operands must be on the same device")
        return PackedSpikes(operation(self._data, other._data), self.shape)

    def __and__(self, other):
        return self._binary(other, torch.bitwise_and)

    def __or__(self, other):
        return self._binary(other, torch.bitwise_or)

    def __xor__(self, other):
        return self._binary(other, torch.bitwise_xor)

    def __invert__(self):
        return PackedSpikes(torch.bitwise_not(self._data), self.shape)

    def __repr__(self):
        return "PackedSpikes(shape={}, bytes={}, device={})".format(
            self.shape, self.storage_nbytes, self.device)
