# SPDX-License-Identifier: Apache-2.0
"""Exact transport of the sum of two detached, equally weighted spike streams."""
import torch

from ._backend import cuda_extension
from .packed import PackedSpikes, _shape_and_numel


def _encode(a, b):
    if a.device.type == "cuda" and hasattr(cuda_extension(), "encode_add_pair_cuda"):
        return cuda_extension().encode_add_pair_cuda(a._data, b._data, a.numel)
    # One byte per five sums, no N-element unpacked tensor. Bound index memory.
    out = torch.zeros((a.numel + 4) // 5, dtype=torch.uint8, device=a.device)
    for lo in range(0, out.numel(), 32768):
        hi = min(lo + 32768, out.numel())
        start = torch.arange(lo, hi, device=a.device) * 5
        for digit in range(5):
            pos = start + digit
            i = (pos >> 3).clamp_max(a.storage_nbytes - 1)
            shift = (pos & 7).byte()
            value = ((a._data[i] >> shift) & 1) + ((b._data[i] >> shift) & 1)
            out[lo:hi] += (value * (pos < a.numel)) * (3 ** digit)
    return out


def _decode(data, n):
    if data.is_cuda and hasattr(cuda_extension(), "decode_add_pair_cuda"):
        return cuda_extension().decode_add_pair_cuda(data, n)
    a = torch.zeros((n + 7) // 8, dtype=torch.uint8, device=data.device)
    b = torch.zeros_like(a)
    for lo in range(0, a.numel(), 32768):
        hi = min(lo + 32768, a.numel())
        start = torch.arange(lo, hi, device=data.device) * 8
        for bit in range(8):
            pos = start + bit
            i = (pos // 5).clamp_max(data.numel() - 1)
            count = (data[i] // (3 ** (pos % 5))) % 3
            a[lo:hi] |= ((count > 0) & (pos < n)).byte() << bit
            b[lo:hi] |= ((count == 2) & (pos < n)).byte() << bit
    return a, b


class PackedAddPair:
    """Transport only the sum. Original source identities cannot be recovered.

    Byte j contains sum((a[i] + b[i]) * 3**k for k in range(5)), i=5*j+k,
    flattened in row-major order. Missing positions are zero. Send the logical
    shape separately. Use only when every consumer needs the same additive
    shortcut. Boolean per-source operators and distinct weights need the two
    original payloads. This boundary accepts detached inputs only.
    """
    __slots__ = ("_data", "_shape", "_numel")

    def __init__(self, payload, shape):
        """Validate and copy a received message. On CUDA, validation synchronizes."""
        self._shape, n = _shape_and_numel(shape)
        self._numel = n
        if (not isinstance(payload, torch.Tensor) or payload.layout != torch.strided
                or payload.dtype != torch.uint8):
            raise TypeError("expected strided uint8 payload")
        if payload.ndim != 1 or payload.numel() != (n + 4) // 5:
            raise ValueError("expected ceil(numel / 5) bytes")
        self._data = payload.contiguous().clone()
        if n and ((self._data >= 243).any() or (n % 5 and self._data[-1] >= 3 ** (n % 5))):
            raise ValueError("invalid code or nonzero tail")

    @classmethod
    def _owned(cls, data, shape, n):
        result = cls.__new__(cls)
        result._data, result._shape, result._numel = data, shape, n
        return result

    @classmethod
    def from_spikes(cls, a, b):
        if not isinstance(a, PackedSpikes) or not isinstance(b, PackedSpikes):
            raise TypeError("expected two PackedSpikes")
        if a.shape != b.shape or a.device != b.device:
            raise ValueError("expected equal shapes and devices")
        if a.requires_grad or b.requires_grad:
            raise RuntimeError("transport requires detached spikes")
        return cls._owned(_encode(a, b), a.shape, a.numel)

    @property
    def shape(self):
        return self._shape

    @property
    def storage_nbytes(self):
        return self._data.numel()

    @property
    def payload(self):
        return self._data.clone()

    def to(self, device, non_blocking=False):
        data = self._data.to(device=device, non_blocking=non_blocking)
        return self._owned(data, self._shape, self._numel)

    def as_terms(self):
        """Return two packed operands for shared-weight ADD, ordered as OR and AND."""
        x, y = _decode(self._data, self._numel)
        return PackedSpikes._owned(x, self.shape), PackedSpikes._owned(y, self.shape)
