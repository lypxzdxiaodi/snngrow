# SPDX-License-Identifier: Apache-2.0
"""Input encoders. Each result is one LSB-first [T, *input.shape] stream."""
import torch

from ._backend import cuda_extension
from .packed import PackedSpikes


def _check(count, steps):
    if type(steps) is not int or not 0 < steps < 2**31:
        raise ValueError("steps must be a positive int32")
    if count <= 0 or count * steps >= 2**63:
        raise ValueError("expected a nonempty input and a representable sequence length")


def _native(x, backend, name, supported):
    if backend not in ("auto", "reference", "cuda"):
        raise ValueError("backend must be 'auto', 'reference' or 'cuda'")
    if backend != "reference" and x.is_cuda and supported:
        ext = cuda_extension()
        if hasattr(ext, name):
            return ext
    if backend == "cuda":
        raise RuntimeError(f"{name} requires the CUDA extension and compatible CUDA inputs")
    return None


def _images(images, steps):
    if (not isinstance(images, torch.Tensor) or images.layout != torch.strided or
            not images.is_floating_point()):
        raise TypeError("expected strided floating-point probabilities")
    _check(images.numel(), steps)


def _frames(data, steps, sample):
    # Keep at most seven trailing bits between frames. Only the final byte
    # of the entire sequence may contain padding.
    tail, pos = None, 0
    for t in range(steps):
        bits = sample(t).flatten()
        if tail is not None:
            bits = torch.cat((tail, bits))
        rem = bits.numel() % 8 if t + 1 < steps else 0
        tail = bits[-rem:].clone() if rem else None
        payload = PackedSpikes.from_bool(bits[:bits.numel() - rem])._data
        data[pos:pos + payload.numel()].copy_(payload)
        pos += payload.numel()


@torch.no_grad()
def encode_rate(images, steps, generator=None, *, backend="auto"):
    """Bernoulli input spikes. Draw torch.rand(input.shape) once per time step.

    A spike is emitted iff the random sample is strictly less than the input.
    Values >=1 always fire. Nonpositive values and NaNs stay silent. No
    gradient is propagated into images. The generator must match their device.
    The FP32 CUDA path compares and writes directly into the final payload.
    """
    _images(images, steps)
    ext = _native(images, backend, "rate_frame_cuda",
                  images.dtype == torch.float32 and torch.get_default_dtype() == torch.float32)
    count = images.numel()
    data = images.new_empty(((steps * count + 7) // 8,), dtype=torch.uint8)

    def draw():
        return torch.rand(images.shape, generator=generator, device=images.device)

    if ext is None:
        _frames(data, steps, lambda t: draw() < images)
    else:
        x = images.resolve_neg().contiguous()
        for t in range(steps):
            ext.rate_frame_cuda(x, draw(), data, t * count)
    return PackedSpikes._owned(data, (steps, *images.shape))


@torch.no_grad()
def encode_latency(images, steps, *, backend="auto"):
    """Fire once at zero-based t = steps - ceil(steps * p) for 0 < p < 1.

    Values >=1 fire on the first frame. Nonpositive values and NaNs are
    silent. Bucket calculations use float64. This input encoder has no
    surrogate gradient. FP32 CUDA inputs use one packing kernel.
    """
    _images(images, steps)
    ext = _native(images, backend, "latency_pack_cuda", images.dtype == torch.float32)
    if ext is not None:
        data = ext.latency_pack_cuda(images, steps)
    else:
        data = images.new_empty(((steps * images.numel() + 7) // 8,), dtype=torch.uint8)
        bucket = (images.double().clamp(0., 1.) * steps).ceil()
        _frames(data, steps, lambda t: bucket == steps - t)
    return PackedSpikes._owned(data, (steps, *images.shape))


@torch.no_grad()
def encode_static(spikes, steps, *, backend="auto"):
    """Repeat one bool or detached PackedSpikes input. No threshold is applied.

    For a packed CUDA input, one kernel copies or combines bytes across all
    time steps. Boolean inputs are first packed once.
    """
    if not isinstance(spikes, PackedSpikes):
        spikes = PackedSpikes.from_bool(spikes)
    if spikes.requires_grad:
        raise ValueError("encode_static requires detached input spikes")
    n = spikes.numel
    _check(n, steps)
    x = spikes._data
    ext = _native(x, backend, "repeat_pack_cuda", True)
    if ext is not None:
        data = ext.repeat_pack_cuda(x, n, steps)
    elif n % 8 == 0:
        data = x.repeat(steps)
    else:
        data = x.new_zeros(((steps * n + 7) // 8,))
        for t in range(steps):
            pos, shift = divmod(t * n, 8)
            data[pos:pos + x.numel()] |= x << shift
            if shift:
                size = min(x.numel(), data.numel() - pos - 1)
                data[pos + 1:pos + 1 + size] |= x[:size] >> (8 - shift)
    return PackedSpikes._owned(data, (steps, *spikes.shape))
