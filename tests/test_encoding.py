# SPDX-License-Identifier: Apache-2.0
"""Encoder bit ordering, deterministic rate draws and boundary semantics."""
from unittest.mock import patch

import pytest
import torch

from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.encoding import encode_latency, encode_rate, encode_static
from snngrow.experimental.packed import PackedSpikes
from snngrow.experimental.surrogate import packed_sigmoid


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "rate_frame_cuda"),
    reason="packed encoding CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def _assert_payload(out, events):
    assert isinstance(out, PackedSpikes) and not out.requires_grad
    assert out.shape == events.shape and out.device == events.device
    assert out.storage_nbytes == (events.numel() + 7) // 8
    expected = PackedSpikes.from_bool(events.cpu())
    torch.testing.assert_close(out.payload.cpu(), expected.payload)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("n", [1, 3, 7, 8, 31, 32, 33, 127, 255, 256, 257, 3072])
def test_rate_and_repeat_byte_boundaries(device, n):
    steps = 11
    backend = "cuda" if device == "cuda" else "reference"
    x = torch.linspace(-.1, 1.1, 2 * n, device=device)[::2].reshape(1, 1, 1, n)
    gen = torch.Generator(device=device).manual_seed(1042)
    oracle = torch.Generator(device=device).manual_seed(1042)
    expected = torch.stack([torch.rand(x.shape, device=device, generator=oracle) < x
                            for _ in range(steps)])
    out = encode_rate(x, steps, gen, backend=backend)
    _assert_payload(out, expected)
    torch.testing.assert_close(gen.get_state(), oracle.get_state())
    hits = (torch.arange(n, device=device) % 3 == 0).view_as(x)
    packed = PackedSpikes.from_bool(hits)
    with patch.object(PackedSpikes, "unpack", side_effect=AssertionError("dense static frame")):
        repeated = encode_static(packed, steps, backend=backend)
    _assert_payload(repeated, hits.expand(steps, *x.shape))
    torch.testing.assert_close(repeated.payload, encode_static(hits, steps).payload)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("n,steps", [(1, 1), (7, 3), (8, 4), (24, 3), (117, 9), (1024, 7)])
def test_latency_bucket_and_rate_limits(device, n, steps):
    backend = "cuda" if device == "cuda" else "reference"
    p = torch.linspace(0., 1., n, device=device)
    values = [float("inf"), float("-inf"), float("nan"), 0., 1., -.1, 1.1, 1e-9,
              0.25, 0.5, 0.75, 1. / steps]
    p[:min(n, len(values))] = p.new_tensor(values[:n])
    p = torch.stack((p, p), 1)[:, 0].requires_grad_()
    latency = encode_latency(p, steps, backend=backend)
    when = steps - (p.detach().double().clamp(0., 1.) * steps).ceil()
    _assert_payload(latency, torch.arange(steps, device=device)[:, None] == when)
    rate = encode_rate(p, steps, torch.Generator(device=device).manual_seed(7), backend=backend)
    values = rate.unpack()
    assert not values[:, ~(p > 0.)].any()
    assert values[:, p >= 1.].all()


def test_reference_float64_and_invalid_inputs():
    p = torch.tensor([0., 1e-100, .5, 1.], dtype=torch.double)
    _assert_payload(encode_latency(p, 2),
                    torch.tensor([[False, False, False, True], [False, True, True, False]]))
    for fn in (encode_rate, encode_latency):
        with pytest.raises(TypeError, match="floating"):
            fn(torch.ones(1, dtype=torch.bool), 2)
        with pytest.raises(ValueError, match="nonempty"):
            fn(torch.empty(0), 1)
        with pytest.raises(ValueError, match="steps"):
            fn(p, 0)
        with pytest.raises(ValueError, match="backend"):
            fn(p, 2, backend="other")
        with pytest.raises(RuntimeError, match="CUDA"):
            fn(p, 2, backend="cuda")
    with pytest.raises(TypeError, match="bool"):
        encode_static(p, 3)
    with pytest.raises(ValueError, match="detached"):
        encode_static(packed_sigmoid(p.requires_grad_()), 3)


@cuda
def test_native_rate_append_capacity_and_tail():
    ext = cuda_extension()
    x = torch.tensor([.5, 1., 0., .7, .25], device="cuda")
    noise = torch.tensor([.5, .9, 0., .1, .25], device="cuda")
    storage = torch.full((4,), 255, dtype=torch.uint8, device="cuda")
    ext.rate_frame_cuda(x, noise, storage, 13)
    # Bits 0..12 are retained. Equal values at 13, 15 and 17 do not fire.
    assert storage.tolist() == [255, 95, 1, 255]
    for offset in (-1, 28):
        with pytest.raises(RuntimeError, match="capacity"):
            ext.rate_frame_cuda(x, noise, storage, offset)
    with pytest.raises(RuntimeError):
        ext.rate_frame_cuda(x, noise[:-1], storage, 0)
    with pytest.raises(RuntimeError):
        ext.rate_frame_cuda(x, noise, storage[::2], 0)
    with pytest.raises(RuntimeError):
        ext.latency_pack_cuda(x, 0)
    with pytest.raises(RuntimeError):
        ext.repeat_pack_cuda(storage, 33, 1)


@cuda
def test_nondefault_stream_and_device_guard():
    target = 1 if torch.cuda.device_count() > 1 else 0
    device = torch.device("cuda", target)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        x = torch.arange(513, device=device).float() / 512.
        noise = torch.zeros_like(x)
        storage = torch.empty(65, device=device, dtype=torch.uint8)
        with torch.cuda.device(0):
            ext = cuda_extension()
            ext.rate_frame_cuda(x, noise, storage, 0)
            repeated = ext.repeat_pack_cuda(storage, 513, 3)
            latency = ext.latency_pack_cuda(x, 3)
            assert torch.cuda.current_device() == 0
        reference = encode_latency(x, 3, backend="reference")
    stream.synchronize()
    expected = (torch.arange(513) != 0).expand(3, 513)
    torch.testing.assert_close(repeated.cpu(), PackedSpikes.from_bool(expected).payload)
    torch.testing.assert_close(latency, reference.payload)
