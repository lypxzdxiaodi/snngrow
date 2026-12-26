# SPDX-License-Identifier: Apache-2.0
"""Direct checks of the packed CUDA primitives, independent of Python dispatch."""
from importlib.util import find_spec

import pytest
import torch

_backend = find_spec("snngrow_backend")
if not torch.cuda.is_available() or _backend is None or _backend.origin is None:
    pytestmark = pytest.mark.skip(reason="requires CUDA and the SNNGrow extension")
else:
    from snngrow_backend import (
        pack_cuda, packed_linear_cuda, packed_linear_dw_cuda, packed_linear_dx_cuda,
        threshold_pack_cuda, unpack_cuda,
    )


def _cpu_bytes(bits):
    flat = bits.flatten().tolist()
    return torch.tensor([
        sum(int(b) << i for i, b in enumerate(flat[start:start + 8]))
        for start in range(0, len(flat), 8)
    ], dtype=torch.uint8)


@pytest.mark.parametrize("count", [
    0, 1, 7, 8, 9, 23, 24, 25, 31, 32, 33, 255, 256, 257, 1031,
])
def test_native_pack_and_threshold(count):
    values = torch.tensor([-1., -0., 0., 2., float("nan"), -2., 3., 0., 4.])
    voltage = values.repeat((count + 8) // 9)[:count]
    bits = voltage >= 0
    expected = _cpu_bytes(bits)
    for payload in (pack_cuda(bits.cuda()), threshold_pack_cuda(voltage.cuda())):
        torch.testing.assert_close(payload.cpu(), expected)
        torch.testing.assert_close(unpack_cuda(payload, count).cpu(), bits)


def test_noncontiguous_and_scalar():
    scalar = torch.tensor(0., device="cuda")
    assert threshold_pack_cuda(scalar).tolist() == [1]
    assert pack_cuda(scalar.bool()).tolist() == [0]
    base = torch.arange(45, device="cuda", dtype=torch.float32).reshape(5, 9) - 24
    voltages = base.t()
    bits = (base >= 0).t()
    assert not voltages.is_contiguous() and not bits.is_contiguous()
    expected = _cpu_bytes(bits.cpu())
    torch.testing.assert_close(pack_cuda(bits).cpu(), expected)
    torch.testing.assert_close(threshold_pack_cuda(voltages).cpu(), expected)
    payload = expected.cuda().repeat_interleave(2)[::2]
    torch.testing.assert_close(unpack_cuda(payload, bits.numel()), bits.flatten())


@pytest.mark.parametrize("m,n,k", [
    (0, 7, 11), (3, 0, 5), (2, 4, 0), (1, 1, 1), (5, 8, 7), (2, 1, 8),
    (17, 31, 31), (32, 64, 32), (33, 65, 33), (63, 32, 63), (64, 33, 64),
    (65, 67, 65), (99, 35, 97), (7, 128, 257),
])
def test_native_linear_and_dw(m, n, k):
    rng = torch.Generator().manual_seed(42)
    spikes = torch.rand(m, k, generator=rng) < 0.38
    weight = torch.randn(k, n, generator=rng).t()
    grad = torch.randn(n, m, generator=rng).t()
    # Reference accumulates in double on CPU, independent of CUDA TF32 settings.
    expected = (spikes.double() @ weight.double().t()).float()
    expected_dw = (grad.double().t() @ spikes.double()).float()
    payload = pack_cuda(spikes.cuda())
    if k == 64:
        # C-contiguous, but not aligned for a uint32 load.
        payload = torch.cat([payload[:1], payload])[1:]
        assert payload.storage_offset() == 1
    if k == 65:
        payload = payload.repeat_interleave(2)[::2]
    actual = packed_linear_cuda(payload, weight.cuda(), m)
    dw = packed_linear_dw_cuda(payload, grad.cuda(), k)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw.cpu(), expected_dw, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("m,n,k", [
    (1, 1, 1024), (16, 32, 1024), (7, 13, 1031), (3, 7, 1040), (8, 10, 8192),
])
def test_long_feature_reduction(m, n, k):
    rng = torch.Generator().manual_seed(133)
    bits = torch.rand(m, k, generator=rng) < 0.25
    payload = pack_cuda(bits.cuda())
    if k == 1031:
        # Non-byte-aligned rows. Garbage in the unused tail must be ignored.
        payload[-1] |= 0xff ^ ((1 << (m * k % 8)) - 1)
        payload = payload.repeat_interleave(2)[::2]
    weight = torch.randn(n, k, generator=rng).cuda()
    if k == 1040:
        # Contiguous but not aligned for float4 loads.
        weight = torch.cat((weight.new_zeros(1), weight.flatten()))[1:].view(n, k)
        assert weight.storage_offset() == 1
    if k == 1031:
        weight = weight.t().contiguous().t()
    expected = (bits.double() @ weight.cpu().double().t()).float()
    actual = packed_linear_cuda(payload, weight, m)
    torch.testing.assert_close(actual.cpu(), expected, atol=3e-5, rtol=1e-5)
    assert torch.equal(actual, packed_linear_cuda(payload, weight, m))


@pytest.mark.parametrize("value", [False, True])
def test_constant_spikes(value):
    bits = torch.full((35, 73), value, dtype=torch.bool, device="cuda")
    data = pack_cuda(bits)
    weight = torch.ones(37, 73, device="cuda")
    grad = torch.ones(35, 37, device="cuda")
    torch.testing.assert_close(packed_linear_cuda(data, weight, 35),
                               torch.full_like(grad, 73 * value))
    torch.testing.assert_close(packed_linear_dw_cuda(data, grad, 73),
                               torch.full_like(weight, 35 * value))


def test_native_checks():
    bits = torch.ones(2, 5, dtype=torch.bool, device="cuda")
    payload = pack_cuda(bits)
    w = torch.ones(3, 5, device="cuda")
    g = torch.ones(2, 3, device="cuda")
    for fn, args in [
        (pack_cuda, (bits.float(),)), (pack_cuda, (bits.cpu(),)),
        (threshold_pack_cuda, (bits,)), (threshold_pack_cuda, (w.half(),)),
        (unpack_cuda, (payload, -1)), (unpack_cuda, (payload, 17)),
        (unpack_cuda, (payload.int(), 10)), (unpack_cuda, (payload[None], 10)),
        (packed_linear_cuda, (payload, w.half(), 2)),
        (packed_linear_cuda, (payload, w[0], 2)),
        (packed_linear_cuda, (payload, w.cpu(), 2)),
        (packed_linear_cuda, (payload, w, -1)),
        (packed_linear_cuda, (payload, w, 2**62)),
        (packed_linear_dw_cuda, (payload[:1], g, 5)),
        (packed_linear_dw_cuda, (payload, g.double(), 5)),
        (packed_linear_dw_cuda, (payload, g, -1)),
    ]:
        with pytest.raises(RuntimeError):
            fn(*args)


@pytest.mark.parametrize("k", [19, 1031])
def test_capture_on_current_stream(k):
    # Changed input on replay distinguishes captured kernels from stale outputs.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        voltage = torch.full((3, k), -1., device="cuda")
        weight = torch.ones(7, k, device="cuda")
        grad = torch.ones(3, 7, device="cuda")

        def run():
            data = threshold_pack_cuda(voltage)
            bits = unpack_cuda(data, voltage.numel())
            return (packed_linear_cuda(pack_cuda(bits), weight, 3),
                    packed_linear_dw_cuda(data, grad, k))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            forward, dw = run()
        voltage.zero_()
        graph.replay()
        torch.testing.assert_close(forward, torch.full_like(grad, k))
        torch.testing.assert_close(dw, torch.full_like(weight, 3))


def test_device_guard():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible GPUs")
    with torch.cuda.device(0):
        voltage = torch.zeros(3, 11, device="cuda:1")
        weight = torch.ones(7, 11, device="cuda:1")
        grad = torch.ones(3, 7, device="cuda:1")
        data = threshold_pack_cuda(voltage)
        bits = unpack_cuda(data, 33)
        torch.testing.assert_close(pack_cuda(bits), data)
        torch.testing.assert_close(packed_linear_cuda(data, weight, 3),
                                   torch.full_like(grad, 11))
        torch.testing.assert_close(packed_linear_dw_cuda(data, grad, 11),
                                   torch.full_like(weight, 3))
        torch.testing.assert_close(packed_linear_dx_cuda(grad, weight),
                                   torch.full((3, 11), 7., device="cuda:1"))
        with pytest.raises(RuntimeError, match="same device"):
            packed_linear_cuda(data, weight.to("cuda:0"), 3)
        assert torch.cuda.current_device() == 0


def test_cublas_grad_input_views_and_errors():
    g = torch.arange(35, dtype=torch.float32, device="cuda").view(7, 5).t()
    w = torch._neg_view(torch.arange(63, dtype=torch.float32, device="cuda").view(7, 9))
    torch.testing.assert_close(packed_linear_dx_cuda(g, w), g @ w.resolve_neg())
    for a, b in [(g.half(), w), (g[:, :-1], w), (g[0], w), (g.cpu(), w)]:
        with pytest.raises(RuntimeError):
            packed_linear_dx_cuda(a, b)
