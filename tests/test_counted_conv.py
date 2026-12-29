# SPDX-License-Identifier: Apache-2.0
"""Counted SEW-ADD kernels retain the multiplicity of coincident bits."""
import pytest
import torch
from torch.nn import functional as F

from snngrow.experimental import (PackedBasicBlock, PackedConv2d, PackedSpikes,
                                   packed_sigmoid, packed_terms_conv2d)


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


def test_counted_requires_native_for_multiple_terms():
    x = PackedSpikes.from_bool(torch.ones(1, 3, 2, 2, dtype=torch.bool))
    conv = PackedConv2d(3, 8, 1, bias=False)
    with pytest.raises(RuntimeError, match="counted"):
        packed_terms_conv2d([x, x], conv, add_backend="counted")
    torch.testing.assert_close(packed_terms_conv2d([x], conv, add_backend="counted"), conv(x))


@pytest.mark.parametrize("side", [4, 8, 16, 32])
@pytest.mark.parametrize("k,stride", [(1, 1), (1, 2), (3, 1), (3, 2)])
@pytest.mark.parametrize("terms", [2, 3])
def test_counted_tiles_and_offset_fallback(ext, side, k, stride, terms):
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(719)
        shape = (5, 32, side, side)
        x = torch.rand(shape, generator=rng, device="cuda") < .8
        y = torch.rand(shape, generator=rng, device="cuda") < .01
        for t in (x, y):
            t[0].fill_(True)
            t[1].zero_()
            t[2].zero_()
            t[2, :, ::(side - 1), ::(side - 1)] = True
        a, b = ext.pack_cuda(x), ext.pack_cuda(y)
        data = [a, b, a][:terms]
        w = torch.randint(-9, 10, (16, 32, k, k), generator=rng, device="cuda").float() / 16
        params = w, shape, (stride,) * 2, (k // 2,) * 2, (1, 1), 1
        z = ext.packed_counted_cuda(data, *params)
        counts = x.double() * (terms - 1) + y.double()
        ref = F.conv2d(counts, w.double(), stride=stride, padding=k // 2)
        torch.testing.assert_close(z, ref.float(), atol=0, rtol=0)

        # The final stream alone has a one-byte offset. All input addresses
        # have to be checked before a vector load can be selected.
        tail = data[-1]
        data[-1] = tail.new_empty(tail.numel() + 1)[1:].copy_(tail)
        actual = ext.packed_counted_cuda(data, *params)
        torch.testing.assert_close(actual, z, atol=0, rtol=0)


@pytest.mark.parametrize("ci,co", [(32, 8), (64, 24), (96, 64)])
def test_dual_row_boundaries_match_scalar_counts(ext, ci, co):
    # Adjacent shifts include the odd bit in column 31, where the carry
    # crosses a word boundary. Exercise top/bottom zero rows at every tile.
    gen = torch.Generator(device="cuda").manual_seed(1091)
    shape = (2, ci, 32, 32)
    x, y = [torch.rand(shape, device="cuda", generator=gen) < rate for rate in (.5, .85)]
    x[..., :, 3::4] = True
    y[..., 1::2, 3::4] = True
    x[..., 0, :] = False
    y[..., -1, :] = False
    streams = [ext.pack_cuda(t) for t in (x, y)]
    weight = torch.randn(co, ci, 3, 3, generator=gen, device="cuda")
    params = weight, shape, (1, 1), (1, 1), (1, 1), 1
    actual = ext.packed_counted_cuda(streams, *params)
    # Byte offset forces the independent direct FP32 C,R,S FMA oracle.
    streams[1] = streams[1].new_empty(streams[1].numel() + 1)[1:].copy_(streams[1])
    expected = ext.packed_counted_cuda(streams, *params)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("nterms", [3, 8])
def test_counted_ordered_fma(ext, nterms):
    # Channel 0 leaves -3, then three active bits multiply nextafter(1).
    # Fusing the addition retains the exact residual of three FP32 ulps at 1.
    shape = (1, 32, 4, 4)
    t = torch.zeros(shape, device="cuda", dtype=torch.bool)
    t[:, :2] = True
    a = ext.pack_cuda(t)
    extra = torch.zeros_like(a)
    data = [a] * 3 + [extra] * (nterms - 3)
    w = torch.zeros(8, 32, 1, 1, device="cuda")
    w[:, 0] = -1.
    w[:, 1] = 1. + 2. ** -23
    args = shape, (1, 1), (0, 0), (1, 1), 1
    y = ext.packed_counted_cuda(data, w, *args)
    assert torch.equal(y, torch.full_like(y, 3 * 2. ** -23))
    if nterms == 8:
        ones = ext.packed_counted_cuda([a] * 8, w, *args)
        assert torch.equal(ones, torch.full_like(y, 8 * 2. ** -23))
    with pytest.raises(RuntimeError):
        ext.packed_counted_cuda([a, a[:-1]], w, *args)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("side,stride,terms", [(8, 1, 3), (16, 2, 8), (32, 1, 4), (32, 2, 6)])
def test_counted_amp_and_shared_gradients(ext, monkeypatch, dtype, side, stride, terms):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    monkeypatch.setattr(PackedSpikes, "unpack", lambda *_: pytest.fail("dense unpack"))
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(541)
        conv = PackedConv2d(32, 16, 3, padding=1, stride=stride, bias=False, device="cuda")
        v = torch.randn(3, 2, 32, side, side, device="cuda", requires_grad=True)
        x = packed_sigmoid(v)
        other = torch.rand_like(v) < .8
        frozen = PackedSpikes.from_bool(other)
        with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
            y = packed_terms_conv2d([x, x] + [frozen] * (terms - 2), conv, add_backend="counted")
        dy = torch.randint(-4, 5, y.shape, device="cuda").float() / 16
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            dw, dv = torch.autograd.grad(y, (conv.weight, v), dy)
        # Use FP64 for the dense oracle to avoid TF32 accumulation effects.
        counts = (2 * (v.detach() >= 0).double() + (terms - 2) * other.double()).flatten(0, 1)
        counts.requires_grad_()
        w = conv.weight.detach().to(dtype).double().requires_grad_()
        z = F.conv2d(counts, w, padding=1, stride=stride)
        gw, gx = torch.autograd.grad(z, (w, counts), dy.flatten(0, 1).double())
        s = (4 * v.detach()).sigmoid()
        expected = 2 * gx.float().view_as(v) * (1 - s) * s * 4
        torch.testing.assert_close(y, z.float().view_as(y), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(dw, gw.float(), rtol=0, atol=0)
        torch.testing.assert_close(dv, expected, rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("mode", ["torch", "stats", "fused"])
def test_replay_keeps_counted_after_schedule_change(ext, monkeypatch, mode):
    torch.manual_seed(735)
    block = PackedBasicBlock(32, 32, sew="ADD", memory_efficient=True,
                             add_backend="counted", backend="cuda", device="cuda")
    unit = block.first
    unit.bn_mode = mode
    x = PackedSpikes.from_bool(torch.rand(3, 2, 32, 8, 8, device="cuda") < .7)
    counted, calls = ext.packed_counted_cuda, []

    def observe(*args):
        calls.append(len(args[0]))
        return counted(*args)

    monkeypatch.setattr(ext, "packed_counted_cuda", observe)
    _, voltage = unit((x, x, x))
    unit.add_backend = "separate"
    voltage.sum().backward()
    assert calls == [3, 3]
    assert unit.bn.num_batches_tracked.item() == 1
    assert torch.isfinite(unit.conv.weight.grad).all()


@pytest.mark.parametrize("side,stride", [(16, 1), (16, 2), (32, 1), (32, 2)])
@pytest.mark.parametrize("terms", [4, 5, 6, 7, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_many_nibble_counters_and_partial_batch(ext, side, stride, terms, dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(1485 + terms)
        shape = (5, 48, side, side)
        streams = []
        for i in range(terms):
            x = torch.rand(shape, generator=rng, device="cuda") < (.95 if i % 2 else .65)
            x[0].fill_(True)  # maximum count, including eight simultaneous arrivals
            x[1].zero_()
            x[2].zero_()
            x[2, :, 0, -1] = True
            x[2, :, -1, 0] = True
            x[3, :, :, 3::4] = True
            streams.append(ext.pack_cuda(x))
        w = torch.randn(24, 48, 3, 3, device="cuda", dtype=dtype, generator=rng)
        params = w, shape, (stride, stride), (1, 1), (1, 1), 1
        actual = ext.packed_counted_cuda(streams, *params)
        last = streams[-1]
        streams[-1] = last.new_empty(last.numel() + 1)[1:].copy_(last)
        direct = ext.packed_counted_cuda(streams, *params)
        torch.testing.assert_close(actual, direct, rtol=0, atol=0)
