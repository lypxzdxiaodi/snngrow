# SPDX-License-Identifier: Apache-2.0
"""Exact policy keeps the sequence of gated additions on unseen payloads."""
import copy

import pytest
import torch

from snngrow.experimental import (PackedBasicBlock, PackedConv2d, PackedSpikes,
                                   packed_terms_conv2d)


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


def test_ordered_requires_packed_cuda():
    x = PackedSpikes.from_bool(torch.ones(1, 3, 4, 4, dtype=torch.bool))
    conv = PackedConv2d(3, 4, 1, bias=False, backend="reference")
    with pytest.raises(RuntimeError, match="ordered"):
        packed_terms_conv2d((x, x), conv, add_backend="ordered")


@pytest.mark.parametrize("side", (4, 8, 16, 32))
@pytest.mark.parametrize("terms,k,stride", [(2, 3, 1), (3, 3, 2), (3, 1, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ordered_tile_boundaries_and_overlap(ext, side, terms, k, stride, dtype):
    torch.manual_seed(971)
    shape = (65, 32, side, side)
    with torch.cuda.stream(torch.cuda.Stream()):
        w = torch.randn(32, 32, k, k, device="cuda").to(dtype)
        x = torch.rand(shape, device="cuda") < .81
        x[0].fill_(False)
        x[-1].fill_(True)
        x[1, :, :, -1] = True
        a, b = ext.pack_cuda(x), ext.pack_cuda(~x)
        args = w, shape, (stride,) * 2, (k // 2,) * 2, (1, 1), 1
        for data in [[a] * terms, [b] + [a] * (terms - 1)]:
            actual = ext.packed_ordered_cuda(data, *args)
            original = ext.packed_terms_cuda(data, *args)
            assert torch.equal(actual.view(torch.int32), original.view(torch.int32))


@pytest.mark.parametrize("n,side,oc,offset", [(4, 4, 16, 0), (33, 8, 24, 4),
                                               (33, 32, 24, 0), (33, 32, 32, 4),
                                               (33, 32, 32, 1), (33, 32, 32, 0)])
def test_vector_copy_alignment_and_fallback(ext, n, side, oc, offset):
    # Four-byte alignment alone does not permit a 16-byte cp.async.
    shape = n, 32, side, side
    raw = torch.randint(256, (n * 4 * side * side + offset,), device="cuda", dtype=torch.uint8)
    w = torch.randn(oc, 32, 3, 3, device="cuda")
    args = shape, (2, 2), (1, 1), (1, 1), 1
    ref = ext.packed_counted_cuda([raw[offset:].clone()] * 3, w, *args)
    data = [raw[offset:]] * 3
    actual = ext.packed_counted_cuda(data, w, *args)
    assert torch.equal(actual, ref)
    shifted = torch.empty(w.numel() + 1, device="cuda")[1:].view_as(w).copy_(w)
    assert torch.equal(ext.packed_counted_cuda(data, shifted, *args), ref)
    assert torch.equal(ext.packed_ordered_cuda(data, w, *args),
                       ext.packed_terms_cuda(data, w, *args))


@pytest.mark.parametrize("bn_mode", ["fused", "stats", "torch"])
def test_ordered_replay_keeps_policy_and_gradients(ext, bn_mode):
    torch.manual_seed(912)
    block = PackedBasicBlock(32, 32, sew="ADD", memory_efficient=True,
                             backend="cuda", device="cuda")
    x = PackedSpikes.from_bool(torch.rand(4, 8, 32, 16, 16, device="cuda") < .55)

    def run(mode):
        unit = copy.deepcopy(block.first)
        unit.bn_mode = bn_mode
        unit.add_backend = mode
        spikes, voltage = unit((x, x))
        # Backward must still replay the exact forward order.
        unit.add_backend = "counted"
        gradients = torch.autograd.grad(voltage.sum(), tuple(unit.parameters()))
        return (spikes.payload, voltage, *gradients, *unit.bn.buffers())

    torch.testing.assert_close(run("fused"), run("ordered"), rtol=0, atol=0)


@pytest.mark.parametrize("n,ci,oc,rate", [(32, 32, 8, .01), (33, 96, 24, .5),
                                         (64, 64, 64, .8), (129, 64, 16, 1.)])
def test_ordered_full_plane_dual_stream(ext, n, ci, oc, rate):
    # Exercise the two halo words, the 32-channel tile boundary and partial
    # overlap. Non-dyadic weights expose accidental count * weight shortcuts.
    gen = torch.Generator(device="cuda").manual_seed(912)
    shape = (n, ci, 32, 32)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = []
        for edge in (0, -1):
            mask = torch.rand(shape, device="cuda", generator=gen) < rate
            mask[0].zero_()
            mask[0, :, edge, :] = True
            mask[0, :, :, edge] = True
            mask[1].fill_(True)
            data.append(ext.pack_cuda(mask))
        w = torch.randn(oc, ci, 3, 3, device="cuda", generator=gen)
        args = data, w, shape, (1, 1), (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        assert not torch.equal(actual[1], ext.packed_counted_cuda(*args)[1])


@pytest.mark.parametrize("terms", range(3, 9))
@pytest.mark.parametrize("side,stride", [(32, 1), (32, 2), (16, 1), (16, 2)])
def test_ordered_long_residuals_match_gate_bits(ext, terms, side, stride):
    # Includes odd stream counts, first/last columns, incomplete image tiles,
    # and the original split-K tree at 16x16, stride 2 with four or more terms.
    shape = 33, 32, side, side
    gen = torch.Generator(device="cuda").manual_seed(913)
    with torch.cuda.stream(torch.cuda.Stream()):
        xs = []
        for t in range(terms):
            x = torch.rand(shape, device="cuda", generator=gen) < .81
            x[0].zero_()
            x[1].fill_(True)
            x[-1].zero_()
            x[-1, :, t::8, 0 if t % 2 else -1] = True
            xs.append(ext.pack_cuda(x))
        co = 256 if (side, stride, terms) == (16, 2, 3) else 64
        w = torch.randn(co, 32, 3, 3, device="cuda", generator=gen)
        args = xs, w, shape, (stride, stride), (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("side,stride,terms,offset", [
    (32, 1, 2, 4), (32, 1, 3, 4), (32, 2, 5, 4), (16, 1, 7, 2),
    (16, 2, 3, 0), (16, 2, 3, 2), (16, 2, 8, 2),
])
def test_ordered_mixed_precision_replay(ext, dtype, side, stride, terms, offset):
    # A two-byte offset is valid for the new 16-bit split-K loads, but must
    # bypass the three-stream path that consumes packed pairs of rows.
    shape = 33, 32, side, side
    device = "cuda"
    with torch.cuda.stream(torch.cuda.Stream()):
        size = 33 * 32 * side * side // 8
        xs = [torch.zeros(size + offset, device=device, dtype=torch.uint8)[offset:]
              for _ in range(terms)]
        co = 256 if (side, stride, terms) == (16, 2, 3) else 64
        w = torch.randn(co, 32, 3, 3, device=device).to(dtype)
        args = xs, w, shape, (stride, stride), (1, 1), (1, 1), 1
        ext.packed_ordered_cuda(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = ext.packed_ordered_cuda(*args)
        for value in (0xff, 0x00):
            for i, x in enumerate(xs):
                x.fill_(value if i % 2 == 0 else 0x81)
            graph.replay()
            expected = ext.packed_terms_cuda(*args)
            assert torch.equal(result.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n,oc", [(64, 128), (63, 128), (65, 136)])
def test_ordered_three_planes_replay(ext, dtype, n, oc):
    # The second and third cases exercise the short-grid and filter tails.
    # Every replay changes the overlap. A warp may only skip a plane when
    # no output in the warp can see any of its active bits.
    shape = n, 64, 32, 32
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(914)
        w = torch.randn(oc, 64, 3, 3, device="cuda", generator=gen).to(dtype)
        xs = [torch.zeros(n * 64 * 128, device="cuda", dtype=torch.uint8)
              for _ in range(3)]
        args = xs, w, shape, (2, 2), (1, 1), (1, 1), 1
        ext.packed_ordered_cuda(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = ext.packed_ordered_cuda(*args)
        for rate in (0., .82, .01, 1.):
            for t, dst in enumerate(xs):
                mask = torch.rand(shape, generator=gen, device="cuda") < rate
                # All eight three-bit patterns and isolated overlap in the
                # last input row/column of an otherwise disjoint sample.
                mask[0].zero_()
                mask[0, 15:17, -1, -1] = True
                mask[1] = ((torch.arange(32, device="cuda") >> t) & 1).bool()
                dst.copy_(ext.pack_cuda(mask).reshape_as(dst))
            graph.replay()
            expected = ext.packed_terms_cuda(*args)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("terms,n,oc", [
    (2, 8, 64), (2, 9, 64), (2, 24, 64),
    (3, 1, 16), (3, 15, 128), (3, 16, 128), (3, 31, 128),
])
def test_ordered_short_batch_dispatch(ext, dtype, terms, n, oc):
    # Include incomplete CTA waves and both sides of the stride-two split.
    shape = n, 64, 32, 32
    stride = (terms - 1,) * 2
    gen = torch.Generator(device="cuda").manual_seed(914)
    with torch.cuda.stream(torch.cuda.Stream()):
        xs = [ext.pack_cuda(torch.rand(shape, generator=gen, device="cuda") < rate)
              for rate in (.8, .65, .01)[:terms]]
        w = torch.randn(oc, 64, 3, 3, generator=gen, device="cuda").to(dtype)
        args = xs, w, shape, stride, (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("terms,stride,oc", [(2, 1, 64), (3, 2, 128)])
def test_ordered_warp_overlap_boundaries(ext, dtype, terms, stride, oc):
    # Only one bit per channel. Sweep all rows, including shared halo rows
    # between adjacent warps, and both ends of every 16/32-channel chunk.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(915)
    with torch.cuda.stream(torch.cuda.Stream()):
        n = torch.arange(64, device="cuda")[:, None]
        c = torch.arange(64, device="cuda")[None, :]
        y = (n + c) % 32
        x = (n // 32 + c) % 2 * 31
        counts = 1 + (n + 2 * c) % terms
        xs = []
        for t in range(terms):
            mask = torch.zeros(shape, dtype=torch.bool, device="cuda")
            mask[n, c, y, x] = ((t + c) % terms) < counts
            xs.append(ext.pack_cuda(mask))
        w = torch.randn(oc, 64, 3, 3, generator=gen, device="cuda").to(dtype)
        args = xs, w, shape, (stride, stride), (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("terms,stride,oc", [(2, 1, 64), (3, 2, 128)])
def test_ordered_coincident_chunks(ext, dtype, terms, stride, oc):
    # Repeat values, not pointers. Interleave identical and near-identical
    # tiles so a one-bit difference in the last row still affects dispatch.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(916)
    with torch.cuda.stream(torch.cuda.Stream()):
        mask = torch.rand(shape, device="cuda", generator=gen) < .8
        mask[::4] = False
        mask[1::4] = True
        xs = []
        for t in range(terms):
            x = mask.clone()
            # Exercise each plane, every pass through the shared tile and
            # both endpoints of its channel and row ranges.
            n = torch.arange(0, 48, device="cuda")
            chosen = n[n % terms == t]
            c = (chosen // terms % 4) * 16 + (chosen // (4 * terms) % 2) * 15
            y = chosen // (8 * terms) % 2 * 31
            x[chosen, c, y, 31 - y] = ~x[chosen, c, y, 31 - y]
            xs.append(ext.pack_cuda(x))
        w = torch.randn(oc, 64, 3, 3, generator=gen, device="cuda").to(dtype)
        args = xs, w, shape, (stride, stride), (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("terms,stride,oc", [(2, 1, 64), (3, 2, 128)])
def test_ordered_mixed_stripes_and_channels(ext, dtype, terms, stride, oc):
    # Force different scheduling decisions in adjacent warps and groups.
    # A changed halo bit must also disqualify its neighbour's equality test.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(917)
    with torch.cuda.stream(torch.cuda.Stream()):
        first = torch.rand(shape, device="cuda", generator=gen) < .8
        xs = [ext.pack_cuda(first)]
        for t in range(1, terms):
            x = torch.rand(shape, device="cuda", generator=gen) < .8
            x[:16, :, :24] = first[:16, :, :24]
            x[16:32].view(16, 4, 16, 32, 32)[:, :, :12] = (
                first[16:32].view(16, 4, 16, 32, 32)[:, :, :12])
            x[32:] = first[32:]
            n = torch.arange(32, device="cuda")
            c = (n * 7 + t) % 64
            # Include the last word, and flip distinct terms in triples.
            y = torch.clamp((n % (8 // stride) + 1) * 4 * stride - n // 16, max=31)
            x[n + 32, c, y, n] = ~x[n + 32, c, y, n]
            xs.append(ext.pack_cuda(x))
        w = torch.randn(oc, 64, 3, 3, generator=gen, device="cuda").to(dtype)
        args = xs, w, shape, (stride, stride), (1, 1), (1, 1), 1
        expected = ext.packed_terms_cuda(*args)
        actual = ext.packed_ordered_cuda(*args)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("terms,stride,oc", [(2, 1, 64), (3, 2, 128)])
def test_dense_ordered_dispatch_and_rounding(ext, dtype, terms, stride, oc):
    # Every channel has a non-empty last plane and a disagreement in
    # every row. Altering one channel must switch just its stripe to
    # mixed dispatch. Include both horizontal edges and vertical halos.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(918)
    with torch.cuda.stream(torch.cuda.Stream()):
        masks = [torch.rand(shape, device="cuda", generator=gen) < .8 for _ in range(terms)]
        for x in masks:
            x[..., 0] = True
            x[..., -1] = True
        masks[-1][..., -1] = False
        masks[-1][::2, 15, 7:17] = masks[0][::2, 15, 7:17]
        if terms == 3:
            masks[1][::2, 15, 7:17] = masks[0][::2, 15, 7:17]
        packed = [ext.pack_cuda(x) for x in masks]
        w = torch.randn(oc, 64, 3, 3, device="cuda", generator=gen).to(dtype)
        # A scaled weight or a different accumulation order changes low bits.
        w[:, 1::2] *= 64
        args = packed, w, shape, (stride, stride), (1, 1), (1, 1), 1
        target = ext.packed_terms_cuda(*args)
        result = ext.packed_ordered_cuda(*args)
        assert torch.equal(result.view(torch.int32), target.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_wide_single_matches_ordered_zero_residual(ext, dtype):
    # Empty stripes, halo-only rows and edge bits share a warp ballot.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(918)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.rand(shape, device="cuda", generator=gen) < .8
        x[::2] = False
        x[::2, :, 4::8, 0] = True
        x[::2, :, 3::8, -1] = True
        spikes = ext.pack_cuda(x)
        w = torch.randn(64, 64, 3, 3, device="cuda", generator=gen).to(dtype)
        args = w, shape, (1, 1), (1, 1), (1, 1), 1
        single = ext.packed_conv2d_cuda if dtype == torch.float32 else ext.packed_conv2d_amp_cuda
        actual = single(spikes, *args)
        target = ext.packed_terms_cuda([spikes, torch.zeros_like(spikes)], *args)
        assert torch.equal(actual.view(torch.int32), target.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dual_empty_and_disjoint_replay(ext, dtype):
    # Replay must reclassify each stripe on device. A clear intersection
    # can mean either no contribution or disjoint inputs in that stripe.
    shape = (64, 64, 32, 32)
    gen = torch.Generator(device="cuda").manual_seed(919)
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.zeros(shape, dtype=torch.bool, device="cuda")
        b = torch.zeros_like(a)
        buffers = [ext.pack_cuda(a), ext.pack_cuda(b)]
        w = torch.randn(64, 64, 3, 3, device="cuda", generator=gen).to(dtype)
        args = buffers, w, shape, (1, 1), (1, 1), (1, 1), 1
        ext.packed_ordered_cuda(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = ext.packed_ordered_cuda(*args)

        def check():
            for dst, mask in zip(buffers, (a, b)):
                dst.copy_(ext.pack_cuda(mask))
            graph.replay()
            target = ext.packed_terms_cuda(*args)
            assert torch.equal(result.view(torch.int32), target.view(torch.int32))

        check()
        # Most channels stay empty. Boundary bits also feed the
        # vertical halos in the neighbouring stripe and both K tiles.
        a[:, 31::32, 3::8, 0] = True
        b[:, ::32, 4::8, -1] = True
        check()
        b.copy_(a)
        check()
        b[::2, 31::32, 4::8, 0] = True
        check()
        a.copy_(torch.rand(shape, device="cuda", generator=gen) < .8)
        b.copy_(torch.rand(shape, device="cuda", generator=gen) < .8)
        check()
