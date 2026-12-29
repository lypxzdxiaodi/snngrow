# SPDX-License-Identifier: Apache-2.0
"""Native count tiles shared by 3x3 convolutions and 1x1 projections."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("packed MMA needs SM80+")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("streams,side", [(2, 8), (3, 8), (2, 16), (3, 32)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_count_tiles_and_both_consumers(ext, streams, side, dtype):
    gen = torch.Generator(device="cuda").manual_seed(932)
    shape = (2, 64, side, side)
    # Construct LSB-first NCHW payloads independently of the backend packer.
    masks = torch.randint(0, 2, (streams, *shape), device="cuda", generator=gen,
                          dtype=torch.uint8)
    masks[:, 0].zero_()
    masks[:, 0, [0, 15, 16, 31, 32, 63], [0, 0, -1, -1, 1, 2], [0, -1, 0, -1, 2, 1]] = 1
    masks[:, 1, :, 0, 0] = 1  # All carry bits set, including the sign bit.
    shift = torch.arange(16, device="cuda")
    packed = (masks.view(streams, -1, 8).long() << shift[:8]).sum(-1).byte()
    data = list(packed.unbind())
    data[0] = F.pad(data[0], (1, 0))[1:]  # unaligned byte offset
    data[1] = data[1].repeat_interleave(2)[::2]  # non-contiguous
    tiles = ext.packed_tc_tiles_cuda(data, shape)

    count = masks.sum(0)
    groups = count.view(2, 4, 16, side, side)
    word = ((groups & 1) | ((groups >> 1) << 16)) << shift.view(1, 1, 16, 1, 1)
    expected = F.pad(word.sum(2).int(), (1, 1, 1, 1))
    torch.testing.assert_close(tiles, expected, rtol=0, atol=0)

    # Integer products and sums fit exactly in FP32. Test both projections
    # and halo reads using one immutable buffer for all four consumers.
    with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
        for k in (3, 1):
            weight = torch.randint(-3, 4, (64, 128, k, k), device="cuda",
                                   generator=gen).to(dtype).transpose(0, 1)
            for stride in (1, 2):
                out = ext.packed_tc_from_tiles_cuda(tiles, weight, stride)
                ref = F.conv2d(count.float(), weight.float(), stride=stride, padding=k // 2)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(tiles, expected, rtol=0, atol=0)


def test_tile_validation(ext):
    shape = (1, 64, 8, 8)
    bits = torch.zeros(512, dtype=torch.uint8, device="cuda")
    pair = [bits, bits]
    for data, size in (
            ([], shape), ([bits], shape), ([bits] * 4, shape),
            ([bits, bits[:-1]], shape), ([bits, bits.cpu()], shape),
            ([bits.float(), bits], shape), ([bits.view(2, -1), bits], shape),
            (pair, shape[:3]), (pair, (1, 64, 8, 16)), (pair, (1, 32, 8, 8)),
            (pair, (0, 64, 8, 8)), (pair, (65536, 64, 8, 8)),
            (pair, (4096, 1024, 32, 32))):
        with pytest.raises(RuntimeError):
            ext.packed_tc_tiles_cuda(data, size)

    t = ext.packed_tc_tiles_cuda(pair, shape)
    w = torch.ones(64, 64, 3, 3, device="cuda", dtype=torch.float16)
    for tiles, weight, stride in (
            (t, w, 0), (t, w, 3), (t.cpu(), w, 1), (t.long(), w, 1),
            (t[0], w, 1), (t[:0], w, 1), (t[:, :3], w, 1),
            (t[:, :, :-1], w, 1), (t[:, :, 1:-1, 1:-1], w, 1),
            (t, w.float(), 1), (t, w[0], 1), (t, w[:63], 1),
            (t, w[:, :63], 1), (t, w[:, :, :1], 1), (t, w[:, :, :2, :2], 1)):
        with pytest.raises(RuntimeError):
            ext.packed_tc_from_tiles_cuda(tiles, weight, stride)
