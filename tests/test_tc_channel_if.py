# SPDX-License-Identifier: Apache-2.0
"""IF writes a single native channel tile while keeping the existing VJP state."""
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires SM80+")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("side,channels", [(8, 64), (16, 128), (32, 64)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("save", [False, True])
def test_native_if_tiles(ext, side, channels, dtype, save):
    rng = torch.Generator(device="cuda").manual_seed(933)
    x = torch.randn(4, 2, channels, side, side, device="cuda", dtype=dtype,
                    generator=rng).transpose(-2, -1)
    # Include a threshold tie, both sides of a channel boundary and bit 15.
    x[0, 0, :, 0, 0] = 0
    x[0, 0, [0, 7, 8, 15, 16, 31, 63], 0, 0] = 1
    x[0, 1, :, -1, -1] = .5
    x[1, 1, :, -1, -1] = .5 - torch.finfo(dtype).eps / 4
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tiles, final, saved = ext.packed_tc_channel_if_cuda(x, save)
        bits, ref_final, ref_saved = ext.packed_tc_if_cuda(x, save)
        shifts = torch.arange(16, device=x.device)
        fire = (bits.int()[:, None] >> shifts[:8]) & 1
        grouped = fire.view(8, channels // 16, 16, side, side)
        words = (grouped << shifts.view(1, 1, 16, 1, 1)).sum(2).short()
        expected = F.pad(words, (1, 1, 1, 1))
    torch.cuda.current_stream().wait_stream(stream)
    assert tiles.is_contiguous() and tiles.dtype == torch.int16
    assert saved.numel() == (x.numel() if save else 0)
    for actual, target in [(tiles, expected), (final, ref_final), (saved, ref_saved)]:
        torch.testing.assert_close(actual, target, rtol=0, atol=0)


def test_native_if_validation(ext):
    shape = (1, 1, 64, 8, 8)
    for dims in (shape[1:], (0, *shape[1:]), (1, 1, 96, 8, 8), (1, 1, 1088, 8, 8),
                 (1, 1, 64, 16, 8), (1, 1, 64, 4, 4), (256, 256, 64, 8, 8)):
        current = torch.zeros((), device="cuda", dtype=torch.float16).expand(dims)
        with pytest.raises(RuntimeError):
            ext.packed_tc_channel_if_cuda(current, True)
    for x in (torch.empty(shape, device="cuda"), torch.empty(shape, dtype=torch.float16)):
        with pytest.raises(RuntimeError):
            ext.packed_tc_channel_if_cuda(x, False)
