# SPDX-License-Identifier: Apache-2.0
"""Sparse spatial stripes, including receptive fields shared across warps."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sparse_ordered_triple_stripes(dtype):
    ext = pytest.importorskip("snngrow_backend")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        shape = (64, 32, 32, 32)
        gen = torch.Generator(device="cuda").manual_seed(926)
        codes = torch.zeros(shape, device="cuda", dtype=torch.uint8)
        # Empty samples, all-tied stripes with just one active channel,
        # and mixed stripes on both sides of the channel tile boundary.
        codes[1::4, 15, 7::8, 0] = 7
        codes[2::4, 16, 7::8, -1] = 7
        codes[2::4, 15, 7::8, -1] = 3
        codes[2::4, 31, 0, 0] = 4
        codes[3::4, :, 15] = torch.randint(
            8, (16, 32, 32), device="cuda", dtype=torch.uint8, generator=gen)
        data = [ext.pack_cuda((codes & (1 << i)) != 0) for i in range(3)]
        weight = torch.randn(128, 32, 3, 3, device="cuda", generator=gen).to(dtype)
        weight[0].fill_(1)
        args = data, weight, shape, (2, 2), (1, 1), (1, 1), 1
        out = ext.packed_ordered_cuda(*args)
        ref = ext.packed_terms_cuda(*args)
        assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
        assert out[::4].count_nonzero().item() == 0
        assert torch.all(out[1::4, 0, [3, 4, 7, 8, 11, 12, 15], 0] == 3)
        assert torch.all(out[2::4, 0, [3, 4, 7, 8, 11, 12, 15], -1] == 5)
        assert torch.all(out[2::4, 0, 0, 0] == 1)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_optional_one_pass_controls():
    pytest.importorskip("triton")
    ext = pytest.importorskip("snngrow_backend")
    from tools._triple_controls import sum_inputs

    codes = torch.arange(2048, device="cuda").view(2, 32, 32)
    values = [(codes & (1 << i)) != 0 for i in range(3)]
    packed = [ext.pack_cuda(x) for x in values]
    dense = [x.float() for x in values]
    ref = sum(dense)
    assert torch.equal(sum_inputs(packed, codes.shape, packed=True), ref)
    assert torch.equal(sum_inputs(dense, codes.shape, packed=False), ref)
    with pytest.raises(ValueError):
        sum_inputs(packed, (2047,), packed=True)
