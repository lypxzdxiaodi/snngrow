# SPDX-License-Identifier: Apache-2.0
"""Check the two binary count planes against independent, ordered gates."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ordered_triple_count_stripes(dtype):
    ext = pytest.importorskip("snngrow_backend")
    # This N * O selects the 16-output, two-pixel kernel. Each code is
    # a bit pattern across streams, not an additive count.
    shape = 64, 32, 32, 32
    gen = torch.Generator(device="cuda").manual_seed(925)
    codes = torch.randint(8, shape, generator=gen, device="cuda", dtype=torch.uint8)
    codes[0::4, 0] = 1
    codes[0::4, 1] = 3
    codes[0::4, 2] = 7
    codes[0::4, 3] = 0
    # Entirely tied stripes in one sample, count <= 2 in another.
    codes[1::4] = (codes[1::4] & 1) * 7
    codes[2::4].clamp_(max=6)
    # Halo rows 7, 15, 23 belong to two different four-output-row
    # stripes. Include a triple there and nowhere else in those planes.
    codes[3::4, 15:17] = 1
    codes[3::4, 15:17, 7::8, 0] = 7
    codes[3::4, 15:17, 7::8, -1] = 7
    data = [ext.pack_cuda((codes & (1 << i)) != 0) for i in range(3)]
    w = torch.randn(128, 32, 3, 3, device="cuda", generator=gen).to(dtype)
    # One half-ULP at 1024 rounds away every time. Scaling the weight
    # first would change both the count-two and count-three outputs.
    w[:2].zero_()
    w[:2, 0, 1, 1] = 1024.
    w[0, 1, 1, 1] = w[1, 2, 1, 1] = 2. ** -14
    args = data, w, shape, (2, 2), (1, 1), (1, 1), 1
    actual = ext.packed_ordered_cuda(*args)
    reference = ext.packed_terms_cuda(*args)
    assert (actual[0::4, :2] == 1024.).all()
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
