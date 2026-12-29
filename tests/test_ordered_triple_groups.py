# SPDX-License-Identifier: Apache-2.0
"""Exercise the fully active three-plane loop with an explicit FP32 oracle."""

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ordered_triple_channel_groups(dtype):
    ext = pytest.importorskip("snngrow_backend")
    gen = torch.Generator(device="cuda").manual_seed(924)
    shape = 64, 64, 32, 32
    masks = [torch.rand(shape, generator=gen, device="cuda") < .8 for _ in range(3)]
    # Every input channel has a triple overlap and a differing bit on
    # every row. Force the dense loop even in both vertical halo stripes.
    for t, mask in enumerate(masks):
        mask[..., 0] = t == 0
        mask[..., -1] = True

    # Cross four-channel groups and the 16-channel shared-memory boundary.
    # Include the last input channel and both eight-output fragments.
    channels = (0, 3, 4, 7, 8, 15, 16, 31, 32, 63)
    weight = torch.zeros(128, 64, 3, 3, dtype=dtype, device="cuda")
    values = torch.randn(128, len(channels), 3, 3, generator=gen, device="cuda")
    weight[:, channels] = values.to(dtype)
    args = [ext.pack_cuda(x) for x in masks], weight, shape, (2, 2), (1, 1), (1, 1), 1
    actual = ext.packed_ordered_cuda(*args)

    # One rounded addition per spike. This also catches scaling a weight
    # by the spike count instead of repeating the add in bit-plane order.
    outputs = [0, 7, 8, 15, 16, 127]
    taps = weight[outputs].float()
    padded = [F.pad(x, (1, 1, 1, 1)) for x in masks]
    reference = torch.zeros_like(actual[:, outputs])
    for c in channels:
        for r in range(3):
            for s in range(3):
                w = taps[None, :, c, r, s, None, None]
                for x in padded:
                    gate = x[:, c:c + 1, r:r + 32:2, s:s + 32:2]
                    reference.add_(torch.where(gate, w, 0.))
    assert torch.equal(actual[:, outputs].view(torch.int32), reference.view(torch.int32))
