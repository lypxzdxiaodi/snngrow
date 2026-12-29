# SPDX-License-Identifier: Apache-2.0
"""Packed spatial pooling under Dynamo and AOTAutograd."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import (
    PackedGlobalAvgPool2d, PackedGlobalSumPool2d, PackedMaxPool2d, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(not hasattr(torch, "compiler"), reason="requires torch.compile")


@pytest.mark.parametrize("batch", [0, 3])
def test_pool_meta(batch):
    ops = torch.ops.snngrow
    shape = (batch, 3, 5, 9)
    data = torch.empty((batch * 3 * 45 + 7) // 8, dtype=torch.uint8, device="meta")
    params = shape, (3, 3), (2, 2), (1, 1)
    bits = ops.packed_max_pool2d_cuda(data, *params)
    assert bits.shape == ((batch * 3 * 15 + 7) // 8,) and bits.dtype == torch.uint8
    counts = ops.packed_spatial_count_cuda(bits, batch * 3, 15)
    assert counts.shape == (batch * 3,) and counts.dtype == torch.int64
    grad = torch.empty((batch, 3, 1, 1), device="meta", dtype=torch.float64).expand(-1, -1, 3, 5)
    dx = ops.packed_max_pool2d_dx_cuda(data, grad, *params)
    assert dx.shape == shape and dx.dtype == grad.dtype and dx.is_contiguous()


@pytest.mark.parametrize("device,compiler", [("cpu", "aot_eager"), ("cuda", "inductor")])
def test_pool_fullgraph_gradients(device, compiler):
    if device == "cuda" and (not torch.cuda.is_available() or cuda_extension() is None):
        pytest.skip("requires packed CUDA extension")
    backend = "cuda" if device == "cuda" else "reference"
    pool = PackedMaxPool2d(3, stride=2, padding=1, backend=backend)
    average = PackedGlobalAvgPool2d(keepdim=False, backend=backend)
    total = PackedGlobalSumPool2d(keepdim=True, backend=backend)

    def network(x):
        pooled = pool(packed_sigmoid(x, backend=backend))
        return average(pooled), total(pooled), pooled.unpack()

    compiled = torch.compile(network, backend=compiler, fullgraph=True, dynamic=False)
    for offset in (0, 1):
        # Overlapping windows with both all-zero ties and multiple spikes.
        x = torch.arange(3 * 3 * 5 * 9, device=device).reshape(3, 1, 3, 5, 9)
        x = ((x + offset) % 5 - 3).float()
        x[0].fill_(-1.)
        x[1].fill_(1.)
        avg, count, bits = compiled(x.requires_grad_())
        hard = (x >= 0).float().requires_grad_()
        ref = F.max_pool2d(hard.flatten(0, 1), 3, 2, 1).unflatten(0, x.shape[:2])
        torch.testing.assert_close(bits, ref.bool())
        torch.testing.assert_close(avg, ref.mean((-2, -1)))
        torch.testing.assert_close(count, ref.sum((-2, -1), keepdim=True))
        # Each readout must independently preserve the surrogate edge.
        for result, target in ((avg, ref.mean((-2, -1))), (count, ref.sum((-2, -1), keepdim=True))):
            upstream = torch.arange(1, 10, device=device, dtype=x.dtype).reshape_as(result)
            dx, = torch.autograd.grad(result, x, upstream, retain_graph=True)
            gate, = torch.autograd.grad(target, hard, upstream, retain_graph=True)
            s = (x.detach() * 4).sigmoid()
            torch.testing.assert_close(dx, gate * (1 - s) * s * 4)
            assert torch.count_nonzero(dx[0]) and torch.count_nonzero(dx[1])
