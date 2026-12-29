# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import PackedIFSequence, PackedPLIFSequence
from snngrow.experimental._backend import cuda_extension


@pytest.mark.skipif(not torch.cuda.is_available() or
                    not hasattr(cuda_extension(), "temporal_backward_cuda"),
                    reason="requires CUDA temporal backward")
@pytest.mark.parametrize("cell_type", [PackedIFSequence, PackedPLIFSequence])
@pytest.mark.parametrize("shape", [(4, 8, 16, 4, 4), (3, 1, 3, 8, 8), (3, 2, 7, 7, 7),
                                   (1, 3, 1, 32, 32), (2, 2, 3, 2, 2, 4)])
@pytest.mark.parametrize("layout", ["pooled", "transpose", "scalar"])
def test_bptt_reads_pooled_gradient(cell_type, shape, layout):
    with torch.cuda.stream(torch.cuda.Stream()):
        cell = cell_type(backend="cuda").cuda()
        x = torch.randn(shape, device="cuda", requires_grad=True)
        state = torch.randn(shape[1:], device="cuda", requires_grad=True)
        scale = torch.randn(shape[2], device="cuda", requires_grad=True)
        ds = torch.randn(shape[:3], device="cuda")
        if layout == "transpose":
            ds = ds.transpose(0, 2).contiguous().transpose(0, 2)
        if layout == "scalar":
            ds = ds.sum().expand_as(ds)
        ds = ds.view(*shape[:3], *([1] * (len(shape) - 3))).expand(shape)
        dv = torch.randn_like(state)
        inputs = (x, state, scale, *cell.parameters())

        def run(grad):
            bits, v = cell(x, state, scale=scale)
            return torch.autograd.grad((bits._carrier, v), inputs, (grad, dv))

        for a, b in zip(run(ds), run(ds.contiguous())):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
