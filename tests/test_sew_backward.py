# SPDX-License-Identifier: Apache-2.0
"""Exercise the packed SEW-ADD weight gradient on both sides of tile dispatch."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("streams", [2, 3])
@pytest.mark.parametrize("width", [8, 16, 32])
@pytest.mark.parametrize("kernel,stride", [(3, 1), (3, 2), (1, 2)])
def test_training_tile_matches_narrow_spatial_path(streams, width, kernel, stride):
    backend = pytest.importorskip("snngrow_backend")
    if not hasattr(backend, "packed_terms_dw_cuda"):
        pytest.skip("CUDA extension required")
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(917)
        x = torch.rand((streams, 33, 34, width, width), generator=gen, device="cuda") < .17
        x[1:, :, :17] = x[0:1, :, :17].clone()
        x[:, 0] = False
        x[:, -1] = True
        dy = torch.randn((33, 36, width // stride, width // stride),
                         generator=gen, device="cuda") / width

        def weight_grad(terms, grad):
            return backend.packed_terms_dw_cuda(
                [backend.pack_cuda(t.contiguous()) for t in terms], grad.contiguous(),
                terms.shape[1:], (kernel,) * 2, (stride,) * 2, (kernel // 2,) * 2, (1, 1), 1)

        actual = weight_grad(x, dy)
        # Fewer than 32 channels selects the independent spatial implementation.
        # It assigns the same pixels to the same lanes, so compare the FP32 bits.
        ic = [0, 1, 16, 17, 32, 33]
        oc = [0, 1, 2, 3, 32, 33, 34, 35]
        ref = weight_grad(x[:, :, ic], dy[:, oc])
        assert torch.equal(actual[oc][:, ic].view(torch.int32), ref.view(torch.int32))
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            dense = torch.nn.grad.conv2d_weight(
                x.sum(0, dtype=torch.float32), actual.shape, dy, stride=stride, padding=kernel // 2)
        torch.testing.assert_close(actual, dense, atol=2e-4, rtol=2e-4)
