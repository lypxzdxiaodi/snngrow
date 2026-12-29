# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import packed_conv2d, packed_sigmoid
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA projection dX")


@pytest.mark.parametrize("batch,ci,co,h,w", [
    (0, 5, 8, 4, 4), (1, 7, 4, 3, 6), (64, 64, 128, 16, 16),
    (128, 128, 256, 8, 8), (256, 256, 512, 4, 4)])
def test_projection_matrix_and_zero_rows(batch, ci, co, h, w):
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(67)
        g = torch.randn(batch, co, h, w, device="cuda", generator=rng)
        filt = torch.randn(ci, co, device="cuda", generator=rng).T[:, :, None, None]
        x = cuda_extension().pointwise_stride2_dx_cuda(g, filt)
        assert x.shape == (batch, ci, 2*h, 2*w)
        sampled = cuda_extension().pointwise_dx_cuda(g, filt)
        torch.testing.assert_close(x[:, :, ::2, ::2], sampled, rtol=0, atol=0)
        assert not x[:, :, 1::2].count_nonzero()
        assert not x[:, :, :, 1::2].count_nonzero()


def test_projection_guards():
    with pytest.raises(RuntimeError, match="NCHW"):
        cuda_extension().pointwise_4x4_dx_cuda(torch.empty(2, 512, 4, 3, device="cuda"),
                                               torch.empty(512, 256, 1, 1, device="cuda"))
    op = cuda_extension().pointwise_stride2_dx_cuda
    w = torch.randn(8, 4, 1, 1, device="cuda")
    with pytest.raises(RuntimeError, match="even width"):
        op(torch.ones(1, 8, 4, 3, device="cuda"), w)
    with pytest.raises(RuntimeError, match="matching"):
        op(torch.ones(1, 7, 4, 4, device="cuda"), w)


@pytest.mark.parametrize("batch", [1, 64, 129, 256])
def test_small_projection_exact_layout(batch):
    with torch.cuda.stream(torch.cuda.Stream()):
        g = torch.randn(batch, 512, 4, 4, device="cuda")
        w = torch.randn(512, 256, 1, 1, device="cuda")
        ext = cuda_extension()
        dx = ext.pointwise_4x4_dx_cuda(g, w)
        product = ext.pointwise_dx_cuda(g.contiguous(memory_format=torch.channels_last), w)
        expected = torch.zeros_like(dx)
        expected[:, :, ::2, ::2] = product
        torch.testing.assert_close(dx, expected, rtol=0, atol=0)


def test_stride_two_autograd_and_odd_fallback():
    for width, ci in ((32, 64), (31, 64), (8, 256)):
        v = torch.zeros(4, 16, ci, width, width, device="cuda", requires_grad=True)
        w = torch.randn(2*ci, ci, 1, 1, device="cuda").round()
        y = packed_conv2d(packed_sigmoid(v), w, stride=2)
        grad = torch.randn_like(y).round()
        dx, = torch.autograd.grad(y, v, grad)
        # The default surrogate at zero has slope 4 * .5 * .5 = 1.
        expected = torch.nn.grad.conv2d_input((64, ci, width, width), w,
                                               grad.flatten(0, 1), stride=2)
        torch.testing.assert_close(dx.flatten(0, 1), expected, rtol=0, atol=0)
