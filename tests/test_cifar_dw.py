# SPDX-License-Identifier: Apache-2.0
"""Packed dW retains the reduction tree used before the CIFAR dispatch."""
import pytest
import torch

from snngrow.experimental import PackedSpikes, packed_conv2d
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="needs packed CUDA")


@pytest.mark.parametrize("w,s,k", [
    (32, 2, 3), (32, 2, 1), (16, 2, 3), (16, 2, 1), (8, 2, 3), (8, 2, 1),
    (32, 1, 3), (16, 1, 3), (8, 1, 3), (4, 1, 3),
])
@pytest.mark.parametrize("n", [16, 35, 64])
def test_packed_gradient_tiles(w, s, k, n):
    with torch.cuda.stream(torch.cuda.Stream()):
        generator = torch.Generator(device="cuda").manual_seed(433 + n)
        x = torch.rand(n, 40, w, w, device="cuda", generator=generator) < .47
        x[::9].zero_()
        x[1::9].fill_(True)
        x[2::9].zero_()
        x[2::9, :, -1, -1] = True
        x[2::9, :, 0, 0] = True
        spikes = PackedSpikes.from_bool(x)
        data = spikes.payload
        offset = torch.empty(data.numel() + 1, device="cuda", dtype=torch.uint8)[1:]
        offset.copy_(data)
        dy = torch.randn(n, 40, w // s, w // s, generator=generator, device="cuda")
        op = cuda_extension().packed_conv2d_dw_cuda
        args = (x.shape, (k, k), (s, s), (k // 2, k // 2), (1, 1), 1)
        # An extra output plane forces the previous reduction tree. For
        # smaller maps also check the unaligned byte fallback.
        prior = op(data, torch.cat([dy, dy[:, :1]], 1), *args)[:40]
        torch.testing.assert_close(op(data, dy, *args), prior, rtol=0, atol=0)
        if w <= 8 or s == 2:
            torch.testing.assert_close(op(offset, dy, *args), prior, rtol=0, atol=0)
        # Exact integer data also cross-checks all horizontal and vertical boundaries.
        dy = dy.round()
        weight = torch.zeros(40, 40, k, k, device="cuda", requires_grad=True)
        current = packed_conv2d(spikes, weight, stride=s, padding=k // 2)
        result, = torch.autograd.grad(current, weight, dy)
        reference = torch.nn.grad.conv2d_weight(x.float(), weight.shape, dy, stride=s,
                                                padding=k // 2)
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_nonfinite_gradient_off_spike_and_graph_replay():
    with torch.cuda.stream(torch.cuda.Stream()):
        op = cuda_extension().packed_conv2d_dw_cuda
        args = ((16, 32, 32, 32), (3, 3), (2, 2), (1, 1), (1, 1), 1)
        data = torch.zeros(16 * 32 * 128, device="cuda", dtype=torch.uint8)
        dy = torch.full((16, 32, 16, 16), float("nan"), device="cuda")
        assert not op(data, dy, *args).count_nonzero().item()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = op(data, dy, *args)
        dy.fill_(1)
        data.view(16, 32, 128)[:, :, -1] = 128
        graph.replay()
        expected = torch.zeros_like(out)
        expected[:, :, 2, 2] = 16
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("w,ci,co,batch", [
    (4, 512, 512, 64), (8, 256, 512, 64), (4, 32, 36, 17), (8, 32, 36, 23),
])
def test_small_maps_exact_warp_reduction(w, ci, co, batch):
    rng = torch.Generator(device="cuda").manual_seed(437)
    shape = (batch, ci, w, w)
    events = torch.rand(shape, device="cuda", generator=rng) < .35
    events[0::7].zero_()
    events[1::7].fill_(True)
    # Include the final source bit of each plane, bit 63 on 8x8 inputs.
    events[2::7].zero_()
    events[2::7, :, -1, -1] = True
    raw = PackedSpikes.from_bool(events).payload
    offset = torch.cat((raw[:1], raw))[1:]
    dy = torch.randn((batch, co, 4, 4, 2), device="cuda", generator=rng)[..., 1]
    # Vary magnitudes within each 8-image reduction stripe so rounding is
    # sensitive to reassociation. A sliced byte buffer forces generic dW.
    dy[1::3].mul_(4096)
    args = (dy, shape, (3, 3), (w // 4,) * 2, (1, 1), (1, 1), 1)
    op = cuda_extension().packed_conv2d_dw_cuda
    got = op(raw, *args)
    ref = op(offset, *args)
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("batch,ci,co", [(17, 40, 36), (64, 64, 128), (256, 256, 256)])
def test_four_input_half_warp_8x8(batch, ci, co):
    # Exercise every bit, especially the two horizontal halo boundaries at
    # the join of neighboring 4-pixel fragments. Keep dY distinct per lane.
    shape = (batch, ci, 8, 8)
    gen = torch.Generator(device="cuda").manual_seed(1114)
    x = torch.rand(shape, generator=gen, device="cuda") < .8
    x[:2].flatten(0, 1)[:64].copy_(torch.eye(64, device="cuda").bool().view(64, 8, 8))
    x[2::7].zero_()
    raw = PackedSpikes.from_bool(x).payload
    dy = torch.randn((batch, co, 8, 8), device="cuda", generator=gen)
    dy[::3].mul_(4096.)
    op = cuda_extension().packed_conv2d_dw_cuda
    args = (shape, (3, 3), (1, 1), (1, 1), (1, 1), 1)
    current = op(raw, dy, *args)
    # co+1 forces the original strip reduction, with identical lane order.
    expected = op(raw, torch.cat((dy, dy[:, :1]), 1), *args)[:co]
    assert torch.equal(current.view(torch.int32), expected.view(torch.int32))

    dy.fill_(float("nan"))
    empty = op(torch.zeros_like(raw), dy, *args)
    assert not torch.count_nonzero(empty).item()


@pytest.mark.parametrize("w", [16, 32])
@pytest.mark.parametrize("n", [17, 65])
def test_neighbor_taps_preserve_individual_add_order(w, n):
    shape = (n, 32, w, w)
    rng = torch.Generator(device="cuda").manual_seed(w + 919)
    x = torch.rand(shape, generator=rng, device="cuda") < .8
    x[:, 0].zero_()
    x[::3, :, 1, ::2] = False
    payload = PackedSpikes.from_bool(x).payload
    dy = torch.randn((n, 36, w, w), device="cuda", generator=rng)
    dy[::2].mul_(2048)
    op = cuda_extension().packed_conv2d_dw_cuda
    args = (dy, shape, (3, 3), (1, 1), (1, 1), (1, 1), 1)
    # An unaligned pointer can change the reduction tree on 16x16.
    # Odd output count selects the earlier aligned tiled reduction.
    actual = op(payload, *args)
    reference = op(payload, torch.cat((dy, dy[:, :1]), 1), *args[1:])[:dy.size(1)]
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
    dy.fill_(float("nan"))
    assert not op(payload, *args)[:, 0].count_nonzero().item()
