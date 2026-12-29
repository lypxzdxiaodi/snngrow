# SPDX-License-Identifier: Apache-2.0
"""Bit-exact checks for native hidden edges in both passes."""
import pytest
import torch

from snngrow.experimental import PackedSpikes, packed_tensor_cores, packed_sigmoid
from snngrow.experimental.resnet import PackedBasicBlock
from snngrow.experimental.tensorcore import _ChannelSpikes, _CHANNEL_LINK


def test_hidden_edge_is_private():
    with pytest.raises(ValueError, match="match_amp"):
        with packed_tensor_cores(native_channels=True):
            pass
    with pytest.raises(TypeError, match="native_channels"):
        with packed_tensor_cores(native_channels=1, match_amp=True):
            pass
    assert _CHANNEL_LINK.get() is None


@pytest.fixture(params=[torch.float16, torch.bfloat16])
def dtype(request):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("packed MMA requires SM80+")
    pytest.importorskip("snngrow_backend")
    return request.param


@pytest.mark.parametrize("width,ci,co,batch", [(8, 64, 128, 1), (16, 128, 64, 3),
                                              (32, 64, 64, 7), (8, 256, 256, 5)])
def test_native_both_passes(dtype, width, ci, co, batch):
    import snngrow_backend as ext
    shape = (batch, ci, width, width)
    gen = torch.Generator(device="cuda").manual_seed(933)
    x = torch.randn(shape, device="cuda", dtype=dtype, generator=gen)
    tiles = ext.packed_tc_channel_if_cuda(x[None], False)[0]
    data = ext.pack_cuda(x >= 1)
    # A halfword offset requires a realignment for paired dWeight loads.
    storage = torch.empty(tiles.numel() + 1, device="cuda", dtype=torch.int16)
    tiles = storage[1:].view_as(tiles).copy_(tiles)
    for dw in [False, True]:
        size = (batch, co, width, width) if dw else (co, ci, 3, 3)
        v = torch.randn(size, device="cuda", dtype=dtype, generator=gen).transpose(2, 3)
        expected = ext.packed_tc_cuda([data], v, shape, 1, dw)
        actual = ext.packed_tc_channel_conv_cuda(tiles, v, dw)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        with pytest.raises(RuntimeError):
            ext.packed_tc_channel_conv_cuda(tiles.float(), v, dw)
        with pytest.raises(RuntimeError):
            ext.packed_tc_channel_conv_cuda(tiles, v[:, :1], dw)


@pytest.mark.parametrize("side,count", [(8, 2), (16, 3), (32, 2)])
def test_counted_tile_weight_gradient(dtype, side, count):
    import snngrow_backend as ext
    torch.manual_seed(933)
    shape = (3, 64, side, side)
    data = [ext.pack_cuda(torch.rand(shape, device="cuda") < .8) for _ in range(count)]
    g = torch.randn((3, 128, side, side), device="cuda", dtype=dtype)
    tiles = ext.packed_tc_tiles_cuda(data, shape)
    ref = ext.packed_tc_cuda(data, g, shape, 1, True)
    actual = ext.packed_tc_channel_conv_cuda(tiles, g, True)
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))


def test_same_bits_and_gradients_with_channel_handoff(dtype):
    torch.manual_seed(933)
    block = PackedBasicBlock(64, 128, stride=2, sew="ADD", device="cuda",
                             memory_efficient=False, backend="cuda", add_backend="ordered")
    for m in (block.first, block.second, block.downsample):
        m.bn_mode = "torch"
    xs = [torch.randn(4, 2, 64, 16, 16, device="cuda", requires_grad=True) for _ in range(3)]

    def run(native):
        edges = tuple(packed_sigmoid(x, backend="cuda") for x in xs)
        saved = []

        def keep(t):
            if t.dtype == torch.int16:
                saved.append(t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            with packed_tensor_cores(match_amp=True, reuse_tiles=True,
                                     native_channels=native) as stats, torch.autocast("cuda", dtype):
                y = block(edges)
        assert all(type(v) is PackedSpikes for v in y)
        grad = torch.autograd.grad([v._carrier for v in y], [*xs, *block.parameters()],
                                   [torch.ones_like(v._carrier) for v in y])
        assert _CHANNEL_LINK.get() is None
        return stats, saved, [*(v._data for v in y), *grad]

    base, old, reference = run(False)
    stats, new, actual = run(True)
    assert not old and len(new) == 1 and new[0].shape == (8, 8, 10, 10)
    assert stats.pop("channel_forwards") == stats.pop("channel_dweights") == 1
    assert base == stats
    for a, b in zip(reference, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    seen = []
    with block.second.register_forward_pre_hook(lambda m, x: seen.append(type(x[0]))):
        with torch.no_grad(), packed_tensor_cores(match_amp=True, native_channels=True) as audit:
            with torch.autocast("cuda", dtype):
                block(tuple(packed_sigmoid(v, backend="cuda") for v in xs))
    assert seen == [PackedSpikes] and "channel_forwards" not in audit


def test_channel_graph_consumes_new_events(dtype):
    import snngrow_backend as ext
    x = torch.zeros((2, 1, 64, 8, 8), device="cuda", dtype=dtype)
    w = torch.ones((64, 64, 3, 3), device="cuda", dtype=dtype)
    g = torch.ones((2, 64, 8, 8), device="cuda", dtype=dtype)

    def run():
        t = ext.packed_tc_channel_if_cuda(x, False)[0]
        return (t, ext.packed_tc_channel_conv_cuda(t, w, False),
                ext.packed_tc_channel_conv_cuda(t, g, True))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tiles, y, dw = run()
        for value in (1., .5, 0.):
            x.fill_(value)
            graph.replay()
            expected = x >= 1
            if value == .5:
                expected[1] = True
            assert torch.equal(_ChannelSpikes(tiles, x.shape, None).unpack(), expected)
            data = [ext.pack_cuda(expected)]
            for out, op, back in [(y, w, False), (dw, g, True)]:
                ref = ext.packed_tc_cuda(data, op, tuple(g.shape), 1, back)
                assert torch.equal(out, ref)
    torch.cuda.current_stream().wait_stream(stream)
