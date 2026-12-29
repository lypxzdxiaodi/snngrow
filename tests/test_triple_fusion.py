# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tools.benchmark_triple_fusion import _tiles, make_runners


@pytest.mark.parametrize("tile", [16, 32, 64])
def test_channel_tile_partition(tile):
    assert [i for s in _tiles(tile) for i in range(s.start, s.stop)] == list(range(128))


@pytest.mark.parametrize("tile", [0, 15, 96, 128])
def test_channel_tile_rejects_invalid_sizes(tile):
    with pytest.raises(ValueError, match="filters per tile"):
        _tiles(tile)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tile,steps,batch,reset", [(16, 3, 2, None), (32, 4, 3, .25), (64, 4, 32, 0.)])
@torch.no_grad()
def test_ordered_fusion_matches_eval_and_graph(tile, steps, batch, reset):
    ext = pytest.importorskip("snngrow_backend")
    gen = torch.Generator(device="cuda").manual_seed(926)
    shape = (steps * batch, 64, 32, 32)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        def rand(*dims):
            return torch.rand(*dims, generator=gen, device="cuda")

        packed = tuple(ext.pack_cuda(rand(*shape) < p) for p in (.16, .04, .025))
        case = dict(steps=steps, packed=packed, shape=shape,
                    weight=(rand(128, 64, 3, 3) - .5) / 8,
                    bn=dict(running_mean=rand(128) - .5, running_var=rand(128) + .25,
                            weight=rand(128) + .5, bias=rand(128) - .5, eps=1e-5),
                    cell=dict(v_threshold=1., v_reset=reset))
        runners = make_runners(case, tile)
        ref = runners["separate"]()
        assert ref.shape == (steps * batch * 128 * 32,) and ref.dtype == torch.uint8
        assert torch.equal(ref, runners["fused"]())
        assert torch.equal(ref, runners["tiled"]())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            spikes = runners["tiled"]()
        for payload in packed:
            payload.zero_()
        graph.replay()
        expected = runners["separate"]()
        assert not torch.equal(ref, expected)
        assert torch.equal(expected, spikes)
