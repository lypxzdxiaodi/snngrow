# SPDX-License-Identifier: Apache-2.0
import shutil
import sys

import pytest
import torch

from tools.benchmark_single_triple import _geometry, main, single_runner
from tools.benchmark_triple_fusion import make_runners


@pytest.mark.parametrize("frames,steps", [(0, 2), (4, 0), (3, 2), (32768, 4), (8, 1.5)])
def test_invalid_single_geometry(frames, steps):
    with pytest.raises(ValueError):
        _geometry((frames, 64, 32, 32), steps)


def test_projection_requires_matching_geometry():
    assert _geometry([128, 64, 32, 32], 4) == 32
    with pytest.raises(ValueError):
        _geometry((128, 32, 32, 32), 4)


@pytest.mark.parametrize("flags", [
    ["--profile", "--output", "not-a-profile.json"],
    ["--profile", "--pairs", "2"],
    ["--pairs", "1", "--output", "out.json"],
    ["--duty", ".99", "--output", "out.json"],
])
def test_profile_excludes_measurements(flags):
    with pytest.raises(SystemExit):
        main(["--device-index", "0", "--case", "case.pt", *flags])


@pytest.mark.skipif(not (sys.platform == "linux" and shutil.which("nvcc")
                         and torch.cuda.is_available()), reason="requires Linux, CUDA and nvcc")
@pytest.mark.parametrize("reset", [None, .25, 0.])
@torch.no_grad()
def test_single_matches_frozen_block_and_replays(reset):
    ext = pytest.importorskip("snngrow_backend")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        gen = torch.Generator(device="cuda").manual_seed(927)
        shape = (64, 64, 32, 32)
        # Force all count classes and make the last column and halo rows
        # consequential even in otherwise empty frames.
        codes = torch.randint(8, shape, dtype=torch.uint8, device="cuda", generator=gen)
        codes[::3] = 0
        codes[::3, 15:17, 7::8, -1] = 7
        codes[1::3] = (codes[1::3] & 1) * 7
        packed = [ext.pack_cuda((codes & (1 << j)) != 0) for j in range(3)]

        def rand(*dims):
            return torch.rand(*dims, generator=gen, device="cuda")

        case = dict(packed=packed, shape=shape, steps=4,
                    weight=(rand(128, 64, 3, 3) - .5) / 8,
                    bn=dict(running_mean=rand(128) - .5, running_var=rand(128) + .25,
                            weight=rand(128) + .5, bias=rand(128) - .5, eps=1e-5),
                    cell=dict(v_threshold=1., v_reset=reset))
        with pytest.raises(ValueError):
            single_runner(dict(case, packed=packed[:2]))
        single = single_runner(case)
        previous = make_runners(case)["fused"]
        ref = previous()
        assert torch.equal(single(), ref)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = single()
        for x in packed:
            x.zero_()
        graph.replay()
        assert torch.equal(out, previous())
        assert not torch.equal(out, ref)
    torch.cuda.current_stream().wait_stream(stream)
