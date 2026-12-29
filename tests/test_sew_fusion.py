# SPDX-License-Identifier: Apache-2.0
import shutil
import sys

import pytest
import torch

from tools.benchmark_sew_fusion import _errors, _geometry, main, prepare


@pytest.mark.parametrize("shape", [
    (4, 33, 8, 16, 16), (4, 0, 8, 16, 16), (2, 8, 8, 16, 16),
    (4, 2, 0, 16, 16), (4, 2, 8, 16, 8), (4, 32, 128),
])
def test_invalid_if_bn_shape(shape):
    with pytest.raises(ValueError):
        _geometry(shape)


@pytest.mark.parametrize("extra", [
    ["--pairs", "3", "--output", "new.json"], ["--profile", "--pairs", "2"],
    ["--profile", "--output", "new.json"], ["--profile", "--duty", ".99"],
])
def test_invalid_if_bn_cli_before_nvml(extra):
    with pytest.raises(SystemExit):
        main(["--case", "case.pt", "--device-index", "0", *extra])


def test_local_gradient_checks():
    ref = (torch.zeros(8), torch.ones(4), torch.ones(4))
    assert _errors(ref, ref)["dCurrent"]["relative_l2"] is None
    for invalid in (float("nan"), float("inf"), 1.):
        with pytest.raises(AssertionError):
            _errors(ref, (ref[0] + invalid, *ref[1:]))


@pytest.mark.skipif(not (sys.platform == "linux" and shutil.which("nvcc")
                         and torch.cuda.is_available()), reason="requires Linux, CUDA and nvcc")
@pytest.mark.parametrize("n,reset,detach", [(1, None, False), (3, .25, True), (32, 0., False)])
@torch.no_grad()
def test_if_bn_vjp(n, reset, detach):
    pytest.importorskip("snngrow_backend")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        g = torch.Generator(device="cuda").manual_seed(928)
        c = 8

        def rand(*size):
            return torch.randn(size, device="cuda", generator=g)

        bn = dict(weight=rand(c), bias=rand(c), running_mean=rand(c),
                  running_var=rand(c).square(), eps=1e-5)
        cell = dict(v_threshold=1., v_reset=reset, alpha=4., detach_reset=detach)
        x, ds = rand(4, n, c, 16, 16), rand(4, n, c, 16, 16)
        original = ds.clone()
        saved = {k: v.clone() for k, v in bn.items() if torch.is_tensor(v)}
        methods, bits, _ = prepare(x, bn, cell, ds)
        assert bits.dtype == torch.uint8 and bits.numel() == x.numel() // 8
        _errors(methods["separate"](), methods["fused"]())
        assert torch.equal(ds, original)
        assert all(torch.equal(v, bn[k]) for k, v in saved.items())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = methods["fused"]()
        ds.neg_()
        graph.replay()
        _errors(methods["separate"](), out)
        assert torch.equal(ds, -original)
    torch.cuda.current_stream().wait_stream(stream)
