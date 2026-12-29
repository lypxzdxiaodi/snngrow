# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tools.profile_sew_backward import main

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("args", [[], ["--micro"], ["--data", "cifar"],
                                   ["--micro", "--baseline", "old.so", "--resume", "best.pt"]])
def test_bad_profile_args(args):
    with pytest.raises(SystemExit):
        main(args)


@cuda
def test_folded_input_on_side_stream_and_graph():
    ext = pytest.importorskip("snngrow_backend")
    from snngrow.experimental.conv import _input_grad

    shape = (128, 256, 8, 8)
    logical = (4, 32, *shape[1:])
    params = ((2, 2), (1, 1), (1, 1), 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.cuda.stream(stream), torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            gen = torch.Generator(device="cuda").manual_seed(928)
            g = torch.randn(128, 512, 4, 4, device="cuda", generator=gen)
            w = torch.randn(512, 256, 3, 3, device="cuda", generator=gen)
            for _ in range(3):
                ext.sew_dx_8x8_cuda(g, w)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                dx = ext.sew_dx_8x8_cuda(g, w)
            for _ in range(3):
                g.normal_(generator=gen)
                w.normal_(generator=gen)
                graph.replay()
                ref = torch.nn.grad.conv2d_input(shape, w, g, *params)
                torch.testing.assert_close(dx, ref, rtol=5e-5, atol=3e-4)
                actual = _input_grad(g, w, logical, shape, params, True)
                torch.testing.assert_close(actual, ref.reshape(logical), rtol=0, atol=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
        stream.synchronize()


@cuda
def test_fold_guards():
    ext = pytest.importorskip("snngrow_backend")
    g = torch.empty(128, 512, 4, 4, device="cuda")
    w = torch.empty(512, 256, 3, 3, device="cuda")
    for a, b in ((g[:32], w), (g, w[:1]), (g.half(), w), (g, w.cpu()),
                 (g.transpose(2, 3), w), (g, w.transpose(2, 3))):
        with pytest.raises(RuntimeError, match="contiguous FP32"):
            ext.sew_dx_8x8_cuda(a, b)


@cuda
@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("reset", [None, 0., -.125])
def test_if4_matches_generic_reverse_time(detach, reset):
    ext = pytest.importorskip("snngrow_backend")
    # An explicit zero final-state cotangent forces the general kernel.
    gen = torch.Generator(device="cuda").manual_seed(928)
    v = torch.randn(4, 3, 17, 5, 7, device="cuda", generator=gen)
    v[:, 0, 0, :, :] = 1.
    g = torch.randn(v.shape, device="cuda", generator=gen)

    def backward(last):
        return ext.temporal_backward_cuda(
            v, None, None, None, None, g, last, False, 1., reset,
            4., detach, True, False, False, False, False)[0]

    torch.testing.assert_close(backward(None), backward(torch.zeros_like(v[0])),
                               rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("w", [8, 16])
def test_packed_projection_multiplicities_and_tail(w):
    ext = pytest.importorskip("snngrow_backend")
    shape = (37, 16, w, w)
    gen = torch.Generator(device="cuda").manual_seed(928)
    x = [torch.rand(shape, device="cuda", generator=gen) < p for p in (.03, .5, .97)]
    dy = torch.randint(-4, 5, (37, 32, w // 2, w // 2), device="cuda",
                       generator=gen).float()
    got = ext.packed_terms_dw_cuda([ext.pack_cuda(t) for t in x], dy, shape,
                                   (1, 1), (2, 2), (0, 0), (1, 1), 1)
    # Small exact integers, including counts two and three.
    expected = torch.einsum("nchw,nohw->oc", sum(t.float() for t in x)[:, :, ::2, ::2], dy)
    assert torch.equal(got[:, :, 0, 0], expected)
