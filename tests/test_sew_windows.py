# SPDX-License-Identifier: Apache-2.0
"""Packed window gradients on the actual six SEW transition geometries."""
import pytest
import torch

from tools import benchmark_sew_dw
from tools.profile_sew_backward import main as backward


@pytest.mark.parametrize("args", [["--rounds", "0"], ["--device-index", "-1"],
                                  ["--output", "bad.txt"]])
def test_reject_bad_dw_benchmark_before_import_or_nvml(args):
    with pytest.raises(SystemExit):
        benchmark_sew_dw.main(["--baseline", "previous.so", "--output", "dw.json",
                               "--device-index", "0", *args])


def test_profile_cannot_apply_new_fusion_to_prior():
    with pytest.raises(SystemExit):
        backward(["--ifbn", "--baseline", "previous.so", "--resume", "old.pt", "--data", "data"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("s", [1, 2])
@pytest.mark.parametrize("terms", [2, 3])
def test_window_dw_matches_independent_spatial_fold(w, s, terms):
    ext = pytest.importorskip("snngrow_backend")
    ci, co = 2048 // w, 2048 // w * s
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gen = torch.Generator(device="cuda").manual_seed(929)
        shape = (128, ci, w, w)
        xs = [torch.rand(shape, generator=gen, device="cuda") < r
              for r in (.03, .31, .84)[:terms]]
        for x in xs:
            # Force simultaneous hits and exercise top, bottom and bit 31.
            x[::2, :, 0, 0] = True
            x[1::2, :, -1, -1] = True
        dy = torch.randn(128, co, w // s, w // s, device="cuda", generator=gen)
        params = ((3, 3), (s, s), (1, 1), (1, 1), 1)
        data = [ext.pack_cuda(x) for x in xs]

        def dw():
            return ext.packed_terms_dw_cuda(data, dy, shape, *params)

        dw()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = dw()
        ic, oc = [0, ci // 2, ci - 1], [0, 1, co - 1]
        for run in range(2):
            if run:
                # A captured window must be regenerated on every replay.
                data[0].bitwise_not_()
                xs[0].logical_not_()
                dy.neg_()
            graph.replay()
            sub = [ext.pack_cuda(x[:, ic].contiguous()) for x in xs]
            want = ext.packed_terms_dw_cuda(sub, dy[:, oc].contiguous(),
                                            (128, len(ic), w, w), *params)
            assert torch.equal(y[oc][:, ic].view(torch.int32), want.view(torch.int32))
    stream.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stride", [1, 2])
def test_shared_gate_keeps_pixel_order_and_multiplicity(stride):
    """A common gate must never become a shared (reassociated) FP32 sum."""
    ext = pytest.importorskip("snngrow_backend")
    # Four pixels in one load hit the same lane of the 128-way fold.
    # Pairwise summation would lose the last unit. Repeating the first
    # stream three times must also keep low and carry as separate passes.
    shape = (128, 256, 8, 8)
    side = 8 // stride
    grad = torch.zeros((128, 256 * stride, side, side), device="cuda")
    grad[0, :, 0, :4] = grad.new_tensor([2**25, 1, -(2**25), 1])
    full = torch.full((128 * 256 * 8,), 255, dtype=torch.uint8, device="cuda")
    silent = torch.zeros_like(full)
    for k, expected in ((1, 1), (2, 2), (3, 2)):
        # With three streams, the leading term of the carry consumes
        # the low-plane residual before the final +2.
        data = [full.clone() for _ in range(k)] + [silent] * (3 - k)
        dw = ext.packed_terms_dw_cuda(data, grad, shape, (3, 3), (stride,) * 2,
                                      (1, 1), (1, 1), 1)
        assert torch.all(dw[:, :, 1, 1] == expected)
        assert torch.count_nonzero(dw[:, :, 0, :]) == 0
