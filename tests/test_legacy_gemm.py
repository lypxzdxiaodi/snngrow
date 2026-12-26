# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the original byte-bool CUTLASS backend."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.base import SpikeTensor
from snngrow.base.nn.functional import linear
from snngrow.base.surrogate.Sigmoid import Sigmoid


@pytest.fixture
def gemm():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend").spike_gemm_cuda


def test_linear_rejects_invalid_inputs_before_launch():
    x = torch.ones(2, 3, dtype=torch.bool)
    w = torch.ones(4, 3)
    with pytest.raises(TypeError, match="SpikeTensor"):
        linear(x.float(), w)
    with pytest.raises(TypeError, match="float32"):
        linear(SpikeTensor(x), w.half())
    with pytest.raises(ValueError, match="in_features"):
        linear(SpikeTensor(x), w.t())
    with pytest.raises(ValueError, match="bias"):
        linear(SpikeTensor(x), w, torch.zeros(1, 4))


@pytest.mark.parametrize("left_bool", [True, False])
@pytest.mark.parametrize("shapes", [
    ((13,), (13,)), ((13,), (13, 5)), ((5, 13), (13,)),
    ((133, 17), (17, 131)), ((2, 3, 5, 7), (7, 4)),
    ((8, 7), (2, 3, 7, 5)), ((7,), (2, 3, 7, 5)),
    ((0, 4), (4, 3)), ((2, 3, 0), (0, 5)), ((2, 7), (7, 0)),
])
def test_gemm(gemm, left_bool, shapes):
    a, b = [torch.randint(-3, 4, shape, device="cuda") for shape in shapes]
    a, b = (a.bool(), b.float()) if left_bool else (a.float(), b.bool())
    torch.testing.assert_close(gemm(a, b), a.float() @ b.float(), rtol=0, atol=0)


def test_invalid_gemm(gemm):
    x = torch.ones(4, 7, dtype=torch.bool, device="cuda")
    w = torch.randn(7, 3, device="cuda")
    for a, b in [(x.float(), w), (x, w.bool()), (x, w.half()),
                 (x[0, 0], w), (x, w[1:]), (x.cpu(), w.cpu()),
                 (x.unsqueeze(0), w.unsqueeze(0)), (x, w.detach().requires_grad_())]:
        with pytest.raises(RuntimeError):
            gemm(a, b)


def test_noncontiguous_and_negative_view(gemm):
    x = torch.randint(2, (7, 5), dtype=torch.bool, device="cuda").t()
    w = torch._neg_view(torch.arange(21, device="cuda", dtype=torch.float32).view(7, 3))
    torch.testing.assert_close(gemm(x, w), x.float() @ w.resolve_neg())


@pytest.mark.parametrize("shape,outputs,bias", [
    ((7,), 1, True), ((4, 7), 1, True), ((3, 2, 7), 5, False),
    ((2, 3, 5, 7), 3, True), ((0, 7), 4, True), ((2, 0), 3, True),
    ((2, 7), 0, True),
])
def test_legacy_linear_gradients(gemm, shape, outputs, bias):
    # Integer coefficients avoid unrelated TF32 precision differences.
    def param(*dims):
        return torch.randint(-3, 4, dims, device="cuda").float().requires_grad_()

    voltage = param(*shape)
    weight = param(shape[-1], outputs).t().detach().requires_grad_()
    b = param(outputs) if bias else None
    args = (voltage, weight, b) if bias else (voltage, weight)
    actual = linear(Sigmoid(spike_out=True)(voltage), weight, b)
    expected = F.linear(Sigmoid(spike_out=False)(voltage), weight, b)
    torch.testing.assert_close(actual, expected)
    upstream = param(*actual.shape).detach()
    for got, want in zip(torch.autograd.grad(actual, args, upstream),
                         torch.autograd.grad(expected, args, upstream)):
        torch.testing.assert_close(got, want)


def test_current_stream(gemm):
    # Replay with changed data also verifies the kernel was captured on the
    # requested stream, which a launch on the default stream would violate.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros(3, 7, device="cuda", dtype=torch.bool)
        w = torch.ones(7, 5, device="cuda")
        gemm(x, w)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = gemm(x, w)
        x.fill_(True)
        graph.replay()
        torch.testing.assert_close(out, torch.full_like(out, 7))


def test_guard_and_cross_device(gemm):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible devices")
    with torch.cuda.device(0):
        x = torch.ones(4, 7, device="cuda:1", dtype=torch.bool)
        w = torch.ones(7, 5, device="cuda:1")
        out = gemm(x, w)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(out, torch.full((4, 5), 7.0, device="cuda:1"))
        with pytest.raises(RuntimeError, match="same"):
            gemm(x, w.to("cuda:0"))
