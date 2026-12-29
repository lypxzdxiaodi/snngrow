# SPDX-License-Identifier: Apache-2.0
"""Stride-sensitive cuBLAS dX paths for channels-last and broadcast gradients."""
import pytest
import torch


@pytest.fixture(scope="module")
def ops():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


def values(*shape, device="cuda"):
    return torch.randint(-8, 9, shape, device=device).float() / 16


def matrix(rows, cols, layout):
    if layout == "transposed":
        return values(cols, rows + 3)[:, 1:rows + 1].t()
    if layout == "padded":
        return values(rows, cols + 2)[:, 1:cols + 1]
    if layout == "sliced":
        return values(rows, cols * 2)[:, ::2]
    if layout == "negative":
        return torch._neg_view(values(rows, cols))
    return values(rows, cols)


@pytest.mark.parametrize("layout", ["row", "transposed", "padded", "sliced", "negative"])
@pytest.mark.parametrize("shape", [
    (0, 7, 3, 5, 11), (1, 1, 1, 1, 1), (2, 1, 3, 1, 5),
    (1, 13, 1, 7, 1), (3, 11, 7, 5, 9), (4, 64, 16, 16, 32),
])
def test_pointwise_dx_layouts(ops, layout, shape):
    b, co, h, w, ci = shape
    weight = matrix(co, ci, layout)
    g = values(b, h, w, co)
    if layout == "negative":
        g = torch._neg_view(g)
    ref = (g.resolve_neg() @ weight.resolve_neg()).permute(0, 3, 1, 2)
    grad = g.permute(0, 3, 1, 2)
    kernel = weight[..., None, None]
    dx = ops.pointwise_dx_cuda(grad, kernel)
    torch.testing.assert_close(dx, ref, rtol=0, atol=0)
    if b:
        assert dx.is_contiguous(memory_format=torch.channels_last)
    # The NCHW path needs the opposite BLAS transpose flag for the same W.
    nchw = ops.pointwise_dx_cuda(grad.contiguous(), kernel)
    torch.testing.assert_close(nchw, ref, rtol=0, atol=0)


@pytest.mark.parametrize("m,co,ci", [
    (0, 7, 13), (3, 0, 5), (7, 3, 0), (1, 1, 1), (11, 1, 9),
    (5, 9, 1), (17, 19, 23), (128, 512, 1024),
])
@pytest.mark.parametrize("layout", ["row", "transposed", "negative"])
def test_broadcast_linear_dx(ops, m, co, ci, layout):
    weight = matrix(co, ci, layout)
    row = values(1, co * 2)[:, ::2]
    if layout == "negative":
        row = torch._neg_view(row)
    grad = row.expand(m, co)
    actual = ops.packed_linear_dx_cuda(grad, weight)
    expected = (row.resolve_neg() @ weight.resolve_neg()).expand(m, ci)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()
    if m > 1 and ci:
        actual[0].add_(1)
        torch.testing.assert_close(actual[1:], expected[1:], rtol=0, atol=0)


def test_scalar_loss_gradient(ops):
    grad = torch.ones((), device="cuda").expand(127, 53)
    weight = values(53, 67)
    expected = weight.sum(dim=0).expand(127, 67)
    torch.testing.assert_close(ops.packed_linear_dx_cuda(grad, weight), expected)


def test_captured_blas_views(ops):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        scores = torch.zeros(4, 5, 7, 13, device="cuda")
        weight = torch.ones(17, 13, device="cuda").t()
        row = torch.zeros(1, 13, device="cuda")

        def run():
            return (ops.pointwise_dx_cuda(scores.permute(0, 3, 1, 2), weight[..., None, None]),
                    ops.packed_linear_dx_cuda(row.expand(128, 13), weight))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            conv, linear = run()
        for scale in [2., -1.]:
            scores.fill_(scale)
            row.fill_(-scale)
            graph.replay()
            torch.testing.assert_close(conv, torch.full_like(conv, 13 * scale))
            torch.testing.assert_close(linear, torch.full_like(linear, -13 * scale))


def test_strided_blas_device_guard(ops):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible GPUs")
    with torch.cuda.device(0):
        weight = values(11, 5, device="cuda:1").t()
        scores = values(3, 5, 7, 5, device="cuda:1")
        row = scores[0, 0, :1]
        grad = scores.permute(0, 3, 1, 2)
        conv = ops.pointwise_dx_cuda(grad, weight[..., None, None])
        linear = ops.packed_linear_dx_cuda(row.expand(23, 5), weight)
        torch.testing.assert_close(conv, (scores @ weight).permute(0, 3, 1, 2))
        torch.testing.assert_close(linear, (row @ weight).expand(23, 11))
        with pytest.raises(RuntimeError, match="same CUDA device"):
            ops.pointwise_dx_cuda(grad, weight.to("cuda:0")[..., None, None])
        with pytest.raises(RuntimeError, match="same CUDA device"):
            ops.packed_linear_dx_cuda(row.expand(23, 5), weight.to("cuda:0"))
        assert torch.cuda.current_device() == 0
