# SPDX-License-Identifier: Apache-2.0
"""Exact forward checks for the multi-image CIFAR convolution tiles."""
import pytest
import torch


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,side,ci,co,stride", [
    (64, 32, 64, 64, 1),
    (65, 32, 64, 64, 1),
    (64, 32, 64, 68, 1),
    (128, 16, 128, 128, 1),
    (64, 32, 64, 128, 2),
    (64, 16, 128, 256, 2),
    (64, 8, 256, 256, 1),
    (256, 8, 64, 64, 2),
    (64, 4, 512, 512, 1),
])
def test_cifar_canonical_order(ext, dtype, batch, side, ci, co, stride):
    # Split the same packed stream into small batches to exercise the
    # previous kernels. Non-dyadic random filters expose any reassociation.
    op = ext.packed_conv2d_cuda if dtype == torch.float32 else ext.packed_conv2d_amp_cuda
    rng = torch.Generator(device="cuda").manual_seed(719)
    data = torch.randint(256, (batch, ci, side * side // 8), dtype=torch.uint8,
                         device="cuda", generator=rng)
    data[::13].zero_()
    data[1::13].fill_(255)
    data[2::13].zero_()
    data[2::13, :, 0] = 1
    data[2::13, :, -1] = 128
    weight = torch.randn(co, ci, 3, 3, device="cuda", generator=rng).to(dtype)
    args = ((stride, stride), (1, 1), (1, 1), 1)

    def run(raw):
        return op(raw.flatten(), weight, (len(raw), ci, side, side), *args)

    actual = run(data)
    assert actual.shape == (batch, co, side // stride, side // stride)
    for index, piece in enumerate(data.split(32)):
        expected = run(piece)
        got = actual[index * 32:(index + 1) * 32]
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32))


def test_cifar_stream_graph_and_unaligned_fallback(ext):
    with torch.cuda.stream(torch.cuda.Stream()):
        shape = (64, 64, 16, 16)
        data = torch.zeros(64 * 64 * 16 * 2, device="cuda", dtype=torch.uint8)
        weight = torch.randn(64, 64, 3, 3, device="cuda")
        params = (weight, shape, (2, 2), (1, 1), (1, 1), 1)
        ext.packed_conv2d_cuda(data, *params)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = ext.packed_conv2d_cuda(data, *params)
        data.random_(0, 256)
        graph.replay()
        misaligned = torch.cat((data[:1], data))[1:]
        expected = ext.packed_conv2d_cuda(misaligned, *params)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
