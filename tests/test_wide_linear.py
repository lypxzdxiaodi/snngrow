# SPDX-License-Identifier: Apache-2.0
"""Exercise the contiguous, wide-feature packed linear forward path."""
import pytest
import torch


@pytest.fixture(scope="module")
def ops():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("m,k,n", [
    (128, 1024, 512), (256, 2048, 1024), (16, 3072, 32),
    (16, 1056, 512), (16, 1023, 512), (17, 1024, 511),
])
def test_wide_linear_exact(ops, m, k, n):
    rng = torch.Generator().manual_seed(881)
    x = torch.rand(m, k, generator=rng) < 0.1
    # A full row, an empty row and isolated bits straddling each 1024 boundary.
    x[0].fill_(True)
    x[1:3].zero_()
    x[2, ::1024] = True
    x[2, 1023::1024] = True
    w = torch.randint(-8, 9, (n, k), generator=rng).float() / 32
    payload = ops.pack_cuda(x.cuda())
    actual = ops.packed_linear_cuda(payload, w.cuda(), m)
    torch.testing.assert_close(actual.cpu(), x.float() @ w.t(), rtol=0, atol=0)


def test_wide_linear_fp32(ops):
    m, k, n = 128, 2048, 512
    rng = torch.Generator().manual_seed(151)
    x = torch.rand(m, k, generator=rng) < 0.5
    w = torch.randn(n, k, generator=rng) / 32
    ref = (x.double() @ w.double().t()).float()
    payload, weight = ops.pack_cuda(x.cuda()), w.cuda()
    y = ops.packed_linear_cuda(payload, weight, m)
    torch.testing.assert_close(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(y, ops.packed_linear_cuda(payload, weight, m))
    # Storage offset one deliberately forces the unaligned fallback.
    shifted = torch.cat((payload[:1], payload))[1:]
    fallback = ops.packed_linear_cuda(shifted, weight, m)
    torch.testing.assert_close(fallback.cpu(), ref, atol=1e-5, rtol=1e-5)


def test_wide_linear_replay(ops):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        data = torch.zeros(128 * 1024 // 8, dtype=torch.uint8, device="cuda")
        weight = torch.ones(512, 1024, device="cuda")
        ops.packed_linear_cuda(data, weight, 128)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = ops.packed_linear_cuda(data, weight, 128)
        for byte, total in [(0x01, 128), (0xff, 1024), (0x00, 0)]:
            data.fill_(byte)
            graph.replay()
            torch.testing.assert_close(y, torch.full_like(y, total))
