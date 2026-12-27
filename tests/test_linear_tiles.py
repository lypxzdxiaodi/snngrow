# SPDX-License-Identifier: Apache-2.0
"""Compare native packed linear tiles with independent CPU results."""
import pytest
import torch


@pytest.fixture(scope="module")
def ops():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


@pytest.mark.parametrize("m,n,k", [
    (256, 256, 512), (128, 512, 1024), (8, 10, 8192),
    (32, 16, 128), (16, 16, 32), (31, 16, 128), (32, 17, 128),
    (32, 16, 127), (3, 7, 1536), (16, 32, 1025),
])
@pytest.mark.parametrize("rate", [0.01, 0.5, 1.0])
def test_linear_tiles(ops, m, n, k, rate):
    rng = torch.Generator().manual_seed(2137)
    x = torch.rand(m, k, generator=rng) < rate
    # Dyadic values make sums exact for both sequential and tree reductions.
    w = torch.randint(-16, 17, (n, k), generator=rng).float() / 64
    g = torch.randint(-16, 17, (m, n), generator=rng).float() / 64
    data = ops.pack_cuda(x.cuda())
    y = ops.packed_linear_cuda(data, w.cuda(), m)
    dw = ops.packed_linear_dw_cuda(data, g.cuda(), k)
    torch.testing.assert_close(y.cpu(), x.float() @ w.t(), rtol=0, atol=0)
    torch.testing.assert_close(dw.cpu(), g.t() @ x.float(), rtol=0, atol=0)


@pytest.mark.parametrize("offset", ["none", "spikes", "floats", "strided"])
def test_fp32_and_alignment(ops, offset):
    rng = torch.Generator().manual_seed(17)
    m, n, k = 64, 48, 512
    x = torch.rand(m, k, generator=rng) < 0.3
    w = torch.randn(n, k, generator=rng) / 8
    g = torch.randn(m, n, generator=rng) / 8
    payload = ops.pack_cuda(x.cuda())
    weight, grad = w.cuda(), g.cuda()

    def shifted(tensor):
        return torch.cat((tensor.new_zeros(1), tensor.flatten()))[1:].view_as(tensor)

    if offset == "spikes":
        payload = shifted(payload)
    elif offset == "floats":
        weight, grad = shifted(weight), shifted(grad)
    elif offset == "strided":
        payload = payload.repeat_interleave(2)[::2]
        weight = weight.repeat_interleave(2, dim=1)[:, ::2]
        grad = grad.t().contiguous().t()

    y = ops.packed_linear_cuda(payload, weight, m)
    dw = ops.packed_linear_dw_cuda(payload, grad, k)
    torch.testing.assert_close(y.cpu(), (x.double() @ w.double().t()).float(),
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw.cpu(), (g.double().t() @ x.double()).float(),
                               atol=1e-5, rtol=1e-5)
    assert torch.equal(y, ops.packed_linear_cuda(payload, weight, m))
    assert torch.equal(dw, ops.packed_linear_dw_cuda(payload, grad, k))


@pytest.mark.parametrize("m,n,k", [(64, 32, 256), (8, 10, 2048)])
def test_tile_graph_replay(ops, m, n, k):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        data = torch.zeros(m * k // 8, device="cuda", dtype=torch.uint8)
        w = torch.ones(n, k, device="cuda")
        g = torch.ones(m, n, device="cuda")
        ops.packed_linear_cuda(data, w, m)
        ops.packed_linear_dw_cuda(data, g, k)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = ops.packed_linear_cuda(data, w, m)
            dw = ops.packed_linear_dw_cuda(data, g, k)
        for mask, count in [(255, 8), (0, 0), (85, 4)]:
            data.fill_(mask)
            graph.replay()
            torch.testing.assert_close(y, torch.full_like(g, k * count // 8))
            expected = torch.full_like(w, m if mask else 0)
            if mask == 85:
                expected[:, 1::2] = 0
            torch.testing.assert_close(dw, expected)
