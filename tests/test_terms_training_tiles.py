# SPDX-License-Identifier: Apache-2.0
"""Training tiles must keep the packed representation and the original dW tree."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import PackedConv2d, PackedSpikes, packed_sigmoid, packed_terms_conv2d


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


def _raw(ext, spikes, dy, k, s):
    return ext.packed_terms_dw_cuda(
        [ext.pack_cuda(x) for x in spikes], dy, spikes[0].shape, (k, k),
        (s, s), (k // 2,) * 2, (1, 1), 1)


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("k,s", [(3, 1), (3, 2), (1, 2)])
def test_training_tiles_dyadic(ext, w, k, s):
    rng = torch.Generator(device="cuda").manual_seed(928)
    shape = (33, 34, w, w)
    spikes = [torch.rand(shape, device="cuda", generator=rng) < rate
              for rate in (.01, .6, .99)[:s + 1]]
    for x in spikes:
        x[0].fill_(True)
        x[-1].zero_()
    dy = torch.randint(-4, 5, (33, 36, w // s, w // s), device="cuda", generator=rng).float() / 16
    dy = dy.to(memory_format=torch.channels_last)
    result = _raw(ext, spikes, dy, k, s)
    expected = torch.nn.grad.conv2d_weight(sum(x.double() for x in spikes),
                                           (36, 34, k, k), dy.double(), s, k // 2)
    torch.testing.assert_close(result, expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("w", [8, 16, 32])
@pytest.mark.parametrize("k,s", [(3, 1), (3, 2), (1, 2)])
def test_warp_fold_preserves_every_filter(ext, w, k, s):
    # Appending one silent input channel selects the single-filter spatial
    # kernel. The original filters see identical, unrounded dy values.
    rng = torch.Generator(device="cuda").manual_seed(174)
    shape = (37, 32, w, w)
    spikes = [torch.rand(shape, device="cuda", generator=rng) < rate
              for rate in (.5, .33, .1)[:1 + s]]
    dy = torch.randn((37, 36, w // s, w // s), device="cuda", generator=rng)
    folded = _raw(ext, spikes, dy, k, s)
    padded = [F.pad(x, (0, 0, 0, 0, 0, 1)) for x in spikes]
    spatial = _raw(ext, padded, dy, k, s)
    torch.testing.assert_close(folded, spatial[:, :-1], rtol=0, atol=0)
    assert not spatial[:, -1].count_nonzero().item()


def _ordered_filter(counts, grad, k, s):
    """CPU oracle for one OI filter, matching the original 128-thread spatial kernel."""
    patches = F.unfold(counts[:, None], k, padding=k // 2, stride=s)
    gates = patches.transpose(1, 2).reshape(-1, 4, k * k).int()
    dy = grad.reshape(-1, 4, 1)
    extra = -len(gates) % 128
    gates = F.pad(gates, (0, 0, 0, 0, 0, extra)).reshape(-1, 128, 4, k * k)
    dy = F.pad(dy, (0, 0, 0, 0, 0, extra)).reshape(-1, 128, 4, 1)
    partial = torch.zeros(128, k * k)
    for bits, values in zip(gates, dy):
        for level in (1, 2):
            for j in range(4):
                partial += torch.where((bits[:, j] & level) != 0, values[:, j] * level, 0.)
    lanes = partial.view(4, 32, k * k)
    for distance in (16, 8, 4, 2, 1):
        lanes = lanes[:, :distance] + lanes[:, distance:]
    return (lanes[0] + lanes[1] + lanes[2] + lanes[3]).reshape(k, k)


@pytest.mark.parametrize("w,k,s", [(32, 3, 1), (32, 3, 2), (16, 3, 1),
                                    (16, 3, 2), (8, 3, 1), (8, 1, 2)])
def test_fp32_reduction_order_nondefault_stream(ext, w, k, s):
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(351)
        shape = (35, 32, w, w)
        spikes = [torch.rand(shape, device="cuda", generator=rng) < .6 for _ in range(1 + s)]
        dy = torch.randn((35, 36, w // s, w // s), device="cuda", generator=rng)
        result = _raw(ext, spikes, dy, k, s)
        counts = sum(x[:, -1].float() for x in spikes)
        expected = _ordered_filter(counts.cpu(), dy[:, -1].cpu(), k, s)
        torch.testing.assert_close(result[-1, -1].cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("w,ci,co,s", [
    (32, 64, 72, 1), (16, 128, 128, 1), (8, 256, 256, 1),
    (32, 64, 128, 2), (16, 128, 256, 2), (8, 256, 512, 2),
])
def test_large_batch_matches_four_channel_fallback(ext, dtype, w, ci, co, s):
    # The smaller batches use the same ordered 3x3 adds with four channels
    # per CTA. Slicing the original bit streams changes neither their bits
    # nor their alignment, and avoids comparing different rounding policies.
    shape = (65, ci, w, w)
    rng = torch.Generator(device="cuda").manual_seed(751)
    data = [ext.pack_cuda(torch.rand(shape, device="cuda", generator=rng) < rate)
            for rate in (.01, .6, .9)[:1 + s]]
    weight = torch.randn(co, ci, 3, 3, generator=rng, device="cuda").to(dtype)

    def part(first, last):
        size = ci * w * w // 8
        inputs = [x[first * size:last * size] for x in data]
        return ext.packed_terms_cuda(inputs, weight, (last - first, *shape[1:]),
                                     (s, s), (1, 1), (1, 1), 1)

    actual = part(0, 65)
    expected = torch.cat((part(0, 32), part(32, 65)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("batch", [64, 128, 256])
def test_w32_dense_repeated_add_order(ext, batch, stride):
    """Dense overlapping gates still contribute one rounded add per term."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(135)
        ci, co = 64, 64 * stride
        shape = (batch, ci, 32, 32)
        data = []
        for _ in range(stride + 1):
            spike = torch.rand(shape, device="cuda", generator=rng) < .6
            spike[0].fill_(True)
            # Alternate sparse, full and silent tiles in a single dot
            # product. All terms fire together at a few boundary pixels.
            spike[1, :48].zero_()
            spike[1, 0, ::3, ::31] = True
            spike[1, 16:32].fill_(True)
            spike[-1].zero_()
            data.append(ext.pack_cuda(spike))
        weight = torch.randn(co, ci, 3, 3, device="cuda", generator=rng)

        def run(rows, n):
            return ext.packed_terms_cuda(rows, weight, (n, *shape[1:]),
                                         (stride, stride), (1, 1), (1, 1), 1)

        actual = run(data, batch)
        size = ci * 32 * 32 // 8
        # Compare to the unchanged four-output kernel in bounded chunks.
        for start in range(0, batch, 32):
            expected = run([x[start * size:(start + 32) * size] for x in data], 32)
            assert torch.equal(actual[start:start + 32].view(torch.int32),
                               expected.view(torch.int32))


@pytest.mark.parametrize("stride", [1, 2])
def test_w32_misaligned_final_term_uses_byte_loads(ext, stride):
    rng = torch.Generator(device="cuda").manual_seed(294)
    shape = (64, 32, 32, 32)
    data = [ext.pack_cuda(torch.rand(shape, device="cuda", generator=rng) < .01)
            for _ in range(stride + 1)]
    # A one-element offset still permits scalar reads of every weight.
    storage = torch.randn(64 * stride * 32 * 9 + 1, generator=rng, device="cuda")
    weight = storage[1:].view(64 * stride, 32, 3, 3)

    def run():
        return ext.packed_terms_cuda(data, weight, shape, (stride, stride), (1, 1), (1, 1), 1)

    expected = run()
    unaligned = data[-1].new_empty(data[-1].numel() + 1)[1:]
    unaligned.copy_(data[-1])
    data[-1] = unaligned
    assert torch.equal(run().view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_training_edge_and_graph(ext, dtype, monkeypatch):
    def reject(*args):
        raise AssertionError("unexpected dense spike expansion")

    monkeypatch.setattr(PackedSpikes, "unpack", reject)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        shape = (4, 8, 32, 32, 32)
        layer = PackedConv2d(32, 32, 3, padding=1, bias=False, device="cuda")
        v = torch.randn(shape, device="cuda", requires_grad=True)
        a, b = packed_sigmoid(v), PackedSpikes.from_bool(torch.rand_like(v) < .1)
        dy = torch.randn_like(v) / 128

        def step():
            with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
                y = packed_terms_conv2d((a, b), layer, add_backend="fused")
            return y, torch.autograd.grad(y, (layer.weight, v), dy, retain_graph=True)

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        b._data.zero_()
        graph.replay()
        expected = step()
        torch.testing.assert_close(captured, expected)
        assert all(g.abs().max().item() > 0 for g in expected[1])
