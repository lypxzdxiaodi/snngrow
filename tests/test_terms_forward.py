# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA ADD of packed inputs through a shared filter."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import PackedSpikes


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return pytest.importorskip("snngrow_backend")


def packed(x, offset=False):
    raw = PackedSpikes.from_bool(x).payload
    if offset:
        # Preserve contiguity but make the starting byte unaligned.
        raw = F.pad(raw, (1, 0))[1:]
    return raw


def args(shape, stride, kernel):
    return shape, (stride, stride), (kernel // 2,) * 2, (1, 1), 1


@pytest.mark.parametrize("n,ci,co,h,w,k,s,t", [
    (3, 512, 512, 1, 1, 3, 1, 2),
    (2, 256, 256, 2, 2, 3, 1, 3),
    (2, 256, 512, 2, 2, 3, 2, 4),
    (2, 128, 256, 4, 4, 1, 2, 5),
    (2, 64, 128, 8, 8, 3, 2, 6),
    (2, 64, 64, 8, 8, 3, 1, 2),
    (2, 128, 128, 16, 16, 3, 1, 2),
    (2, 64, 128, 32, 32, 1, 2, 3),
    (2, 64, 64, 32, 32, 3, 1, 2),
    (3, 5, 7, 5, 7, 3, 1, 8),
    (2, 35, 9, 19, 17, 3, 2, 4),
    (3, 3, 5, 1, 79, 3, 1, 7),
    (2, 3, 1, 67, 1, 3, 1, 5),
    (0, 5, 3, 7, 7, 3, 1, 2),
])
def test_terms_forward(ext, n, ci, co, h, w, k, s, t):
    shape = n, ci, h, w
    gen = torch.Generator(device="cuda").manual_seed(721)
    terms = [torch.rand(shape, device="cuda", generator=gen) < .23 for _ in range(t)]
    data = [packed(x, offset=True) for x in terms]
    weight = torch.randint(-8, 9, (co, ci, k, k), device="cuda", generator=gen).float() / 64
    result = ext.packed_terms_cuda(data, weight, *args(shape, s, k))
    # The dyadic reference is exact even when the warp changes the reduction order.
    expected = F.conv2d(sum(x.double() for x in terms), weight.double(), stride=s, padding=k // 2)
    assert result.is_contiguous()
    torch.testing.assert_close(result, expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("n,channels,size,terms,dtype", [
    (6, 64, 32, 2, torch.float32),
    (2, 32, 32, 2, torch.float16),
    (2, 32, 32, 2, torch.bfloat16),
    (16, 256, 8, 6, torch.float32),
    (8, 128, 8, 4, torch.float16),
    (8, 128, 8, 8, torch.bfloat16),
])
def test_shared_row_tiles(ext, n, channels, size, terms, dtype):
    shape = n, channels, size, size
    gen = torch.Generator(device="cuda").manual_seed(193)
    data = []
    total = torch.zeros(shape, device="cuda", dtype=torch.float64)
    rate = .60 if terms == 6 else .23
    for i in range(terms):
        spikes = torch.rand(shape, device="cuda", generator=gen) < rate
        # Maximum multiplicity in every counter. The last sample isolates
        # the two row ends and both sides of each eight-row tile boundary.
        spikes[0].fill_(True)
        spikes[-1].zero_()
        spikes[-1, :, ::8, 0] = True
        spikes[-1, :, 7::8, -1] = i == 0
        total += spikes
        raw = packed(spikes, offset=size == 8)
        if size == 32:
            assert raw.data_ptr() % 4 == 0
        data.append(raw)
    weight = torch.randint(-8, 9, (channels, channels, 3, 3), device="cuda", generator=gen)
    weight = weight.to(dtype) / 64
    actual = ext.packed_terms_cuda(data, weight, *args(shape, 1, 3))
    expected = F.conv2d(total, weight.double(), padding=1)
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("terms,rate", [(4, .01), (5, .6), (6, .6), (7, .9), (8, 1.)])
def test_shared_row_repeated_fp32_order(ext, terms, rate):
    # Isolate four nonzero taps and form the FP32 result in the kernel's
    # channel order. Multiplying by counts or adding doubled weights would
    # round differently even when the exact integer spike counts agree.
    shape = (8, 128, 8, 8)
    gen = torch.Generator(device="cuda").manual_seed(987)
    w = torch.zeros((128, 128, 3, 3), device="cuda")
    w[:, :4, 1, 1] = torch.randn((128, 4), generator=gen, device="cuda")
    terms_bool = []
    for i in range(terms):
        spikes = torch.rand(shape, generator=gen, device="cuda") < rate
        spikes[0] = torch.arange(8, device="cuda") > i
        spikes[1].fill_(True)
        terms_bool.append(spikes)
    expected = torch.zeros(shape, device="cuda")
    for c in range(4):
        for spikes in terms_bool:
            expected.add_(torch.where(spikes[:, c:c + 1], w[None, :, c, 1, 1, None, None], 0.))
    actual = ext.packed_terms_cuda([packed(x) for x in terms_bool], w, *args(shape, 1, 3))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("size,ci,co,k,stride,dtype", [
    (32, 64, 64, 3, 1, torch.float32),
    (32, 64, 128, 3, 2, torch.float16),
    (32, 64, 128, 1, 2, torch.bfloat16),
    (16, 128, 128, 3, 1, torch.float16),
    (16, 128, 256, 3, 2, torch.float32),
    (16, 128, 256, 1, 2, torch.float32),
    (8, 256, 256, 3, 1, torch.float32),
    (8, 256, 512, 3, 2, torch.float16),
    (8, 256, 512, 1, 2, torch.bfloat16),
    (4, 512, 512, 3, 1, torch.float32),
])
def test_large_batch_shared_rows(ext, size, ci, co, k, stride, dtype):
    shape = 32, ci, size, size
    gen = torch.Generator(device="cuda").manual_seed(904)
    total = torch.zeros(shape, device="cuda", dtype=torch.float64)
    data = []
    for i in range(1 + stride):
        x = torch.rand(shape, generator=gen, device="cuda") < .31
        x[0].fill_(True)
        x[-1].zero_()
        x[-1, :, i::8, 0] = True
        x[-1, :, 7::8, -1] = True
        total += x
        raw = packed(x)
        assert raw.data_ptr() % (size // 8 if size >= 16 else 4) == 0
        data.append(raw)
    w = torch.randint(-8, 9, (co, ci, k, k), generator=gen, device="cuda").to(dtype) / 64
    params = args(shape, stride, k)
    expected = F.conv2d(total, w.double(), stride=stride, padding=k // 2).float()
    torch.testing.assert_close(ext.packed_terms_cuda(data, w, *params), expected, rtol=0, atol=0)
    # All source pointers must satisfy the row alignment requirement, even
    # if only the third input has been sliced by one byte.
    data[-1] = F.pad(data[-1], (1, 0))[1:]
    torch.testing.assert_close(ext.packed_terms_cuda(data, w, *params), expected, rtol=0, atol=0)


@pytest.mark.parametrize("size,k,stride", [
    (16, 1, 2), (16, 3, 2), (8, 3, 1), (8, 1, 2), (8, 3, 2), (4, 3, 1),
])
def test_small_maps_unrounded_weights(ext, size, k, stride):
    # 33 samples leaves a single valid image in the final shared tile.
    shape = (33, 128, size, size)
    gen = torch.Generator(device="cuda").manual_seed(905)
    terms = [torch.rand(shape, generator=gen, device="cuda") < .6 for _ in range(1 + stride)]
    for term in terms:
        term[-2].zero_()
        term[-1].fill_(True)
    w = torch.randn((256, 128, k, k), generator=gen, device="cuda") / (128 * k * k) ** .5
    expected = F.conv2d(sum(x.double() for x in terms), w.double(), stride=stride, padding=k // 2)
    # Aligned streams traverse taps in channel order. A sliced stream
    # uses the warp-reduction fallback, with a different FP32 sum order.
    for offset in (False, True):
        data = [packed(x, offset) for x in terms]
        actual = ext.packed_terms_cuda(data, w, *args(shape, stride, k))
        torch.testing.assert_close(actual, expected.float(), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("size", [2, 7, 11])
def test_terms_multiplicity_and_weight_rounding(ext, dtype, size):
    shape = 1, 9, size, size
    data = packed(torch.ones(shape, device="cuda", dtype=torch.bool))
    weight = torch.linspace(-.7, .2, 5 * 9 * 9, device="cuda").reshape(5, 9, 3, 3)
    weight = weight.to(dtype).transpose(-1, -2)
    actual = ext.packed_terms_cuda([data] * 8, weight, *args(shape, 1, 3))
    expected = F.conv2d(torch.full(shape, 8., dtype=torch.double, device="cuda"),
                        weight.double(), padding=1)
    torch.testing.assert_close(actual, expected.float(), atol=2e-5, rtol=1e-5)


def test_terms_graph(ext):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        shape = (2, 8, 9, 11)
        data = [packed(torch.zeros(shape, device="cuda", dtype=torch.bool)) for _ in range(3)]
        weight = torch.ones(5, 8, 3, 3, device="cuda")
        params = args(shape, 2, 3)
        fn = ext.packed_terms_cuda
        fn(data, weight, *params)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn(data, weight, *params)
        for value in data:
            value.fill_(255)
            graph.replay()
            torch.testing.assert_close(result, fn(data, weight, *params))
        assert result.max().item() == 3 * 8 * 9


def test_terms_validation(ext):
    shape = 2, 5, 7, 9
    data = packed(torch.ones(shape, dtype=torch.bool, device="cuda"))
    weight = torch.randn(7, 5, 3, 3, device="cuda")
    valid = [[data, data], weight, *args(shape, 1, 3)]
    for i, bad in [
        (0, [data]), (0, [data] * 9), (0, [data, data[:-1]]),
        (0, [data, data.cpu()]), (0, [data, data.float()]),
        (0, [data, data.repeat_interleave(2)[::2]]),
        (1, weight.double()), (1, weight[:, :, :2]), (1, weight[:, :3]),
        (2, (2, 5, 1 << 31, 9)), (2, (2, 5, 7)), (2, (-1, 5, 7, 9)),
        (3, (1, 2)), (3, (0, 0)), (4, (0, 0)), (5, (2, 2)), (6, 2),
    ]:
        params = valid.copy()
        params[i] = bad
        with pytest.raises(RuntimeError):
            ext.packed_terms_cuda(*params)
