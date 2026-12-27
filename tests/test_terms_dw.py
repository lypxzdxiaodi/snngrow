# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA checks for the weight gradient of a sum of packed inputs."""
import pytest
import torch


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


def _compare(ext, terms, shape, co, kernel, stride, padding, dilation=(1, 1),
             groups=1, offset=False):
    rng = torch.Generator().manual_seed(807 + terms)
    n, ci, h, w = shape
    oh, ow = tuple((i + 2*p - (k-1)*d - 1) // s + 1
                   for i, k, s, p, d in zip((h, w), kernel, stride, padding, dilation))
    x = torch.zeros(shape)
    data = []
    for j in range(terms):
        events = torch.rand(shape, generator=rng) < (j+1) / (terms+1)
        events[..., 0, 0] = True  # Force overlap, including all eight terms.
        events[..., -1, -1] = j % 2 == 0
        x += events
        raw = ext.pack_cuda(events.cuda())
        if events.numel() % 8:
            raw[-1] |= 255 ^ ((1 << (events.numel() % 8)) - 1)
        if offset:
            raw = torch.cat((raw[:1], raw))[1:] if j == 0 else torch.stack((raw, raw), 1)[:, 1]
        data.append(raw)
    # Dyadic values keep all sums exactly representable in FP32.
    g = torch.randint(-9, 10, (n, co, oh, ow), generator=rng).float() / 16
    grad = g.cuda()
    if offset:
        grad = torch.cat((grad.flatten()[:1], grad.flatten()))[1:].view_as(grad)
    else:
        grad = grad.to(memory_format=torch.channels_last)
    args = (data, grad, shape, kernel, stride, padding, dilation, groups)
    actual = ext.packed_terms_dw_cuda(*args)
    expected = torch.nn.grad.conv2d_weight(
        x, (co, ci // groups, *kernel), g, stride, padding, dilation, groups)
    assert actual.is_contiguous() and actual.device == grad.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0., atol=0.)


@pytest.mark.parametrize("width", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("kernel,stride", [(3, 1), (3, 2), (1, 2)])
@pytest.mark.parametrize("terms", [2, 7])
def test_sew_tiles(ext, width, kernel, stride, terms):
    _compare(ext, terms, (6, 32, width, width), 16, (kernel,)*2,
             (stride,)*2, (kernel//2,)*2)


@pytest.mark.parametrize("terms", range(2, 9))
def test_terms_overlap_and_group_tail(ext, terms):
    _compare(ext, terms, (3, 9, 5, 7), 15, (2, 3), (2, 1), (1, 3),
             dilation=(1, 3), groups=3, offset=True)


def test_nondefault_stream_and_sliced_storage(ext):
    with torch.cuda.stream(torch.cuda.Stream()):
        _compare(ext, 3, (16, 64, 8, 8), 32, (3, 3), (1, 1), (1, 1))
        _compare(ext, 8, (6, 128, 4, 4), 64, (3, 3), (1, 1), (1, 1))
        _compare(ext, 4, (2, 32, 16, 16), 8, (3, 3), (1, 1), (1, 1), offset=True)


def test_distinct_terms_in_cuda_graph(ext):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        shape = (1, 32, 2, 2)
        data = [torch.zeros(16, device="cuda", dtype=torch.uint8) for _ in range(8)]
        grad = torch.ones((1, 8, 2, 2), device="cuda")
        args = (data, grad, shape, (1, 1), (1, 1), (0, 0), (1, 1), 1)
        ext.packed_terms_dw_cuda(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = ext.packed_terms_dw_cuda(*args)
        for i, payload in enumerate(data, 1):
            payload.fill_(255)
            graph.replay()
            torch.testing.assert_close(result, torch.full_like(result, i * 4.))


def test_raw_validation_and_empty_batch(ext):
    b = torch.ones(1, device="cuda", dtype=torch.uint8)
    g = torch.ones((1, 2, 2, 2), device="cuda")
    args = ([b, b], g, (1, 2, 2, 2), (3, 3), (1, 1), (1, 1), (1, 1), 1)
    empty = ext.packed_terms_dw_cuda([b[:0]] * 2, g[:0], (0, 2, 2, 2), *args[3:])
    torch.testing.assert_close(empty, g.new_zeros(2, 2, 3, 3))
    for i, bad in [(0, []), (0, [b]), (0, [b]*9), (0, [b, b[:0]]),
                   (0, [b, b.bool()]), (0, [b, b.cpu()]), (0, [b, b[None]]),
                   (1, g.half()), (1, g[0]), (1, g[..., :1]), (2, (1, 1, 2)),
                   (3, (0, 3)), (4, (1, 0)), (5, (-1, 1)), (6, (1, 0)), (7, 3)]:
        wrong = list(args)
        wrong[i] = bad
        with pytest.raises(RuntimeError):
            ext.packed_terms_dw_cuda(*wrong)
