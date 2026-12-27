# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import (PackedAddPair, PackedConv2d, PackedSpikes,
                                   packed_sigmoid, packed_terms_conv2d)
from snngrow.experimental._backend import cuda_extension

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(
    cuda_extension(), "encode_add_pair_cuda"), reason="requires pair transport CUDA kernels")


def check(a, b):
    x, y = PackedSpikes.from_bool(a), PackedSpikes.from_bool(b)
    msg = PackedAddPair.from_spikes(x, y)
    assert msg.shape == tuple(a.shape)
    assert msg.storage_nbytes == (a.numel() + 4) // 5
    first, second = msg.as_terms()
    assert torch.equal(first.payload, (x | y).payload)
    assert torch.equal(second.payload, (x & y).payload)
    assert torch.equal(PackedAddPair.from_spikes(first, second).payload, msg.payload)
    return msg


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (3, 7, 13), (2, 81923)])
def test_pair_layout_and_copy(shape):
    rng = torch.Generator().manual_seed(919)
    a, b = [torch.rand(shape, generator=rng) < .8 for _ in range(2)]
    msg = check(a, b)
    wire = msg.payload
    received = PackedAddPair(wire, shape)
    wire.zero_()
    assert torch.equal(received.payload, msg.payload)
    assert torch.equal(msg.to("cpu").payload, msg.payload)


def test_all_codes_and_endianness():
    data = torch.arange(243, dtype=torch.uint8)
    x, y = PackedAddPair(data, (243, 5)).as_terms()
    vals = torch.arange(243)[:, None] // (3 ** torch.arange(5)) % 3
    assert torch.equal(x.unpack().int() + y.unpack().int(), vals)
    assert torch.equal(PackedAddPair.from_spikes(x, y).payload, data)


def test_no_implicit_gradient_loss_or_invalid_wire_bytes():
    for code, n in [(243, 5), (3, 1), (9, 2), (27, 3), (81, 4)]:
        with pytest.raises(ValueError):
            PackedAddPair(torch.tensor([code], dtype=torch.uint8), (n,))
    with pytest.raises(ValueError):
        PackedAddPair(torch.empty(2, dtype=torch.uint8), (2,))
    with pytest.raises(TypeError):
        PackedAddPair(torch.ones(1), (1,))
    x = packed_sigmoid(torch.randn(3, 5, requires_grad=True))
    with pytest.raises(RuntimeError, match="detached"):
        PackedAddPair.from_spikes(x, x.detach())
    with pytest.raises(ValueError):
        PackedAddPair.from_spikes(x.detach(), x.detach().flatten())


@cuda
def test_cuda_codes_offsets_and_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for n in list(range(41)) + [1019, 131077]:
            a, b = [torch.rand(n) < .8 for _ in range(2)]
            ref = PackedAddPair.from_spikes(*map(PackedSpikes.from_bool, (a, b)))
            msg = check(a.cuda(), b.cuda())
            assert torch.equal(msg.payload.cpu(), ref.payload)
            assert torch.equal(ref.to("cuda").as_terms()[0].unpack().cpu(), a | b)
        op = cuda_extension()
        raw = torch.full((4,), 255, dtype=torch.uint8, device="cuda")[1:]
        assert op.encode_add_pair_cuda(raw, raw, 17).tolist() == [242, 242, 242, 8]
        with pytest.raises(RuntimeError):
            op.decode_add_pair_cuda(raw, 18)
        with pytest.raises(RuntimeError):
            op.encode_add_pair_cuda(raw, raw.cpu(), 17)


@cuda
def test_pair_graph_replay_and_shared_filter_backward():
    with torch.cuda.stream(torch.cuda.Stream()):
        a, b = [PackedSpikes.from_bool(torch.rand(8, 32, 32, 32, device="cuda") < .8)
                for _ in range(2)]
        m = PackedConv2d(32, 32, 3, padding=1, bias=False, backend="cuda").cuda()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            terms = PackedAddPair.from_spikes(a, b).as_terms()
        for flip in (False, True):
            if flip:
                b._data.bitwise_not_()
            graph.replay()
            old, new = [packed_terms_conv2d(t, m, add_backend="ordered") for t in ((a, b), terms)]
            assert torch.equal(old, new)
            grad = torch.randn_like(old)
            g, h = [torch.autograd.grad(y, m.weight, grad)[0] for y in (old, new)]
            assert torch.equal(g, h)


def test_direct_pair_requires_supported_geometry_and_cuda():
    msg = PackedAddPair(torch.zeros((32 ** 3 + 4) // 5, dtype=torch.uint8), (32, 32, 32))
    with pytest.raises(TypeError):
        msg.conv2d(None)
    with pytest.raises(RuntimeError, match="CUDA"):
        msg.conv2d(PackedConv2d(32, 8, 3, padding=1, bias=False))
    for channels, stride, bias in ((12, 1, False), (8, 2, False), (8, 1, True)):
        with pytest.raises(ValueError):
            msg.conv2d(PackedConv2d(32, channels, 3, padding=1, stride=stride, bias=bias))


@cuda
@pytest.mark.parametrize("n", range(6))
@pytest.mark.parametrize("amp", [None, torch.float16, torch.bfloat16])
def test_direct_pair_five_offsets_and_grad(n, amp):
    if amp == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    with torch.cuda.stream(torch.cuda.Stream()):
        shape = (1, n, 32, 32, 32)
        a, b = [PackedSpikes.from_bool(torch.rand(shape, device="cuda") < .8) for _ in range(2)]
        conv = PackedConv2d(32, 24, 3, padding=1, bias=False, device="cuda")
        msg = PackedAddPair.from_spikes(a, a if n == 4 else b)
        with torch.autocast("cuda", dtype=amp or torch.float16, enabled=amp is not None):
            y = msg.conv2d(conv)
            ref = packed_terms_conv2d(msg.as_terms(), conv, add_backend="ordered")
        assert y.dtype == torch.float32 and y.shape == ref.shape
        assert torch.equal(y.view(torch.int32), ref.view(torch.int32))
        grad = torch.randn_like(y).transpose(-1, -2)
        dw, old = (torch.autograd.grad(z, conv.weight, grad)[0] for z in (y, ref))
        assert torch.equal(dw, old)


@cuda
def test_direct_offset_and_graph():
    with torch.cuda.stream(torch.cuda.Stream()):
        shape = (3, 64, 32, 32)
        w = torch.randn(16, 64, 3, 3, device="cuda").transpose(2, 3)
        op = cuda_extension().packed_pair_conv2d_cuda
        n = 3 * 64 * 1024
        data = torch.zeros((n + 4) // 5 + 1, device="cuda", dtype=torch.uint8)[1:]
        for bad in (data[:-1], data.cpu(), data.float()):
            with pytest.raises(RuntimeError):
                op(bad, w, shape)
        with pytest.raises(RuntimeError):
            op(data, w[:15], shape)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = op(data, w, shape)
        for pattern in (0, 121, 242):
            data.fill_(pattern)
            data[-1] = pattern % (3 ** (n % 5))
            graph.replay()
            ref = cuda_extension().packed_ordered_cuda(
                tuple(t._data for t in PackedAddPair(data, shape).as_terms()),
                w, shape, (1, 1), (1, 1), (1, 1), 1)
            assert torch.equal(result.view(torch.int32), ref.view(torch.int32))


def test_prepared_counts_require_valid_detached_inputs():
    a = PackedSpikes.from_bool(torch.zeros(32, 32, 32, dtype=torch.bool))
    prepare = PackedAddPair.prepare_from_spikes
    with pytest.raises(RuntimeError, match="CUDA"):
        prepare(a, a)
    with pytest.raises(ValueError):
        prepare(a.flatten(), a.flatten())
    with pytest.raises(ValueError):
        prepare(a, a.flatten())
    edge = packed_sigmoid(torch.randn(a.shape, requires_grad=True))
    with pytest.raises(RuntimeError, match="detached"):
        prepare(edge, a)


@cuda
@pytest.mark.parametrize("n,ci,co", [(0, 32, 8), (3, 96, 24), (32, 64, 64)])
@pytest.mark.parametrize("amp", [None, torch.float16, torch.bfloat16])
def test_prepared_pair_backward_and_wire(n, ci, co, amp):
    if amp == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    with torch.cuda.stream(torch.cuda.Stream()):
        shape = (1, n, ci, 32, 32)
        x, y = (torch.rand(shape, device="cuda") < .8 for _ in range(2))
        x[..., 3:9, :] = False
        y[..., :16, :] = x[..., :16, :]
        a, b = map(PackedSpikes.from_bool, (x, y))
        indexed = PackedAddPair.prepare_from_spikes(a, b)
        wire = PackedAddPair.from_spikes(a, b)
        assert indexed.storage_nbytes == 2 * a.storage_nbytes + a.storage_nbytes // 64
        conv = PackedConv2d(ci, co, 3, padding=1, bias=False, device="cuda")
        with torch.autocast("cuda", dtype=amp or torch.float16, enabled=amp is not None):
            ref = packed_terms_conv2d([a, b], conv, add_backend="ordered")
            outputs = [indexed.conv2d(conv), wire.prepare().conv2d(conv)]
        grad = torch.randn_like(ref).transpose(-1, -2)
        expected, = torch.autograd.grad(ref, conv.weight, grad)
        for out in outputs:
            assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
            actual, = torch.autograd.grad(out, conv.weight, grad)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@cuda
def test_prepared_pair_graph_rebuilds_stripe_index():
    ext = cuda_extension()
    shape = (3, 32, 32, 32)
    w = torch.randn(8, 32, 3, 3, device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        # Offset views exercise unaligned input handling in the preparation step.
        a, b = (torch.zeros(3 * 4096 + 1, dtype=torch.uint8, device="cuda")[1:]
                for _ in range(2))
        op = ext.prepared_pair_conv2d_cuda
        data = ext.prepare_add_pair_cuda(a, b)
        with pytest.raises(RuntimeError):
            op(data[:-1], w, shape)
        with pytest.raises(RuntimeError):
            ext.prepare_add_pair_cuda(a[1:], b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            output = op(ext.prepare_add_pair_cuda(a, b), w, shape)
        for left, right in ((0, 0), (255, 255), (85, 170), (127, 249)):
            a.fill_(left)
            b.fill_(right)
            graph.replay()
            target = ext.packed_terms_cuda([a, b], w, shape, (1, 1), (1, 1), (1, 1), 1)
            assert torch.equal(output.view(torch.int32), target.view(torch.int32))
