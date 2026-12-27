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
