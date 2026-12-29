# SPDX-License-Identifier: Apache-2.0
"""Packed MMA uses narrow operands, FP32 accumulation and explicit AMP opt-in."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import (PackedConv2d, PackedSpikes, packed_conv2d,
                                   packed_sigmoid, packed_terms_conv2d)
from snngrow.experimental.tensorcore import packed_tensor_cores


def test_nested_cpu_policy_preserves_reference():
    x = PackedSpikes.from_bool(torch.tensor([[[[True, False], [False, True]]]]))
    w = torch.tensor([[[[.123456]]]], requires_grad=True)
    with packed_tensor_cores() as outer, torch.autocast("cpu", dtype=torch.bfloat16):
        with packed_tensor_cores() as inner:
            y = packed_conv2d(x, w)
    assert outer is not inner and not any(outer.values()) and not any(inner.values())
    torch.testing.assert_close(y, x.unpack().float() * w, rtol=0, atol=0)
    y.sum().backward()
    assert w.grad.item() == 2


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("packed MMA needs SM80+")
    return pytest.importorskip("snngrow_backend")


@pytest.fixture(params=[torch.float16, torch.bfloat16])
def dtype(request, ext):
    return request.param


@pytest.mark.parametrize("side", [8, 16, 32])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("streams", [1, 2, 3])
def test_mma_integer_oracle(ext, dtype, side, stride, streams):
    # Integral operands and short reductions keep the exact result in FP32.
    # Include partial split-K groups, channel boundaries and all four halos.
    gen = torch.Generator(device="cuda").manual_seed(931)
    shape = (3, 64, side, side)
    masks = [torch.rand(shape, device="cuda", generator=gen) < .8 for _ in range(streams)]
    data = []
    for i, mask in enumerate(masks):
        mask[0].zero_()
        mask[0, [0, 31, 32, 63], [0, 0, -1, -1], [0, -1, 0, -1]] = True
        mask[1].fill_(True)
        bits = ext.pack_cuda(mask)
        # Contiguous byte/half views can still start off a word boundary.
        offset = torch.empty(bits.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
        data.append(offset.copy_(bits) if i == 0 else bits)
    count = sum(mask.float() for mask in masks)
    weight = torch.randint(-3, 4, (128, 64, 3, 3), device="cuda", generator=gen).to(dtype)
    weight = weight.transpose(2, 3)
    ow = side // stride
    grad = torch.randint(-3, 4, (3 * 128 * ow * ow + 1,), device="cuda",
                         generator=gen).to(dtype)[1:].view(3, 128, ow, ow)
    with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
        ref = F.conv2d(count, weight.float(), stride=stride, padding=1)
        # A deterministic cuDNN dWeight can still transform the convolution
        # and return non-integral roundoff. Sum exact integer products via
        # im2col instead, keeping the assertion below bit-exact.
        columns = F.unfold(count, 3, padding=1, stride=stride)
        dw = (grad.float().flatten(2) @ columns.transpose(1, 2)).sum(0).view_as(weight)
    torch.testing.assert_close(ext.packed_tc_cuda(data, weight, shape, stride, False),
                               ref, rtol=0, atol=0)
    torch.testing.assert_close(ext.packed_tc_cuda(data, grad, shape, stride, True),
                               dw, rtol=0, atol=0)


@pytest.mark.parametrize("streams,k,stride", [
    (1, 3, 1), (2, 3, 2), (3, 3, 1), (1, 1, 2), (2, 1, 2), (3, 1, 1),
])
def test_packed_amp_edges_and_projection_dx(dtype, streams, k, stride):
    torch.manual_seed(931)
    xs = [torch.randn(2, 1, 64, 8, 8, requires_grad=True, device="cuda")
          for _ in range(streams)]
    terms = [packed_sigmoid(x, backend="cuda") for x in xs]
    conv = PackedConv2d(64, 128, k, stride=stride, padding=k // 2, bias=streams == 1,
                        device="cuda", backend="cuda")
    saved = []

    def save(x):
        saved.append((x.dtype, x.numel()))
        return x

    with packed_tensor_cores() as counts, torch.autocast("cuda", dtype=dtype):
        with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
            y = (conv(terms[0]) if streams == 1 else
                 packed_terms_conv2d(terms, conv, add_backend="ordered"))
    assert saved == [(dtype, conv.weight.numel())] + [(torch.uint8, xs[0].numel() // 8)] * streams
    # Both AMP and the policy end before backward. Saved precision still applies.
    g = torch.randn_like(y) / 16
    y.backward(g)
    assert counts == (dict(forward=1, dweight=1, dinput=1, cublas=0) if k == 3 else
                      dict(forward=0, dweight=0, dinput=0, cublas=1))

    dense = sum((x >= 0).float() for x in xs).flatten(0, 1)
    rounded = conv.weight.detach().to(dtype).float()
    dy = g.flatten(0, 1)
    narrow = dy.to(dtype).float()
    with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
        ref = F.conv2d(dense, rounded, conv.bias, stride, k // 2)
        dw = torch.nn.grad.conv2d_weight(dense, rounded.shape, narrow if k == 3 else dy,
                                         stride, k // 2)
        dx = torch.nn.grad.conv2d_input(dense.shape, rounded, narrow, stride, k // 2)
    torch.testing.assert_close(y.flatten(0, 1), ref, rtol=3e-5, atol=5e-5)
    torch.testing.assert_close(conv.weight.grad, dw, rtol=3e-5, atol=5e-5)
    if conv.bias is not None:
        torch.testing.assert_close(conv.bias.grad, dy.sum((0, 2, 3)))
    for x in xs:
        p = (4 * x.detach()).sigmoid()
        ref = dx.reshape_as(x) * (1 - p) * p * 4
        if k == 1:
            torch.testing.assert_close(x.grad, ref, rtol=2e-5, atol=2e-6)
        else:
            # cuDNN writes dInput to the AMP dtype before widening.
            limit = .001 if dtype == torch.float16 else .008
            assert (x.grad - ref).norm() < limit * ref.norm()


def test_replay_reloads_all_count_planes(ext, dtype):
    shape = (5, 64, 16, 16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        data = [torch.zeros(5 * 64 * 32, device="cuda", dtype=torch.uint8) for _ in range(3)]
        w = torch.ones(64, 64, 3, 3, dtype=dtype, device="cuda")
        grad = torch.ones(5, 64, 8, 8, dtype=dtype, device="cuda")

        def run():
            return (ext.packed_tc_cuda(data, w, shape, 2, False),
                    ext.packed_tc_cuda(data, grad, shape, 2, True))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, dw = run()
        for n in (1, 3, 2, 0):
            for i, bits in enumerate(data):
                bits.fill_(255 if i < n else 0)
            grad.neg_()
            graph.replay()
            assert y[0, 0, 0, 0].item() == 4 * 64 * n
            assert y[-1, -1, -1, -1].item() == 9 * 64 * n
            assert dw[0, 0, 1, 1].item() == 5 * 64 * n * grad[0, 0, 0, 0].item()
            if not n:
                assert not y.count_nonzero() and not dw.count_nonzero()
    stream.synchronize()


def test_mma_rejects_invalid_operands(ext):
    shape = (1, 64, 8, 8)
    bits = torch.zeros(512, device="cuda", dtype=torch.uint8)
    w = torch.ones(64, 64, 3, 3, device="cuda", dtype=torch.float16)
    grad = torch.ones(shape, device="cuda", dtype=torch.float16)
    for data, op, size, stride, dw in (
            ([], w, shape, 1, False), ([bits] * 4, w, shape, 1, False),
            ([bits[:-1]], w, shape, 1, False), ([bits.cpu()], w, shape, 1, False),
            ([bits.float()], w, shape, 1, False), ([bits], w.float(), shape, 1, False),
            ([bits], w, shape, 0, False), ([bits], w, shape[:3], 1, False),
            ([bits], w, (1, 64, 8, 4), 1, False), ([bits], w[:63], shape, 1, False),
            ([bits], grad, shape, 2, True), ([bits], grad, shape, 1, False)):
        with pytest.raises(RuntimeError):
            ext.packed_tc_cuda(data, op, size, stride, dw)
    for bad in (w, w[:63, :, :1, :1], w[:, :, :1, :1].bfloat16()):
        with pytest.raises(RuntimeError):
            ext.packed_tc_point_dx_cuda(grad, bad)


@pytest.mark.parametrize("mode", ["torch", "fused"])
def test_no_incompatible_replay_or_bn_update(ext, mode):
    from snngrow.experimental import PackedConvBNNeuron, PackedIFCell

    conv = PackedConv2d(64, 64, 3, padding=1, bias=False, device="cuda", backend="cuda")
    bn = torch.nn.BatchNorm2d(64, device="cuda")
    block = PackedConvBNNeuron(conv, bn, PackedIFCell(backend="cuda"),
                               bn_mode=mode, memory_efficient=True)
    x = PackedSpikes.from_bool(torch.ones(2, 2, 64, 8, 8, dtype=torch.bool, device="cuda"))
    with packed_tensor_cores(), torch.autocast("cuda", dtype=torch.float16):
        with pytest.raises(RuntimeError, match="memory_efficient=False"):
            block(x)
    assert not bn.num_batches_tracked.item()


def test_layer_benchmark_checks():
    from tools.benchmark_tc_conv import main, _compare

    for args in (["--rounds", "0"], ["--rate", "nan"], ["--rate", "1.1"],
                 ["--device-index", "-1"]):
        with pytest.raises(SystemExit):
            main(["--profile", *args])
    ref = torch.ones(4)
    assert _compare(ref, ref) == 0.
    with pytest.raises(AssertionError):
        _compare(ref, ref * float("nan"))
