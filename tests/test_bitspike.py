# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import PackedSpikes, linear_reference
from snngrow.base.surrogate.Sigmoid import Sigmoid

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('shape', [(), (0,), (1,), (7,), (8,), (9,), (31,),
                                    (32,), (33,), (2, 0, 5), (2, 3, 9)])
def test_roundtrip_and_storage(device, shape):
    torch.manual_seed(13)
    bits = torch.rand(shape, device=device) > 0.5
    packed = PackedSpikes.from_bool(bits)
    assert packed.storage_nbytes == (bits.numel() + 7) // 8
    assert packed.payload.dtype == torch.uint8
    assert torch.equal(packed.unpack(), bits)
    if bits.numel() % 8:
        assert packed.payload[-1].item() >> (bits.numel() % 8) == 0


@pytest.mark.parametrize('device', DEVICES)
def test_bit_order_and_no_storage_alias(device):
    bits = torch.tensor([1, 0, 1, 0, 0, 0, 0, 1, 1], dtype=torch.bool, device=device)
    packed = PackedSpikes.from_bool(bits)
    assert packed.payload.tolist() == [133, 1]
    exported = packed.payload
    exported.zero_()
    bits.zero_()
    assert packed.payload.tolist() == [133, 1]
    raw = torch.tensor([255, 255], dtype=torch.uint8, device=device)
    assert PackedSpikes(raw, (9,)).payload.tolist() == [255, 1]
    assert raw.tolist() == [255, 255]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('n', [0, 1, 7, 8, 9, 33, 67])
def test_boolean_algebra(device, n):
    a = torch.arange(n, device=device) % 2 == 0
    b = torch.arange(n, device=device) % 3 == 0
    pa, pb = PackedSpikes.from_bool(a), PackedSpikes.from_bool(b)
    for actual, expected in [(pa & pb, a & b), (pa | pb, a | b),
                             (pa ^ pb, a ^ b), (~pa, ~a)]:
        assert torch.equal(actual.unpack(), expected)
        if n % 8:
            assert actual.payload[-1].item() >> (n % 8) == 0


def test_noncontiguous_and_rejected_inputs():
    bits = (torch.arange(30).reshape(5, 6) % 3 == 0).t()
    assert not bits.is_contiguous()
    assert torch.equal(PackedSpikes.from_bool(bits).unpack(), bits)
    with pytest.raises(TypeError):
        PackedSpikes.from_bool(torch.tensor([0., 1.]))
    with pytest.raises(ValueError):
        PackedSpikes(torch.zeros(2, dtype=torch.uint8), (3,))
    with pytest.raises(ValueError):
        PackedSpikes(torch.zeros(0, dtype=torch.uint8), (-1,))
    with pytest.raises(TypeError):
        PackedSpikes(torch.zeros(1), (8,))
    with pytest.raises(ValueError):
        PackedSpikes.from_bool(bits) | PackedSpikes.from_bool(bits.t())
    with pytest.raises(TypeError):
        PackedSpikes.from_bool(bits) + PackedSpikes.from_bool(bits)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('shape,n', [((5,), 1), ((3, 9), 4), ((2, 3, 7), 1),
                                    ((2, 0), 3), ((0, 7), 3), ((2, 3), 0)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('use_bias', [False, True])
def test_linear_forward_and_weight_grad(device, shape, n, dtype, use_bias):
    torch.manual_seed(10)
    bits = torch.rand(shape, device=device) > .5
    weight = torch.randn(n, shape[-1], dtype=dtype, device=device, requires_grad=True)
    bias = torch.randn(n, dtype=dtype, device=device, requires_grad=True) if use_bias else None
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_() if use_bias else None
    actual = linear_reference(PackedSpikes.from_bool(bits), weight, bias)
    expected = F.linear(bits.to(dtype), reference_weight, reference_bias)
    torch.testing.assert_close(actual, expected)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(weight.grad, reference_weight.grad)
    if use_bias:
        torch.testing.assert_close(bias.grad, reference_bias.grad)
        assert bias.grad.shape == (n,)


@pytest.mark.parametrize('device', DEVICES)
def test_surrogate_bridge_two_layers(device):
    torch.manual_seed(31)
    x = torch.randn(2, 3, 5, device=device, requires_grad=True)
    w1 = torch.randn(7, 5, device=device, requires_grad=True)
    w2 = torch.randn(1, 7, device=device, requires_grad=True)
    b = torch.randn(1, device=device, requires_grad=True)
    x_ref, w1_ref, w2_ref, b_ref = [t.detach().clone().requires_grad_() for t in (x, w1, w2, b)]
    spike, dense = Sigmoid(spike_out=True), Sigmoid(spike_out=False)
    y = linear_reference(spike(linear_reference(spike(x), w1)), w2, b)
    expected = F.linear(dense(F.linear(dense(x_ref), w1_ref)), w2_ref, b_ref)
    torch.testing.assert_close(y, expected)
    g = torch.randn_like(y)
    y.backward(g)
    expected.backward(g)
    for a, e in zip((x, w1, w2, b), (x_ref, w1_ref, w2_ref, b_ref)):
        assert a.grad is not None
        torch.testing.assert_close(a.grad, e.grad, atol=2e-6, rtol=1e-4)


def test_reference_gradcheck_weights_and_bias():
    bits = torch.tensor([[True, False, True], [False, True, True]])
    packed = PackedSpikes.from_bool(bits)
    w = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda w, b: linear_reference(packed, w, b), (w, b))


def test_reject_numeric_input_and_bad_parameters():
    bits = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(TypeError):
        linear_reference(bits.float(), torch.randn(4, 3))
    with pytest.raises(TypeError):
        linear_reference(bits, torch.randn(4, 3).half())
    with pytest.raises(ValueError):
        linear_reference(bits, torch.randn(4, 2))
    with pytest.raises(ValueError):
        linear_reference(bits, torch.randn(4, 3), torch.randn(1, 4))
    with pytest.raises(ValueError):
        linear_reference(bits, torch.randn(4, 3), torch.randn(4, dtype=torch.float64))


def test_weight_version_check():
    w = torch.randn(4, 3, requires_grad=True)
    y = linear_reference(torch.ones(2, 3, dtype=torch.bool), w)
    with torch.no_grad():
        w.add_(1)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        y.sum().backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA hardware unavailable')
def test_cuda_transfer_and_nondefault_stream():
    bits = torch.rand(3, 13) > .5
    packed = PackedSpikes.from_bool(bits).to('cuda')
    assert torch.equal(packed.to('cpu').unpack(), bits)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        weight = torch.randn(4, 13, device='cuda', requires_grad=True)
        output = linear_reference(packed, weight)
        expected = F.linear(bits.cuda().float(), weight)
        output.sum().backward()
    stream.synchronize()
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize('value', [False, True])
def test_constant_spikes_and_noncontiguous_weight(value):
    bits = torch.full((2, 9), value, dtype=torch.bool)
    weight = torch.randn(9, 3, dtype=torch.float64).t().requires_grad_()
    assert not weight.is_contiguous()
    reference_weight = weight.detach().clone().requires_grad_()
    actual = linear_reference(bits, weight)
    expected = F.linear(bits.double(), reference_weight)
    g = torch.randn(3, 2, dtype=torch.float64).t()
    assert not g.is_contiguous()
    actual.backward(g)
    expected.backward(g)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


def test_only_bias_or_input_requires_grad():
    bits = torch.tensor([[True, False, True]])
    w = torch.randn(1, 3)
    b = torch.zeros(1, requires_grad=True)
    linear_reference(bits, w, b).sum().backward()
    torch.testing.assert_close(b.grad, torch.ones(1))
    x = torch.randn(2, 3, requires_grad=True)
    spiking = Sigmoid(spike_out=True)
    y = linear_reference(spiking(x), w)
    y.sum().backward()
    s = (4 * x.detach()).sigmoid()
    torch.testing.assert_close(x.grad, w.expand_as(x) * 4 * s * (1 - s))


def test_saved_activation_is_packed():
    bits = torch.ones(2, 9, dtype=torch.bool)
    weight = torch.randn(3, 9, requires_grad=True)
    saved = []
    def save(tensor):
        saved.append((tensor.dtype, tuple(tensor.shape)))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
        y = linear_reference(PackedSpikes.from_bool(bits), weight)
        y.sum().backward()
    assert saved == [(torch.uint8, (3,)), (torch.float32, (3, 9))]
