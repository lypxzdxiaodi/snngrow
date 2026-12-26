# SPDX-License-Identifier: Apache-2.0
import math

import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (
    PackedSpikes, PackedLinear, PackedConv2d, PackedLIFCell, PackedSigmoid,
    packed_conv2d, packed_linear, packed_sigmoid, conv2d_reference,
)
from snngrow.experimental._backend import cuda_extension


DEVICES = ["cpu"]
if torch.cuda.is_available() and cuda_extension() is not None:
    DEVICES.append("cuda")


@pytest.fixture(autouse=True)
def precision():
    torch.manual_seed(18)
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


def compare(actual, expected, params):
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
    grad = torch.randn_like(expected)
    for a, e in zip(torch.autograd.grad(actual, params, grad),
                    torch.autograd.grad(expected, params, grad)):
        torch.testing.assert_close(a, e, rtol=2e-4, atol=4e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,co,kernel,stride,pad,dilation,groups,bias", [
    ((3, 5, 7), 1, (3, 2), (2, 1), (1, 0), 1, 1, True),
    ((2, 4, 7, 9), 6, (2, 3), 2, (1, 2), (2, 1), 2, False),
    ((2, 3, 3, 6, 5), 6, (3, 3), 1, 1, 1, 3, True),
    ((0, 2, 4, 5), 4, (1, 1), 1, 0, 1, 1, True),
    ((1, 1, 1, 1), 1, (1, 1), 1, 2, 1, 1, True),
])
def test_conv_autograd(device, shape, co, kernel, stride, pad, dilation, groups, bias):
    backend = "cuda" if device == "cuda" else "reference"
    v = torch.randn(*shape[:-2], shape[-1], shape[-2], device=device).transpose(-1, -2)
    v.requires_grad_()
    w = torch.randn(co, shape[-3] // groups, *reversed(kernel), device=device)
    w = w.transpose(-1, -2).requires_grad_()
    b = torch.randn(co, device=device, requires_grad=True) if bias else None
    p = packed_sigmoid(v, backend=backend)
    actual = packed_conv2d(p, w, b, stride, pad, dilation, groups, backend=backend)
    dense = Sigmoid()(v).reshape(math.prod(shape[:-3]), *shape[-3:])
    expected = F.conv2d(dense, w, b, stride, pad, dilation, groups)
    expected = expected.reshape(*shape[:-3], *expected.shape[1:])
    compare(actual, expected, (v, w, b) if bias else (v, w))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,n", [((7,), 1), ((2, 3, 9), 4), ((0, 7), 3),
                                     ((2, 3), 0), ((2, 0), 3), ((5, 2051), 7)])
def test_linear_autograd(device, shape, n):
    if device == "cpu" and shape[-1] > 1000:
        shape = (5, 23)
    v = torch.randn(shape, device=device, requires_grad=True)
    w = torch.randn(n, shape[-1], device=device, requires_grad=True) / 16
    b = torch.randn(n, device=device, requires_grad=True)
    actual = packed_linear(packed_sigmoid(v), w, b)
    compare(actual, F.linear(Sigmoid()(v), w, b), (v, w, b))


@pytest.mark.parametrize("device", DEVICES)
def test_saved_payload_and_safety(device):
    v = torch.tensor([[-1., 0., 1.]] * 3, device=device, requires_grad=True)
    w = torch.ones(2, 3, device=device, requires_grad=True)
    p = packed_sigmoid(v)
    assert p.requires_grad and p.storage_nbytes == 2 and p.payload.tolist() == [182, 1]
    assert p._carrier.untyped_storage().nbytes() == v.element_size()
    assert torch.equal(p.unpack(), v >= 0)
    with pytest.raises(RuntimeError, match="detach"):
        _ = p | p
    assert torch.equal((~p.detach()).unpack(), v < 0)
    with torch.no_grad():
        assert not packed_sigmoid(v).requires_grad
    saved = []
    def capture(t):
        saved.append((t.dtype, tuple(t.shape)))
        return t
    with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
        y = packed_linear(p, w)
    assert saved == [(torch.uint8, (2,)), (torch.float32, (2, 3))]
    with torch.no_grad():
        v.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        y.sum().backward()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reset", [None, 0., -0.25])
@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("decay", [True, False])
def test_temporal_conv_lif_linear(device, reset, detach, decay):
    # Integer multiples of 1/16 keep threshold ties comparable across kernels.
    backend = "cuda" if device == "cuda" else "reference"
    neuron = PackedLIFCell(tau=2., decay_input=decay, v_threshold=0.5, v_reset=reset,
                           detach_reset=detach, alpha=3., backend=backend)
    conv = PackedConv2d(2, 3, 3, padding=1, device=device, backend=backend)
    head = PackedLinear(3 * 4 * 5, 2, device=device, backend=backend)
    with torch.no_grad():
        conv.weight.copy_(torch.randint(-3, 5, conv.weight.shape, device=device) / 16)
        conv.bias.fill_(.125)
    x = torch.randn(3, 2, 2, 4, 5, device=device, requires_grad=True)
    state = None
    rest = 0. if reset is None else reset
    dense_state = rest
    actual, expected = [], []
    for t in x:
        s, state = neuron(conv(PackedSigmoid(backend=backend)(t)), state)
        actual.append(head(s.flatten(1)))
        current = F.conv2d(Sigmoid()(t), conv.weight, conv.bias, padding=1)
        u = dense_state - (dense_state - rest) / 2 + current / (2 if decay else 1)
        fired = Sigmoid(alpha=3.)(u - 0.5)
        gate = fired.detach() if detach else fired
        dense_state = u - .5 * gate if reset is None else (1 - gate) * u + gate * reset
        expected.append(F.linear(fired.flatten(1), head.weight, head.bias))
        torch.testing.assert_close(state, dense_state)
        assert torch.equal(s.unpack(), fired.bool())
    compare(torch.cat([torch.stack(actual).flatten(), state.flatten()]),
            torch.cat([torch.stack(expected).flatten(), dense_state.flatten()]),
            (x, *conv.parameters(), *head.parameters()))


def test_double_weight_gradcheck_and_legacy_input():
    x = torch.randn(1, 2, 3, 3, dtype=torch.double, requires_grad=True)
    w = torch.randn(2, 1, 2, 2, dtype=torch.double, requires_grad=True)
    b = torch.randn(2, dtype=torch.double, requires_grad=True)
    p = PackedSpikes.from_bool(x >= 0)
    assert torch.autograd.gradcheck(lambda a, c: conv2d_reference(p, a, c, groups=2), (w, b))
    voltage = x.float().detach().requires_grad_()
    weight = w.float().detach().requires_grad_()
    y = packed_conv2d(Sigmoid(spike_out=True)(voltage), weight, groups=2)
    compare(y, F.conv2d(Sigmoid()(voltage), weight, groups=2), (voltage, weight))


def test_modules_state_dict_and_validation():
    conv, linear = PackedConv2d(2, 4, 3), PackedLinear(4, 1)
    conv.load_state_dict(torch.nn.Conv2d(2, 4, 3).state_dict())
    linear.load_state_dict(torch.nn.Linear(4, 1).state_dict())
    x = torch.ones(1, 2, 3, 3, dtype=torch.bool)
    for kw in ({"groups": 2}, {"stride": 0}, {"dilation": [1]},
               {"padding": -1}, {"padding": "same"}, {"backend": "float"}):
        with pytest.raises(ValueError):
            packed_conv2d(x, conv.weight, **kw)
    for invalid in (x.float(), x.long()):
        with pytest.raises(TypeError):
            conv(invalid)
    with pytest.raises(RuntimeError, match="cuda"):
        packed_conv2d(x, conv.weight, backend="cuda")
    with pytest.raises(ValueError):
        PackedLIFCell()(x.float(), torch.zeros(1))
    with pytest.raises(ValueError):
        PackedConv2d(2, 4, 3, padding_mode="reflect")
    with pytest.raises(ValueError):
        packed_sigmoid(x.float(), 0)
    with pytest.raises(ValueError):
        packed_conv2d(x, conv.weight, torch.randn(2))
    with pytest.raises(ValueError):
        conv(torch.ones(1, 2, 1, 1, dtype=torch.bool))


@pytest.mark.skipif("cuda" not in DEVICES, reason="packed CUDA extension required")
def test_transfer_and_gradient_on_nondefault_stream():
    v = torch.randn(3, 11, requires_grad=True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = packed_sigmoid(v).to("cuda")
        w = torch.randn(5, 11, device="cuda", requires_grad=True)
        y = packed_linear(p, w, backend="cuda")
        compare(y, F.linear(Sigmoid()(v).cuda(), w), (v, w))
    stream.synchronize()


@pytest.mark.skipif("cuda" not in DEVICES, reason="packed CUDA extension required")
def test_cuda_layers_never_call_unpack(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("dense unpack reached the CUDA training path")
    monkeypatch.setattr(PackedSpikes, "unpack", forbidden)
    monkeypatch.setattr(cuda_extension(), "unpack_cuda", forbidden)
    v = torch.randn(3, 2, 7, 5, device="cuda", requires_grad=True)
    c = PackedConv2d(2, 4, 3, device="cuda", backend="cuda")
    h = PackedLinear(4 * 5 * 3, 3, device="cuda", backend="cuda")
    s = packed_sigmoid(c(packed_sigmoid(v, backend="cuda")), backend="cuda")
    h(s.flatten(1)).sum().backward()
    for t in (v, *c.parameters(), *h.parameters()):
        assert torch.isfinite(t.grad).all()
