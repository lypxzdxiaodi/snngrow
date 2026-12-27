# SPDX-License-Identifier: Apache-2.0
"""Packed logical edges, optional FP32 readout and time-locked dropout."""
import pytest
import torch

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import PackedDropout, PackedResidual, PackedSpikes, packed_sigmoid
from snngrow.experimental._backend import cuda_extension


CUDA = torch.cuda.is_available() and hasattr(cuda_extension(), "edge_gate_cuda")
cuda = pytest.mark.skipif(not CUDA, reason="requires the fused CUDA extension")
devices = ["cpu"] + (["cuda"] if CUDA else [])


def check_output(actual, expected, numeric):
    if not numeric:
        assert isinstance(actual, PackedSpikes)
        assert actual.storage_nbytes == (expected.numel() + 7) // 8
        if actual.numel % 8:
            assert int(actual.payload[-1]) >> (actual.numel % 8) == 0
        actual = actual * 1.
    torch.testing.assert_close(actual, expected)
    return actual


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["AND", "OR", "IAND", "ADD"])
@pytest.mark.parametrize("need", ["left", "right", "both"])
def test_readout_and_grad(device, mode, need):
    x, y = [torch.randn(3, 5, 7, device=device, requires_grad=True) for _ in range(2)]
    a, b = packed_sigmoid(x), packed_sigmoid(y)
    p, q = Sigmoid()(x), Sigmoid()(y)
    if need == "left":
        b, q = b.detach(), q.detach()
    if need == "right":
        a, p = a.detach(), p.detach()
    inputs = tuple(v for v, edge in ((x, a), (y, b)) if edge.requires_grad)
    expected = {"AND": p * q, "IAND": p * (1 - q), "OR": p + q - p * q,
                "ADD": p + q}[mode]
    actual = PackedResidual(mode, readout=True)(a, b)
    torch.testing.assert_close(actual, expected)
    for grad in (torch.ones((), device=device).expand_as(x),
                 torch.randn(3, 7, 5, device=device).transpose(-2, -1),
                 torch.randn(106, device=device)[1:].view_as(x)):
        ref = torch.autograd.grad(expected, inputs, grad, retain_graph=True)
        result = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
        torch.testing.assert_close(result, ref)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("width", [1, 3, 7, 8, 9, 24, 67, 1024, 2048])
@pytest.mark.parametrize("inverted", [False, True])
def test_time_mask(device, width, inverted):
    voltage = torch.randn(5, 3, width, device=device, requires_grad=True)
    mask = torch.rand(3, width, device=device) < .7
    layer = PackedDropout(.25, inverted=inverted, locked=True, step_mode="m")
    spikes = packed_sigmoid(voltage)
    expected = Sigmoid()(voltage) * mask * (4 / 3 if inverted else 1.)
    y = check_output(layer(spikes, mask=PackedSpikes.from_bool(mask)), expected, inverted)
    full = PackedSpikes.from_bool(mask.expand_as(voltage))
    check_output(layer(spikes, mask=full), expected, inverted)
    g = torch.randn_like(voltage)
    torch.testing.assert_close(torch.autograd.grad(y, voltage, g),
                               torch.autograd.grad(expected, voltage, g))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("inverted", [True, False])
def test_locked_sequence_and_reset(device, inverted):
    spikes = PackedSpikes.from_bool(torch.ones(4, 7, 39, device=device, dtype=torch.bool))
    layer = PackedDropout(.5, inverted=inverted, locked=True, step_mode="m")
    first = layer(spikes)
    mask = layer._mask
    assert mask.shape == (7, 39)
    expected = mask.unpack().expand(spikes.shape).float() * (2 if inverted else 1)
    check_output(first, expected, inverted)
    check_output(layer(spikes), expected, inverted)
    layer.reset()
    layer(spikes)
    assert not torch.equal(layer._mask.payload, mask.payload)
    layer.eval()
    assert layer._mask is None
    check_output(layer(spikes), torch.ones_like(expected), inverted)


def test_time_mask_validation():
    with pytest.raises(ValueError, match="step_mode"):
        PackedDropout(step_mode="invalid")
    layer = PackedDropout(step_mode="m", locked=True)
    with pytest.raises(ValueError, match="time axis"):
        layer(torch.tensor(True))
    with pytest.raises(ValueError, match="mask"):
        layer(torch.ones(2, 3, 7, dtype=torch.bool),
              mask=PackedSpikes.from_bool(torch.ones(7, dtype=torch.bool)))
    assert layer(torch.empty(0, 3, 5, dtype=torch.bool)).shape == (0, 3, 5)
    assert layer._mask is None


@cuda
@pytest.mark.parametrize("inverted", [False, True])
def test_fused_draw_reuses_philox_sequence(inverted):
    # Even when a spike is 0, its dropout decision must affect its gradient.
    v = torch.randn(13, 513, device="cuda", requires_grad=True)
    spikes = packed_sigmoid(v)
    layer = PackedDropout(.25, inverted=inverted, backend="cuda")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(104)
        raw = cuda_extension().dropout_mask_cuda(spikes.payload, v.numel(), .25)
        next_draw = torch.rand(8, device="cuda")
        torch.cuda.manual_seed(104)
        saved = []

        def save(t):
            saved.append((t.numel(), t.dtype))
            return t

        with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
            actual = layer(spikes)
        assert saved == [(spikes.storage_nbytes, torch.uint8)]
        torch.testing.assert_close(torch.rand(8, device="cuda"), next_draw, atol=0., rtol=0.)
    mask = PackedSpikes(raw, spikes.shape).unpack()
    expected = Sigmoid()(v) * mask * (4 / 3 if inverted else 1.)
    y = check_output(actual, expected, inverted)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), v),
                               torch.autograd.grad(expected.sum(), v))


@cuda
def test_raw_guards():
    ext = cuda_extension()
    a = torch.ones(3, device="cuda", dtype=torch.uint8)
    b = torch.ones(1, device="cuda", dtype=torch.uint8)
    for args in [(a, b, 19, 3, 0, 1., True), (a, b, 18, 3, 1, 1., True),
                 (a, a, 18, 18, 4, 1., True), (a, a, 18, 18, 1, 2., False),
                 (a.cpu(), a, 18, 18, 0, 1., True)]:
        with pytest.raises(RuntimeError):
            ext.edge_gate_cuda(*args)
    with pytest.raises(RuntimeError):
        ext.edge_gate_backward_cuda(a, b, torch.ones(18, device="cuda"), 3, 0, 1.)
    with pytest.raises(RuntimeError):
        ext.dropout_fused_cuda(a, 18, 1.2, False, False)


@cuda
def test_graph_replay_fused_edges():
    ext = cuda_extension()
    device = 1 if torch.cuda.device_count() > 1 else 0
    initial = torch.cuda.current_device()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        a = torch.zeros(131, dtype=torch.uint8, device="cuda")
        b = torch.full_like(a, 85)
        g = torch.ones(1045, device="cuda")

        def run():
            y = ext.edge_gate_cuda(a, b, 1045, 1045, 1, 1., True)
            dx, dy = ext.edge_gate_backward_cuda(a, b, g, 1045, 1, 1.)
            return y, dx, dy

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, dx, dy = run()
        a.fill_(255)
        graph.replay()
        wanted = (torch.arange(1045, device="cuda") % 2).float()
        torch.testing.assert_close(y, wanted)
        torch.testing.assert_close(dx, wanted)
        torch.testing.assert_close(dy, -g)
    stream.synchronize()
    torch.testing.assert_close(run(), (y, dx, dy))
    assert torch.cuda.current_device() == initial
