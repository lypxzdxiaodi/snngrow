# SPDX-License-Identifier: Apache-2.0
"""Independent dense IF/PLIF equations and first-order BPTT comparisons."""
import math

import pytest
import torch

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import PackedIFCell, PackedPLIFCell, PackedSpikes
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def _dense(cell, current, previous):
    rest = cell.v_reset or 0.
    prev = rest if previous is None else previous
    if isinstance(cell, PackedIFCell):
        u = prev + current
    else:
        k = torch.sigmoid(cell.w)
        if cell.decay_input:
            u = prev + (current - (prev - rest)) * k
        else:
            retained = prev * (1. - k) if rest == 0. else prev - (prev - rest) * k
            u = retained + current
    s = Sigmoid(alpha=cell.alpha)(u - cell.v_threshold)
    gate = s.detach() if cell.detach_reset else s
    if cell.v_reset is None:
        return s, u - gate * cell.v_threshold
    return s, (1. - gate) * u + gate * rest


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("reset", [None, 0., -0.25])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("decay", [None, False, True])
def test_bptt(device, reset, detach, decay):
    args = dict(v_threshold=0.5, v_reset=reset, alpha=3.25, detach_reset=detach,
                backend="cuda" if device == "cuda" else "reference")
    cell = (PackedIFCell(**args) if decay is None else
            PackedPLIFCell(init_tau=2., decay_input=decay, device=device, **args))
    rng = torch.Generator(device=device).manual_seed(42)
    # Strided input and state, dyadic values, mixed threshold ties and
    # more than a block of neurons so d(w) needs a cross-block reduction.
    def values(*shape):
        return torch.randint(-9, 13, (*shape, 2), generator=rng, device=device)[..., 1].float() / 8

    x = values(4, 3, 17, 7).transpose(-1, -2).requires_grad_()
    initial = values(3, 17, 7).transpose(-1, -2).requires_grad_()
    state = ref_state = initial
    outputs, expected = [], []
    for current in x:
        spikes, state = cell(current, state)
        ref_spikes, ref_state = _dense(cell, current, ref_state)
        assert spikes.requires_grad
        outputs.extend((spikes * 1., state))
        expected.extend((ref_spikes, ref_state))
    actual, ref = torch.stack(outputs), torch.stack(expected)
    torch.testing.assert_close(actual, ref, rtol=0., atol=0.)
    params = (x, initial, *cell.parameters())
    dy = values(*ref.shape)
    torch.testing.assert_close(torch.autograd.grad(actual, params, dy),
                               torch.autograd.grad(ref, params, dy), rtol=5e-5, atol=5e-5)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("loss", ["spike", "state"])
@pytest.mark.parametrize("shape", [(0, 3), (33,), ()])
def test_plif_learns_from_either_output_without_input_grad(device, loss, shape):
    cell = PackedPLIFCell(init_tau=3.5, v_reset=None, device=device,
                          backend="cuda" if device == "cuda" else "reference")
    x = torch.full(shape, 0.375, device=device)
    s, state = cell(x)
    ref, ref_state = _dense(cell, x, None)
    actual = state if loss == "state" else s * 1.
    expected = ref_state if loss == "state" else ref
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), cell.w),
                               torch.autograd.grad(expected.sum(), cell.w))


@pytest.mark.parametrize("device", devices)
def test_frozen_plif_and_explicit_boundaries(device):
    cell = PackedPLIFCell(init_tau=4., decay_input=False, device=device,
                          backend="cuda" if device == "cuda" else "reference")
    assert list(cell.state_dict()) == ["w"] and cell.w.shape == ()
    torch.testing.assert_close(cell.w.sigmoid(), torch.tensor(0.25, device=device))
    cell.w.requires_grad_(False)
    x = torch.linspace(-1., 1., 35, device=device).requires_grad_()
    _, state = cell(x)
    s, _ = cell(x.detach(), state.detach().requires_grad_())
    assert s.requires_grad
    y = torch.linspace(-0.3, 0.5, 35, device=device).requires_grad_()
    _, next_state = cell(y, state.detach())
    dx, dy = torch.autograd.grad(next_state.sum(), (x, y), allow_unused=True)
    assert dx is None and dy is not None
    with torch.no_grad():
        spikes, v = cell(x)
        assert not spikes.requires_grad and not v.requires_grad
        torch.testing.assert_close(spikes.unpack(), x >= 1.)


def test_neuron_validation_and_double():
    for tau in [1., 0., math.inf, math.nan]:
        with pytest.raises(ValueError):
            PackedPLIFCell(init_tau=tau)
    for cls in (PackedIFCell, PackedPLIFCell):
        for kw in (dict(alpha=0.), dict(v_reset=math.inf), dict(v_threshold=math.nan),
                   dict(backend="other")):
            with pytest.raises(ValueError):
                cls(**kw)
        with pytest.raises(TypeError):
            cls()(torch.ones(2, dtype=torch.bool))
        with pytest.raises(ValueError):
            cls()(torch.ones(3), torch.ones(2))
        with pytest.raises(RuntimeError):
            cls(backend="cuda")(torch.zeros(3))
        x = torch.arange(4., dtype=torch.double, requires_grad=True)
        s, state = cls().double()(x)
        assert state.dtype == torch.double and (s * 2).dtype == torch.double
    with pytest.raises(ValueError):
        PackedPLIFCell()(torch.ones(2, dtype=torch.double))


@cuda
@torch.no_grad()
def test_neuron_capture_uses_live_parameter():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        cell = PackedPLIFCell(init_tau=4., v_threshold=0.75, v_reset=0.25,
                              backend="cuda", device="cuda")
        x = torch.ones(35, device="cuda")
        x[1] = 0.5
        cell(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            s, state = cell(x)
        cell.w.zero_()  # k = 0.5, exactly reaches threshold for x = 1.
        graph.replay()
        torch.testing.assert_close(s.payload, PackedSpikes.from_bool(x == 1.).payload)
        torch.testing.assert_close(state, torch.where(x == 1., 0.25, x * 0.5 + 0.25))
