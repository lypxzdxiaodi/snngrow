# SPDX-License-Identifier: Apache-2.0
"""Temporal affine IF/PLIF against independent calls to the single-step cells."""
import pytest
import torch

from snngrow.experimental import (
    PackedIFCell, PackedIFSequence, PackedPLIFCell, PackedPLIFSequence,
    PackedSpikes, packed_temporal,
)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")
devices = ["cpu", pytest.param("cuda", marks=cuda)]


def _values(shape, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(-9, 13, shape, generator=rng, device=device).float() / 8


def _compare(device, shape, reset, detach, decay, affine, loss):
    # Use the same parameters, but separate time-step calls for the reference.
    kwargs = dict(v_threshold=0.5, v_reset=reset, detach_reset=detach, alpha=3.,
                  backend="reference")
    cell = (PackedIFCell(**kwargs) if decay is None else
            PackedPLIFCell(init_tau=2., decay_input=decay, device=device, **kwargs))
    x = _values((*shape, 2), device, 49)[..., 1].requires_grad_()
    initial = _values((*shape[1:], 2), device, 17)[..., 1].requires_grad_()
    a = _values((shape[2], 2), device, 41)[:, 0].requires_grad_() if "a" in affine else None
    b = _values((shape[2], 2), device, 53)[:, 1].requires_grad_() if "b" in affine else None
    backend = "cuda" if device == "cuda" else "reference"
    spikes, final = packed_temporal(x, cell, initial, scale=a, offset=b, backend=backend)
    assert spikes.shape == shape and spikes.storage_nbytes == (x.numel() + 7) // 8
    state, events = initial, []
    view = (1, shape[2]) + (1,) * (len(shape) - 3)
    for current in x:
        if a is not None:
            current = current * a.view(view)
        if b is not None:
            current = current + b.view(view)
        event, state = cell(current, state)
        events.append(event * 1.)
    reference = torch.stack(events)
    # Independent CPU packet boundary check includes all unused tail bits.
    expected = PackedSpikes.from_bool(reference.detach().cpu().bool())
    torch.testing.assert_close(spikes.payload.cpu(), expected.payload)
    torch.testing.assert_close(final, state, atol=0., rtol=0.)
    actual, ref, upstream = [], [], []
    if loss != "state":
        actual.append(spikes._carrier)
        ref.append(reference)
        upstream.append(_values((*shape, 2), device, 42)[..., 1])
    if loss != "spikes":
        actual.append(final)
        ref.append(state)
        upstream.append(_values((*shape[1:], 2), device, 87)[..., 1])
    inputs = tuple(t for t in (x, initial, a, b, *cell.parameters()) if t is not None)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(ref, inputs, upstream), atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("reset", [None, 0., -0.25])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("decay", [None, False, True])
def test_affine_bptt(device, reset, detach, decay):
    _compare(device, (5, 3, 3, 5, 7), reset, detach, decay, "ab", "both")


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape,affine,loss", [
    ((4, 0, 3, 5), "ab", "both"), ((4, 2, 3, 0), "", "state"),
    ((1, 1, 1), "a", "spikes"), ((7, 2, 8), "b", "state"),
    ((3, 4, 8, 9), "", "both"), ((5, 2, 3, 1), "a", "state"),
    ((7, 2, 4, 8, 8), "ab", "spikes"),
])
def test_shapes_and_independent_gradients(device, shape, affine, loss):
    _compare(device, shape, None, False, False, affine, loss)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("cls", [PackedIFSequence, PackedPLIFSequence])
def test_chunked_state_and_gradient(device, cls):
    cell = cls(v_reset=-0.25, backend="cuda" if device == "cuda" else "reference").to(device)
    x = _values((7, 3, 5), device, 91).requires_grad_()
    full, final = cell(x)
    first, mid = cell(x[:3])
    last, end = cell(x[3:], mid)
    join = torch.cat((first * 1., last * 1.))
    torch.testing.assert_close(full * 1., join)
    torch.testing.assert_close(final, end)
    params = (x, *cell.parameters())
    torch.testing.assert_close(torch.autograd.grad((full * 1.).sum() + final.sum(), params),
                               torch.autograd.grad(join.sum() + end.sum(), params))


@pytest.mark.parametrize("device", devices)
def test_affine_only_and_weight_only(device):
    backend = "cuda" if device == "cuda" else "reference"
    x = _values((5, 1, 3, 5), device, 61)
    a = torch.ones(3, device=device, requires_grad=True)
    cell = PackedPLIFSequence(init_tau=3.5, device=device, backend=backend)
    for param in (cell.w, a):
        cell.w.requires_grad_(param is cell.w)
        scale = a if param is a else None
        s, final = cell(x, scale=scale)
        ref, end = packed_temporal(x, cell, scale=scale, backend="reference")
        torch.testing.assert_close(s.payload, ref.payload)
        torch.testing.assert_close(final, end)
        torch.testing.assert_close(torch.autograd.grad((s * 1.).sum(), param),
                                   torch.autograd.grad((ref * 1.).sum(), param))


@pytest.mark.parametrize("frame", [1, 2, 3, 5, 7, 8, 9, 17, 23, 24, 25, 31, 32, 33, 47, 49, 193])
@cuda
@torch.no_grad()
def test_vote_carries_across_warps_and_steps(frame):
    # IF with reset 0 and inputs in {0, 1} emits the inputs unchanged.
    x = _values((13, 1, frame), "cuda", 88) >= 0
    result, final = PackedIFSequence(backend="cuda")(x.float())
    torch.testing.assert_close(result.payload.cpu(), PackedSpikes.from_bool(x.cpu()).payload)
    torch.testing.assert_close(final, torch.zeros_like(final))
    assert not result.requires_grad


@cuda
@torch.no_grad()
def test_temporal_cuda_graph_and_validation():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros(5, 1, 3, 11, device="cuda")
        b = torch.zeros(3, device="cuda")
        cell = PackedIFSequence(backend="cuda")
        cell(x, offset=b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            s, state = cell(x, offset=b)
        b[1] = 1.
        graph.replay()
        torch.testing.assert_close(s.unpack(), b.bool()[None, None, :, None].expand_as(x))
        torch.testing.assert_close(state, torch.zeros_like(state))
        ext = cuda_extension()
        params = (True, 1., 0., True, False)
        for bad in (x.cpu(), x.half(), x[:0], x[:, :, :0]):
            with pytest.raises(RuntimeError):
                ext.temporal_forward_cuda(bad, None, None, None, None, *params)
        with pytest.raises(RuntimeError):
            ext.temporal_forward_cuda(x, x[0], b, None, None, *params)


def test_temporal_validation():
    cell = PackedIFSequence()
    x = torch.ones(4, 2, 3)
    for bad in (x[:0], x[:, :, :0], x[0]):
        with pytest.raises(ValueError):
            cell(bad)
    for kw in (dict(state=x), dict(scale=x[0]), dict(offset=torch.ones(3).double())):
        with pytest.raises(ValueError):
            cell(x, **kw)
    with pytest.raises(TypeError):
        cell(x.bool())
    with pytest.raises(TypeError):
        packed_temporal(x, torch.nn.Identity())
    with pytest.raises(RuntimeError):
        packed_temporal(x, cell, backend="cuda")
