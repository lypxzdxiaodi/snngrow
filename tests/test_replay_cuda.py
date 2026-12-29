# SPDX-License-Identifier: Apache-2.0
"""Direct checks of the CUDA replay VJP at the normalization boundary."""
import pytest
import torch

from snngrow.base.surrogate.Sigmoid import Sigmoid


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


def _data(shape, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.randint(-11, 13, shape, generator=rng).float() / 8


def _oracle(x, initial, w, a, b, ds, dv, decay, threshold, reset, alpha, detach):
    """Dense CPU autograd, requesting gradients on both sides of the affine."""
    rest = 0. if reset is None else reset
    prev = rest if initial is None else initial.requires_grad_()
    k = None if w is None else w.requires_grad_().sigmoid()
    channel = (1, 1, x.size(2)) + (1,) * (x.ndim - 3)
    z = x * a.requires_grad_().reshape(channel) + b.requires_grad_().reshape(channel)
    spikes = []
    for value in z:
        if k is None:
            u = prev + value
        elif decay:
            u = prev + (value - (prev - rest)) * k
        elif rest == 0.:
            u = prev * (1. - k) + value
        else:
            u = prev - (prev - rest) * k + value
        spike = Sigmoid(alpha=alpha)(u - threshold)
        spikes.append(spike)
        reset_gate = spike.detach() if detach else spike
        if reset is None:
            prev = u - threshold * reset_gate
        else:
            prev = (1. - reset_gate) * u + reset * reset_gate
    loss = 0.
    if ds is not None:
        loss = loss + (torch.stack(spikes) * ds).sum()
    if dv is not None:
        loss = loss + (prev * dv).sum()
    values = (z, initial, w, a, b)
    grads = iter(torch.autograd.grad(loss, tuple(t for t in values if t is not None)))
    return [next(grads) if t is not None else torch.empty(0) for t in values]


def _strided_cuda(t):
    if t is None:
        return None
    return torch.stack((t, t), dim=-1).cuda()[..., 1]


@pytest.mark.parametrize("decay", [None, False, True], ids=["if", "plif", "plif_decay"])
@pytest.mark.parametrize("reset", [None, 0., -0.25])
@pytest.mark.parametrize("detach", [False, True])
def test_replay_cpu_autograd(ext, decay, reset, detach):
    shape = (8, 3, 3, 7, 11)
    x, state = _data(shape, 42), _data(shape[1:], 43)
    w = None if decay is None else torch.tensor(0.)
    # A zero scale distinguishes d(normalized) from d(raw current).
    a, b = torch.tensor([0., -1., 1.5]), torch.tensor([0.125, -0.25, 0.5])
    tensors = (x, state, w, a, b, _data(shape, 44), _data(shape[1:], 45))
    config = (bool(decay), 0.625, reset, 3., detach)
    actual = ext.replay_backward_cuda(*map(_strided_cuda, tensors), *config)
    expected = _oracle(*tensors, *config)
    torch.testing.assert_close([g.cpu() for g in actual], expected, rtol=8e-5, atol=8e-5)


@pytest.mark.parametrize("steps", [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65])
@pytest.mark.parametrize("loss", ["spike", "voltage"])
def test_replay_segment_boundaries(ext, steps, loss):
    # Compare with the full saved-voltage kernel for non-dyadic affine
    # parameters, checking replay's rounding and optional gradient inputs.
    shape = (steps, 2, 3, 5)
    x = _data(shape, 712).cuda()
    w = torch.tensor(0.11, device="cuda")
    a = torch.tensor([-1.2, 0.3, 1.05], device="cuda")
    b = torch.tensor([0.15, -0.21, 0.4], device="cuda")
    ds = _data(shape, 73).cuda() if loss == "spike" else None
    dv = _data(shape[1:], 74).cuda() if loss == "voltage" else None
    config = (steps % 2 == 1, 0.75, None if loss == "spike" else 0.125)
    _, _, v, slope = ext.temporal_forward_cuda(x, None, w, a, b, *config, True, True)
    expected = ext.temporal_backward_cuda(
        v, slope, w, None, x, ds, dv, *config, 4., False, True, False, True, True, True)
    actual = ext.replay_backward_cuda(x, None, w, a, b, ds, dv, *config, 4., False)
    torch.testing.assert_close(actual, expected, rtol=8e-5, atol=8e-5)


@pytest.mark.parametrize("shape", [(17, 0, 3), (9, 1, 3, 0), (4, 1, 3)])
def test_empty_or_missing_outputs(ext, shape):
    x = torch.ones(shape, device="cuda")
    scale = torch.ones(3, device="cuda")
    w = torch.tensor(0., device="cuda")
    grads = ext.replay_backward_cuda(
        x, x[0], w, scale, scale, None, None, True, 1., 0., 4., True)
    for actual, operand in zip(grads, (x, x[0], w, scale, scale)):
        torch.testing.assert_close(actual, torch.zeros_like(operand))


def test_graph_replay_and_raw_validation(ext):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.zeros(17, 1, 3, 5, device="cuda")
        a = torch.zeros(3, device="cuda")
        dv = torch.zeros_like(x[0])
        args = (x, None, None, a, a, None, dv, False, 1., None, 4., True)
        ext.replay_backward_cuda(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dz, dp, dw, da, db = ext.replay_backward_cuda(*args)
        x.fill_(0.5)
        dv.fill_(3.)
        graph.replay()
        assert dp.shape == dw.shape == (0,)
        torch.testing.assert_close(dz, torch.full_like(x, 3.))
        torch.testing.assert_close(da, torch.full_like(a, 17 * 5 * 1.5))
        torch.testing.assert_close(db, torch.full_like(a, 17 * 5 * 3.))
        for index, bad in [(0, x[:0]), (0, x.half()), (1, x), (2, a), (3, a.cpu()),
                           (4, a[:1]), (5, dv), (6, x), (8, float("inf")), (10, -1.)]:
            invalid = list(args)
            invalid[index] = bad
            with pytest.raises(RuntimeError):
                ext.replay_backward_cuda(*invalid)


@pytest.mark.parametrize("steps,width", [(1, 17), (4, 8192), (7, 257), (16, 1031), (33, 509)])
@pytest.mark.parametrize("decay,reset", [(True, 0.), (True, None), (False, -.125)])
def test_plif_native_bn_replay_exact_vjp(ext, steps, width, decay, reset):
    # Exercise a tail warp, multi-block reduction and segmented replay on
    # another stream. A scalar tolerance can hide a different reduction tree.
    with torch.cuda.stream(torch.cuda.Stream()):
        generator = torch.Generator(device="cuda").manual_seed(157)
        x = torch.randn(steps, 2, 3, width, generator=generator, device="cuda")
        initial = torch.randn(*x.shape[1:], generator=generator, device="cuda")
        w = x.new_tensor(-.113)
        ds = torch.randn(*x.shape, generator=generator, device="cuda")
        dv = torch.randn(*initial.shape, generator=generator, device="cuda")
        skip = ext.pack_cuda(x > .2)
        config = decay, .7, reset
        _, _, u, slope = ext.temporal_skip_forward_cuda(
            x, initial, w, None, None, *config, True, True, skip)
        expected = ext.temporal_backward_cuda(
            u, slope, w, None, None, ds, dv, *config, 4., False,
            True, True, True, False, False)[:3]
        actual = ext.replay_normalized_cuda(x, initial, w, ds, dv, *config, 4., False, skip)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got.view(torch.int32), want.view(torch.int32), rtol=0, atol=0)
