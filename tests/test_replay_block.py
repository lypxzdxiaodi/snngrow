# SPDX-License-Identifier: Apache-2.0
"""Joint current/voltage recomputation and the packed identity shortcut."""
import copy

import pytest
import torch
from torch import nn

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell,
    PackedSpikes, packed_sigmoid, packed_skip_add,
)
from snngrow.experimental._backend import cuda_extension

cuda = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                          reason="packed CUDA unavailable")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("n", [0, 1, 7, 33, 1025])
def test_packed_skip(device, n):
    x = torch.randn(n, device=device, requires_grad=True)
    y = torch.randn(n + 1, device=device, requires_grad=True)[1:]
    z = packed_skip_add(y, packed_sigmoid(x))
    torch.testing.assert_close(z, y + (x >= 0))
    g = torch.randn_like(x)
    dx, dy = torch.autograd.grad(z, (x, y), g)
    s = (4 * x).sigmoid()
    torch.testing.assert_close(dx, g * (1 - s) * s * 4)
    torch.testing.assert_close(dy, g)


def pair(kind, groups, affine, train=True, track=True):
    cell = PackedIFCell() if kind == "if" else PackedPLIFCell(
        v_reset=None, decay_input=kind == "plif", init_tau=2.5, detach_reset=kind == "detach")
    block = PackedConvBNNeuron(
        PackedConv2d(4, 8, 3, stride=2, groups=groups, padding=1, bias=True),
        nn.BatchNorm2d(8, momentum=None, affine=affine, track_running_stats=track), cell
    ).cuda().train(train)
    if affine:
        with torch.no_grad():
            block.bn.weight[0] = 0
            block.bn.bias.uniform_(-.3, .3)
    low = copy.deepcopy(block)
    low.memory_efficient = True
    return block, low


@cuda
@pytest.mark.parametrize("kind", ["if", "plif", "detach"])
@pytest.mark.parametrize("train,affine,track,t,groups", [
    (True, True, True, 5, 1), (True, False, True, 17, 2),
    (False, True, True, 3, 4), (False, True, False, 1, 1)])
@pytest.mark.parametrize("dtype", [None, torch.float16, torch.bfloat16])
def test_block_replay_gradients(kind, train, affine, track, t, groups, dtype):
    torch.manual_seed(325)
    old, low = pair(kind, groups, affine, train, track)
    x = torch.randn(t, 2, 4, 9, 13, device="cuda", requires_grad=True)
    v = torch.randn(2, 8, 5, 7, device="cuda", requires_grad=True)
    dy = torch.randn(t, *v.shape, device="cuda")
    dv = torch.randn_like(v)

    def step(block):
        with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype):
            y, last = block(packed_sigmoid(x), v)
        grads = torch.autograd.grad((y * 1., last), (x, v, *block.parameters()), (dy, dv))
        return y.payload, last, grads

    a, b = step(old), step(low)
    torch.testing.assert_close(a[:2], b[:2], rtol=0, atol=0)
    torch.testing.assert_close(a[2], b[2], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(tuple(old.bn.buffers()), tuple(low.bn.buffers()))
    if track:
        assert low.bn.num_batches_tracked.item() == int(train)


@cuda
@pytest.mark.parametrize("kind,expected", [("if", 2), ("plif", 3)])
def test_no_saved_sequence_storage(kind, expected):
    x = PackedSpikes.from_bool(torch.rand(5, 2, 4, 9, 13, device="cuda") < .2)
    for block, n in zip(pair(kind, 1, True), (expected, 0)):
        storages = set()

        def record(t):
            if t.shape == (5, 2, 8, 5, 7):
                storages.add(t.untyped_storage().data_ptr())
            return t

        with torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            events, last = block(x)
        assert len(storages) == n
        assert events.storage_nbytes == (events.numel + 7) // 8
        (events * 1.).sum().backward()
        assert torch.isfinite(block.conv.weight.grad).all()


@cuda
@pytest.mark.parametrize("kind", ["if", "plif", "detach"])
@pytest.mark.parametrize("steps,affine,track,amp", [
    (1, True, True, None), (4, True, True, torch.float16),
    (7, False, True, torch.bfloat16), (12, True, False, None),
    (19, False, False, None)])
def test_native_bn_temporal_replay(monkeypatch, steps, kind, affine, track, amp):
    import snngrow.experimental.block as block_impl

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected checkpoint fallback or dense spike unpack")

    monkeypatch.setattr(block_impl, "checkpoint", forbidden)
    monkeypatch.setattr(PackedSpikes, "unpack", forbidden)
    torch.manual_seed(325)
    ref, low = pair(kind, 2, affine, track=track)
    ref.bn_mode = low.bn_mode = "torch"
    x = torch.randn(steps, 2, 4, 9, 13, device="cuda", requires_grad=True)
    initial = torch.randn(2, 8, 5, 7, device="cuda", requires_grad=True)
    upstream = torch.randn(steps, *initial.shape, device="cuda")
    dv = torch.randn_like(initial)

    def step(module):
        packed = packed_sigmoid(x)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda v: saved.append(v) or v, lambda v: v):
            with torch.autocast("cuda", enabled=amp is not None, dtype=amp):
                spikes, state = module(packed, initial)
        if module is low:
            assert not any(v.is_floating_point() and tuple(v.shape) == tuple(upstream.shape)
                           for v in saved)
        grads = torch.autograd.grad((spikes * 1., state), (x, initial, *module.parameters()),
                                    (upstream, dv))
        return spikes.payload, state, grads

    a, b = step(ref), step(low)
    torch.testing.assert_close(a[:2], b[:2], rtol=0, atol=0)
    torch.testing.assert_close(a[2], b[2], rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(tuple(ref.bn.buffers()), tuple(low.bn.buffers()), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_replay_inductor(dtype):
    torch.manual_seed(123)
    _, block = pair("plif", 1, True)
    other = copy.deepcopy(block)
    x = torch.randn(4, 2, 4, 11, 9, device="cuda", requires_grad=True)

    def fn(model, v):
        packed, state = model(packed_sigmoid(v))
        return packed * 1., state

    def step(run, model):
        with torch.autocast("cuda", enabled=dtype is not None, dtype=dtype):
            y, last = run(model, x)
        grads = torch.autograd.grad(y.mean() + last.square().mean(), (x, *model.parameters()))
        return y, last, grads

    a = step(fn, block)
    b = step(torch.compile(fn, fullgraph=True, dynamic=False), other)
    torch.testing.assert_close(a, b, rtol=3e-4, atol=2e-5)
    torch.testing.assert_close(tuple(block.bn.buffers()), tuple(other.bn.buffers()))
