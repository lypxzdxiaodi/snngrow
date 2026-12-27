# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from snngrow.experimental import (
    PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell, PackedSpikes, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension


cuda = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                          reason="packed CUDA unavailable")


def make(device, kind, k, groups, affine=True, momentum=.1, track=True):
    conv = PackedConv2d(4, 6 if groups != 4 else 4, k, padding=k // 2, groups=groups)
    bn = nn.BatchNorm2d(conv.out_channels, affine=affine, momentum=momentum,
                        track_running_stats=track)
    cell = (PackedIFCell(v_threshold=.73) if kind == "if" else
            PackedPLIFCell(v_threshold=.73, decay_input=kind == "plif", v_reset=None))
    with torch.no_grad():
        conv.weight.copy_(torch.randint_like(conv.weight, -5, 6) / 16)
        conv.bias.copy_(torch.randint_like(conv.bias, -5, 6) / 16)
        if affine:
            bn.weight.uniform_(.5, 1.25)
            bn.bias.uniform_(-.1, .1)
        if track:
            bn.running_mean.uniform_(-.5, .5)
            bn.running_var.uniform_(.5, 1.5)
    return PackedConvBNNeuron(conv, bn, cell).to(device)


def reference(x, v, block):
    # Numeric PyTorch conv/BN, independent sigmoid surrogate and reset.
    def spike(z):
        s = (4 * z).sigmoid()
        return (z >= 0).float() + (s - s.detach())
    c, cell = block.conv, block.cell
    y = F.conv2d(spike(x).flatten(0, 1), c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)
    y = block.bn(y).unflatten(0, x.shape[:2])
    events = []
    for i in y.unbind():
        if isinstance(cell, PackedIFCell):
            u = v + i
        elif cell.decay_input:
            u = v + (i - v) * cell.w.sigmoid()
        else:
            u = v * (1 - cell.w.sigmoid()) + i
        z = spike(u - cell.v_threshold)
        v = u - z * cell.v_threshold if cell.v_reset is None else u * (1 - z)
        events.append(z)
    return torch.stack(events), v


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("kind", ["if", "plif", "plif_no_decay"])
@pytest.mark.parametrize("training,affine,momentum,track", [
    (True, True, .2, True), (True, False, None, True), (False, True, .1, True),
    (False, True, .1, False)])
def test_block_numeric_bn_and_gradients(device, kind, training, affine, momentum, track):
    torch.manual_seed(75)
    block = make(device, kind, 3, 2, affine, momentum, track).train(training)
    ref = copy.deepcopy(block)
    x = torch.randn(3, 2, 4, 5, 7, device=device, requires_grad=True)
    v = torch.randn(2, 6, 5, 7, device=device, requires_grad=True)
    for _ in range(2):
        spikes, state = block(packed_sigmoid(x), v)
        y = spikes * 1.
        assert spikes.storage_nbytes == (y.numel() + 7) // 8
        expected, last = reference(x, v, ref)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(state, last, rtol=2e-5, atol=2e-5)
        upstream = torch.randn_like(y), torch.randn_like(state)
        grads = torch.autograd.grad((y, state), (x, v, *block.parameters()), upstream)
        oracle = torch.autograd.grad((expected, last), (x, v, *ref.parameters()), upstream)
        torch.testing.assert_close(grads, oracle, rtol=2e-4, atol=1e-4)
        for a, b in zip(block.bn.buffers(), ref.bn.buffers()):
            torch.testing.assert_close(a, b)


@cuda
@pytest.mark.parametrize("kind", ["if", "plif", "plif_no_decay"])
@pytest.mark.parametrize("k,groups,h,w", [
    (1, 1, 8, 8), (1, 4, 1, 8), (3, 2, 5, 8), (3, 4, 4, 6),
    (1, 1, 3, 16), (3, 4, 1, 16), (3, 2, 5, 32), (1, 4, 4, 32)])
@torch.no_grad()
def test_one_kernel_eval(kind, k, groups, h, w):
    torch.manual_seed(8)
    block = make("cuda", kind, k, groups, groups != 4).eval()
    if groups == 4:
        block.conv.bias = None
    if kind == "plif_no_decay":
        block.cell.v_reset = -.17
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = PackedSpikes.from_bool(torch.rand(5, 3, 4, h, w, device="cuda") < .19)
        v = None
        for _ in range(2):
            a, u = block(x, v)
            b, v = block.direct_eval(x, v)
            torch.testing.assert_close(a.payload, b.payload)
            torch.testing.assert_close(u, v, atol=5e-6, rtol=5e-6)
            block.bn.running_mean.add_(.07)
    stream.synchronize()


@cuda
def test_direct_requires_explicit_eval():
    block = make("cuda", "if", 3, 1)
    x = PackedSpikes.from_bool(torch.ones(1, 1, 4, 3, 7, device="cuda", dtype=torch.bool))
    with pytest.raises(RuntimeError):
        block.direct_eval(x)
    with torch.no_grad(), pytest.raises(ValueError):
        block.eval().direct_eval(x)
    with torch.no_grad(), torch.autocast("cuda"), pytest.raises(RuntimeError):
        block.direct_eval(x)


def test_invalid_block():
    with pytest.raises(ValueError):
        PackedConvBNNeuron(PackedConv2d(3, 2, 1), nn.BatchNorm2d(3), PackedIFCell())
    block = make("cpu", "if", 1, 1)
    with pytest.raises(ValueError):
        block(torch.ones(1, 1, 4, 1, 1, dtype=torch.bool))
