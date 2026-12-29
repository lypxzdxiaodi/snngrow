# SPDX-License-Identifier: Apache-2.0
"""Network-level packed residual, layout, rate readout and BPTT checks."""
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from snngrow.experimental import PackedConv2d, PackedSpikes, packed_sigmoid
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.resnet import (
    PackedBasicBlock, PackedResNet, packed_sew_resnet18, packed_sew_resnet34,
    packed_spiking_resnet18, packed_spiking_resnet34,
)


@pytest.mark.parametrize("factory,depths,sew,count", [
    (packed_spiking_resnet18, (2, 2, 2, 2), None, 11689512),
    (packed_spiking_resnet34, (3, 4, 6, 3), None, 21797672),
    (packed_sew_resnet18, (2, 2, 2, 2), "ADD", 11689512),
    (packed_sew_resnet34, (3, 4, 6, 3), "ADD", 21797672),
])
def test_imagenet_factories(factory, depths, sew, count):
    model = factory(device="meta")
    assert model.sew == sew and model.widths == (64, 128, 256, 512)
    assert model.stem.conv.kernel_size == (7, 7) and model.stem.conv.stride == (2, 2)
    assert model.stem.conv.padding == (3, 3) and model.stem.memory_efficient
    assert (model.maxpool.kernel_size, model.maxpool.stride, model.maxpool.padding) == (3, 2, 1)
    assert sum(p.numel() for p in model.parameters()) == count
    assert all(m.bias is None for m in model.modules() if isinstance(m, PackedConv2d))
    for i, depth in enumerate(depths, 1):
        stage = getattr(model, f"layer{i}")
        assert len(stage) == depth
        assert stage[0].first.conv.stride == ((1, 1) if i == 1 else (2, 2))
        assert (stage[0].downsample is None) == (i == 1)
        for block in stage[1:]:
            assert block.first.conv.stride == (1, 1) and block.downsample is None


def _hard(level, alpha):
    smooth = torch.sigmoid(alpha * level)
    return (level >= 0).to(level) + (smooth - smooth.detach())


def _fire(x, cell):
    # Independent dense IF/PLIF recurrence with a differentiable reset.
    state = torch.zeros_like(x[0])
    out = []
    for frame in x:
        if hasattr(cell, "w"):
            v = state + (frame - state) * torch.sigmoid(cell.w)
        else:
            v = state + frame
        event = _hard(v - cell.v_threshold, cell.alpha)
        state = v * (1. - event)
        out.append(event)
    return torch.stack(out)


def _current(x, branch):
    conv = branch.conv
    z = F.conv2d(x.flatten(0, 1), conv.weight, stride=conv.stride, padding=conv.padding)
    return branch.bn(z).unflatten(0, x.shape[:2])


def _dense(x, model):
    """Independent numeric reference. ADD feeds actual counts to each conv."""
    x = _fire(_current(x, model.stem), model.stem.cell)
    if not model.small_stem:
        x = F.max_pool2d(x.flatten(0, 1), 3, 2, 1).unflatten(0, x.shape[:2])
    for i in range(1, len(model.layers) + 1):
        for block in getattr(model, f"layer{i}"):
            identity = x
            if block.downsample is not None:
                identity = _current(x, block.downsample)
                if model.sew:
                    identity = _fire(identity, block.downsample.cell)
            x = _fire(_current(x, block.first), block.first.cell)
            x = _current(x, block.second)
            if model.sew is None:
                x = _fire(x + identity, block.second.cell)
                continue
            x = _fire(x, block.second.cell)
            if model.sew == "ADD":
                x = identity + x
            elif model.sew == "AND":
                x = identity * x
            elif model.sew == "IAND":
                x = identity * (1 - x)
            else:
                x = identity + x - identity * x
    return model.fc(x.mean((-2, -1)))


@pytest.mark.parametrize("sew,neuron", [
    (None, "if"), (None, "plif"), ("ADD", "plif"), ("AND", "if"),
    ("IAND", "plif"), ("OR", "if"),
])
def test_logits_and_all_gradients(sew, neuron):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = PackedResNet((2, 1), widths=(2, 3), in_channels=1, num_classes=3,
                             neuron=neuron, sew=sew, small_stem=sew is not None,
                             v_threshold=.37, alpha=2., dtype=torch.double).eval()
        voltage = torch.randn(3, 2, 1, 7, 9, dtype=torch.double, requires_grad=True)
    inputs = (voltage, *model.parameters())
    y = model(packed_sigmoid(voltage), return_sequence=True)
    expected = _dense(_hard(voltage, 4.), model)
    assert y.shape == (3, 2, 3)
    torch.testing.assert_close(y, expected)
    upstream = torch.linspace(-1., 1., y.numel(), dtype=y.dtype).reshape_as(y)
    observed = torch.autograd.grad(y, inputs, upstream)
    reference = torch.autograd.grad(expected, inputs, upstream)
    torch.testing.assert_close(observed, reference, atol=1e-10, rtol=1e-9)
    # Every call starts at rest. Check the bool input path and temporal mean.
    with torch.no_grad():
        torch.testing.assert_close(model(voltage >= 0), expected.mean(0))


def test_add_preserves_counts_and_shared_filters():
    model = packed_sew_resnet18(layers=(2, 1), widths=(1, 1), small_stem=True,
                                in_channels=1, num_classes=1).eval()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, PackedConv2d):
                m.weight.zero_()
            if isinstance(m, nn.BatchNorm2d):
                m.bias.fill_(2.)
        model.fc.weight.fill_(1.)
        model.fc.bias.zero_()
        spikes = torch.ones((3, 1, 1, 3, 5), dtype=torch.bool)
        stage = model.layer1(spikes)
        assert len(stage) == 3
        assert all(isinstance(t, PackedSpikes) and t.storage_nbytes == 6 for t in stage)
        # The projection consumes all three terms. Any one alone is subthreshold.
        proj = model.layer2[0].downsample
        proj.bn.bias.zero_()
        proj.conv.weight.fill_(.4)
        assert len(model.layer2(stage)) == 2
        torch.testing.assert_close(model(spikes, return_sequence=True),
                                   torch.full((3, 1, 1), 2.))


@pytest.mark.parametrize("sew", [None, "ADD", "IAND"])
def test_training_no_unpack_one_bn_update(sew):
    model = PackedResNet((2, 1), widths=(2, 3), in_channels=1, num_classes=4,
                         small_stem=True, sew=sew, neuron="plif")
    x = torch.rand(2, 2, 1, 5, 7) > .5
    with patch.object(PackedSpikes, "unpack", side_effect=AssertionError("dense spikes")):
        model(x).square().mean().backward()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert m.num_batches_tracked.item() == 1
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                    reason="CUDA extension unavailable")
@pytest.mark.parametrize("sew", [None, "ADD", "AND"])
def test_replay_network_matches_ordinary_cuda(sew):
    args = dict(layers=(2, 1), widths=(3, 4), in_channels=1, num_classes=5,
                small_stem=True, sew=sew, neuron="plif", backend="cuda", device="cuda")
    model = PackedResNet(**args)
    control = PackedResNet(memory_efficient=False, **args)
    control.load_state_dict(model.state_dict())
    x = torch.rand((3, 2, 1, 7, 9), device="cuda") > .5
    y, ref = model(x), control(x)
    torch.testing.assert_close(y, ref)
    y.square().mean().backward()
    ref.square().mean().backward()
    for p, q in zip(model.parameters(), control.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=2e-4)
    torch.testing.assert_close(model.state_dict(), control.state_dict())


def test_bad_configuration_and_inputs():
    with pytest.raises(ValueError, match="layers"):
        PackedResNet((1,), widths=(2, 3))
    with pytest.raises(ValueError, match="positive"):
        PackedResNet((1, 0), widths=(2, 3))
    with pytest.raises(ValueError, match="sew"):
        PackedBasicBlock(1, 2, sew="XOR")
    with pytest.raises(ValueError, match="neuron"):
        PackedBasicBlock(1, 2, neuron="lif")
    net = PackedResNet((1,), widths=(2,), in_channels=1)
    with pytest.raises(TypeError, match="bool"):
        net(torch.ones(2, 1, 1, 3, 3))
    for shape in [(1, 1, 3, 3), (2, 1, 3, 3, 3), (0, 1, 1, 3, 3)]:
        with pytest.raises(ValueError, match="nonempty"):
            net(torch.zeros(shape, dtype=torch.bool))
