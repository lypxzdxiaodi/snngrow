# SPDX-License-Identifier: Apache-2.0
"""CUDA parity with the optional spikingjelly==0.0.0.0.14 activation_based API."""
import pytest
import torch

pytest.importorskip("spikingjelly.activation_based")
from spikingjelly.activation_based import layer, neuron, surrogate

from snngrow.experimental import (
    PackedBatchNorm2d, PackedDropout, PackedIFCell, PackedPLIFCell,
    PackedResidual, PackedSpikes, packed_sigmoid,
)
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")


def _values(shape, seed):
    # Dyadic inputs include ties at the firing threshold.
    rng = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(-9, 13, shape, generator=rng, device="cuda").float() / 8


def _compare(actual, expected, packed_params, sj_params, *, exact=False):
    tol = dict(atol=0., rtol=0.) if exact else dict(atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual, expected, **tol)
    dy = _values(actual.shape, 131)
    got = torch.autograd.grad(actual, packed_params, dy)
    ref = torch.autograd.grad(expected, sj_params, dy)
    torch.testing.assert_close(got, ref, atol=5e-5, rtol=5e-5)


def _spikes(x):
    return packed_sigmoid(x, alpha=4., backend="cuda")


@pytest.mark.parametrize("reset", [None, 0., -0.25])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("decay", [None, False, True], ids=["if", "plif", "plif_decay"])
def test_spikingjelly_cells(reset, detach, decay):
    args = dict(v_threshold=0.5, v_reset=reset, detach_reset=detach)
    reference = dict(surrogate_function=surrogate.Sigmoid(alpha=4.), backend="torch")
    if decay is None:
        cell = PackedIFCell(**args, alpha=4., backend="cuda")
        sj = neuron.IFNode(**args, **reference).cuda()
    else:
        args.update(init_tau=4., decay_input=decay)
        cell = PackedPLIFCell(**args, alpha=4., backend="cuda", device="cuda")
        sj = neuron.ParametricLIFNode(**args, **reference).cuda()
        torch.testing.assert_close(cell.w, sj.w)

    x = _values((4, 3, 7, 17), 71).requires_grad_()
    initial = _values(x.shape[1:], 19).requires_grad_()
    sj.v = initial.clone()
    state = initial
    actual, expected = [], []
    for current in x:
        spikes, state = cell(current, state)
        ref_spikes = sj(current)
        actual.extend((spikes * 1., state))
        expected.extend((ref_spikes, sj.v.clone()))
    # Loss depends on both the spikes and the voltage from every step.
    _compare(torch.stack(actual), torch.stack(expected),
             (x, initial, *cell.parameters()), (x, initial, *sj.parameters()), exact=True)


def test_spikingjelly_multistep_batch_norm():
    packed = PackedBatchNorm2d(3, momentum=0.2, device="cuda", backend="cuda")
    sj = layer.BatchNorm2d(3, momentum=0.2, step_mode="m").cuda()
    with torch.no_grad():
        packed.weight.copy_(_values((3,), 401))
        packed.bias.copy_(_values((3,), 402))
    sj.load_state_dict(packed.state_dict())
    for training in (True, False):
        packed.train(training)
        sj.train(training)
        x = _values((3, 2, 3, 5, 7), 91 if training else 92).requires_grad_()
        actual = packed(_spikes(x))
        expected = sj(surrogate.Sigmoid(alpha=4.)(x))
        _compare(actual, expected, (x, packed.weight, packed.bias), (x, sj.weight, sj.bias))
        torch.testing.assert_close(packed.running_mean, sj.running_mean)
        torch.testing.assert_close(packed.running_var, sj.running_var)
        torch.testing.assert_close(packed.num_batches_tracked, sj.num_batches_tracked)


def test_spikingjelly_dropout_shared_keep_mask():
    packed = PackedDropout(p=0.25, inverted=True, backend="cuda")
    sj = layer.Dropout(p=0.25).cuda()
    x = _values((3, 2, 5, 7), 93).requires_grad_()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(94)
        expected = sj(surrogate.Sigmoid(alpha=4.)(x))
    # Compare the same draws and inverted scaling, independent of the RNG implementation.
    keep = PackedSpikes.from_bool(sj.mask != 0)
    actual = packed(_spikes(x), mask=keep)
    _compare(actual, expected, (x,), (x,))


@pytest.mark.parametrize("mode", ["ADD", "AND", "IAND"])
def test_spikingjelly_sew(mode):
    sew = pytest.importorskip("spikingjelly.activation_based.model.sew_resnet")
    x = _values((3, 5, 7), 95).requires_grad_()
    y = _values((3, 5, 7), 96).requires_grad_()
    packed = PackedResidual(mode, backend="cuda")(_spikes(x), _spikes(y))
    fire = surrogate.Sigmoid(alpha=4.)
    expected = sew.sew_function(fire(x), fire(y), mode)
    actual = packed * 1. if isinstance(packed, PackedSpikes) else packed
    _compare(actual, expected, (x, y), (x, y), exact=True)
