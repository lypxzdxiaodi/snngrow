# SPDX-License-Identifier: Apache-2.0
"""End-to-end CUDA sequence parity against SpikingJelly 0.0.0.0.14."""
import pytest
import torch

pytest.importorskip("spikingjelly.activation_based")
from spikingjelly.activation_based import neuron, surrogate

from snngrow.experimental import PackedIFSequence, PackedPLIFSequence
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA extension unavailable")


def _has_atgf(tensor):
    # The public output often has a ViewBackward or CloneBackward above
    # the CuPy autograd function. Check the graph, not just its root.
    todo = [tensor.grad_fn]
    seen = set()
    while todo:
        node = todo.pop()
        if node is None or node in seen:
            continue
        if "ATGF" in type(node).__name__:
            return True
        seen.add(node)
        todo.extend(fn for fn, _ in node.next_functions)
    return False


@pytest.mark.parametrize("backend", ["torch", "cupy"])
@pytest.mark.parametrize("reset", [None, 0.])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("decay", [None, False, True], ids=["if", "plif", "plif_decay"])
def test_temporal_spikingjelly_training(backend, reset, detach, decay):
    if backend == "cupy":
        pytest.importorskip("cupy")
    args = dict(v_threshold=0.5, v_reset=reset, detach_reset=detach)
    options = dict(step_mode="m", surrogate_function=surrogate.Sigmoid(alpha=4.), backend=backend)
    if decay is None:
        ours = PackedIFSequence(**args, alpha=4., backend="cuda")
        reference = neuron.IFNode(**args, **options)
    else:
        args.update(init_tau=2., decay_input=decay)
        ours = PackedPLIFSequence(**args, alpha=4., backend="cuda", device="cuda")
        reference = neuron.ParametricLIFNode(**args, **options)
    ours.train()
    reference.cuda().train()
    assert reference.training and reference.backend == backend

    rng = torch.Generator(device="cuda").manual_seed(2028)

    def values(shape):
        return torch.randint(-9, 13, shape, generator=rng, device="cuda").float() / 8

    x = values((5, 3, 7, 5)).requires_grad_()
    initial = values(x.shape[1:]).requires_grad_()
    reference.v = initial.clone()
    spikes, final = ours(x, initial)
    expected = reference(x)
    if backend == "cupy":
        assert _has_atgf(expected) and _has_atgf(reference.v), "CuPy training ATGF was bypassed"
    actual = spikes * 1.
    torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
    torch.testing.assert_close(final, reference.v, atol=0., rtol=0.)
    ds, dv = values(x.shape), values(initial.shape)
    got = torch.autograd.grad((actual, final), (x, initial, *ours.parameters()), (ds, dv))
    want = torch.autograd.grad((expected, reference.v), (x, initial, *reference.parameters()), (ds, dv))
    torch.testing.assert_close(got, want, atol=5e-5, rtol=5e-5)
