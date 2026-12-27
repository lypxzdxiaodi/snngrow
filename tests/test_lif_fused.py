# SPDX-License-Identifier: Apache-2.0
"""Compare fused CUDA LIF state and surrogate gradients with the CPU reference."""
import pytest
import torch

from snngrow.experimental import PackedLIFCell
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "lif_step_cuda"),
    reason="fused CUDA LIF extension unavailable",
)


def _sequence(backend, args, inputs, loss):
    device = "cuda" if backend == "cuda" else "cpu"
    cell = PackedLIFCell(**args, backend=backend)
    # Slice after transfer to leave both the initial state and current strided.
    x, initial, ds, dv = (t.to(device)[..., 0] for t in inputs)
    x.requires_grad_()
    initial.requires_grad_()
    state = initial
    payloads, states, outputs, upstream = [], [], [], []
    for t, current in enumerate(x):
        spikes, state = cell(current, state)
        payloads.append(spikes.payload)
        states.append(state.detach())
        if loss != "state":
            # The carrier encodes only the gradient edge. Supply dL/dspike
            # explicitly and never read its uninitialized placeholder values.
            outputs.append(spikes._carrier)
            upstream.append(ds[t])
        if loss != "spikes":
            outputs.append(state)
            upstream.append(dv[t])
    dx, d_initial = torch.autograd.grad(outputs, (x, initial), upstream)
    return torch.stack(payloads), torch.stack(states), dx, d_initial


def _compare(shape, loss, **args):
    rng = torch.Generator().manual_seed(39)
    # Dyadic inputs and tau isolate threshold ties from reduction roundoff.
    def values(*size):
        return torch.randint(-12, 20, (*size, 2), generator=rng).float() / 8

    inputs = values(4, *shape), values(*shape), values(4, *shape), values(4, *shape)
    ref = _sequence("reference", args, inputs, loss)
    got = _sequence("cuda", args, inputs, loss)
    torch.testing.assert_close(got[0].cpu(), ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1].cpu(), ref[1], rtol=1e-6, atol=1e-6)
    for actual, expected in zip(got[2:], ref[2:]):
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("reset", [None, -0.25])
@pytest.mark.parametrize("detach", [False, True])
@pytest.mark.parametrize("decay", [False, True])
@pytest.mark.parametrize("loss", ["state", "spikes", "both"])
def test_lif_fused_through_time(reset, detach, decay, loss):
    # 45 spikes cross a warp boundary and leave three unused bits per step.
    _compare((3, 3, 5), loss, tau=4., v_threshold=0.5, v_reset=reset,
             detach_reset=detach, decay_input=decay, alpha=2.75)


@pytest.mark.parametrize("shape", [(0, 3, 5), (1,), (2, 17, 19)])
def test_lif_fused_nondefault_stream(shape):
    with torch.cuda.stream(torch.cuda.Stream()):
        _compare(shape, "both", tau=2., v_threshold=0.75, v_reset=0.125,
                 detach_reset=False, decay_input=True)


@torch.no_grad()
def test_lif_fused_initial_rest_and_threshold_capture():
    # Capturing then replaying changed inputs catches accidental launches on
    # the default stream. State starts at rest. Current 0.5 hits threshold.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        cell = PackedLIFCell(tau=2., v_threshold=0.5, v_reset=0.25, backend="cuda")
        x = torch.zeros(3, 11, device="cuda")
        cell(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            spikes, state = cell(x)
        x.fill_(0.5)
        x[1, 1] = 0.25
        graph.replay()
        torch.testing.assert_close(spikes.unpack(), x >= 0.5)
        torch.testing.assert_close(state, torch.where(x >= 0.5, 0.25, 0.25 + x / 2))
