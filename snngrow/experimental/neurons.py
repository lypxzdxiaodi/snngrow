# SPDX-License-Identifier: Apache-2.0
"""Explicit-state IF and parametric LIF cells with packed spike outputs."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension
from .lif import _Reset
from .packed import PackedSpikes
from .surrogate import packed_sigmoid


class _NeuronStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, state, w, config, alpha, detach):
        ctx.set_materialize_grads(False)
        learn = ctx.needs_input_grad[2]
        bits, next_state, voltage, slope = cuda_extension().neuron_step_cuda(
            current, state, w, *config, True, learn)
        ctx.save_for_backward(voltage, slope if learn else None, w)
        ctx.config, ctx.alpha, ctx.detach = config, alpha, detach
        return bits, current.new_empty(()).expand_as(current), next_state

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, ds, dv):
        voltage, slope, w = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        grads = cuda_extension().neuron_backward_cuda(
            voltage, slope, w, ds, dv, *ctx.config, ctx.alpha, ctx.detach, *needs)
        dx, dp, dw = (g if need else None for g, need in zip(grads, needs))
        return dx, dp, dw, None, None, None


class _Cell(nn.Module):
    def __init__(self, v_threshold, v_reset, detach_reset, alpha, backend):
        super().__init__()
        if not math.isfinite(v_threshold) or (v_reset is not None and not math.isfinite(v_reset)):
            raise ValueError("threshold and reset voltage must be finite")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if backend not in ("auto", "cuda", "reference"):
            raise ValueError("backend must be 'auto', 'cuda' or 'reference'")
        self.v_threshold = float(v_threshold)
        self.v_reset = None if v_reset is None else float(v_reset)
        self.detach_reset = detach_reset
        self.alpha = float(alpha)
        self.backend = backend

    def _step(self, current, state, w, decay_input):
        if not isinstance(current, torch.Tensor) or current.layout != torch.strided or (
                current.dtype not in (torch.float32, torch.float64)):
            raise TypeError("expected strided float32 or float64 synaptic current")
        if state is not None and (not isinstance(state, torch.Tensor) or state.layout != torch.strided
                                  or state.shape != current.shape or state.device != current.device
                                  or state.dtype != current.dtype):
            raise ValueError("state shape, dtype and device must match current")
        if w is not None and (w.dtype != current.dtype or w.device != current.device):
            raise ValueError("PLIF w must match current dtype and device. Move the cell with .to().")

        if self.backend != "reference" and current.is_cuda and current.dtype == torch.float32:
            ext = cuda_extension()
            if hasattr(ext, "neuron_step_cuda") and hasattr(ext, "neuron_backward_cuda"):
                config = decay_input, self.v_threshold, self.v_reset
                if torch.is_grad_enabled() and any(
                        t is not None and t.requires_grad for t in (current, state, w)):
                    bits, edge, next_state = _NeuronStep.apply(
                        current, state, w, config, self.alpha, self.detach_reset)
                else:
                    bits, next_state, _, _ = ext.neuron_step_cuda(
                        current, state, w, *config, False, False)
                    edge = None
                return PackedSpikes._owned(bits, tuple(current.shape), edge), next_state
        if self.backend == "cuda":
            raise RuntimeError("backend='cuda' requires float32 CUDA tensors and the neuron extension")

        rest = 0. if self.v_reset is None else self.v_reset
        prev = rest if state is None else state
        if w is None:
            u = prev + current
        else:
            k = w.sigmoid()
            if decay_input:
                u = prev + (current - (prev - rest)) * k
            elif rest == 0.:
                u = prev * (1. - k) + current
            else:
                u = prev - (prev - rest) * k + current
        spikes = packed_sigmoid(u - self.v_threshold, self.alpha, backend="reference")
        edge = None if self.detach_reset else spikes._carrier
        return spikes, _Reset.apply(u, edge, self.v_threshold, self.v_reset)


class PackedIFCell(_Cell):
    """Integrate current without leakage, fire, then reset.

    Return (PackedSpikes, next_voltage). Pass state=None at the start of
    each sequence. v_reset=None selects a subtractive soft reset.
    """
    def __init__(self, v_threshold=1., v_reset=0., detach_reset=False, alpha=4., *,
                 backend="auto"):
        super().__init__(v_threshold, v_reset, detach_reset, alpha, backend)

    def forward(self, current, state=None):
        return self._step(current, state, None, False)


class PackedPLIFCell(_Cell):
    """Parametric LIF, with one shared learnable scalar w and 1/tau = sigmoid(w).

    Return (PackedSpikes, next_voltage). Passing state=None starts at rest.
    decay_input controls whether the input current also scales by 1/tau.
    detach_reset stops only the spike derivative within the reset operation.
    """
    def __init__(self, init_tau=2., decay_input=True, v_threshold=1., v_reset=0.,
                 detach_reset=False, alpha=4., *, backend="auto", device=None, dtype=None):
        super().__init__(v_threshold, v_reset, detach_reset, alpha, backend)
        if not math.isfinite(init_tau) or init_tau <= 1:
            raise ValueError("init_tau must be finite and > 1")
        if dtype is not None and dtype not in (torch.float32, torch.float64):
            raise TypeError("expected float32 or float64 for PLIF w")
        self.decay_input = decay_input
        self.w = nn.Parameter(torch.tensor(-math.log(init_tau - 1.), dtype=dtype, device=device))

    def forward(self, current, state=None):
        return self._step(current, state, self.w, self.decay_input)
