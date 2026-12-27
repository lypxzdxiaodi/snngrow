# SPDX-License-Identifier: Apache-2.0
"""One explicit-state LIF step, suitable for truncated or full BPTT."""
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .surrogate import packed_sigmoid
from ._backend import cuda_extension, use_cuda
from .packed import PackedSpikes


class _FusedStep(torch.autograd.Function):
    """One pre-reset voltage per neuron suffices for both gradient paths."""
    @staticmethod
    def forward(ctx, current, state, config, alpha, detach_reset):
        ctx.set_materialize_grads(False)
        bits, next_state, voltage = cuda_extension().lif_step_cuda(current, state, *config, True)
        ctx.save_for_backward(voltage)
        ctx.config, ctx.alpha, ctx.detach = config, alpha, detach_reset
        edge = current.new_empty(()).expand_as(current)
        return bits, edge, next_state

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, spike_grad, state_grad):
        voltage, = ctx.saved_tensors
        need_x, need_prev = ctx.needs_input_grad[:2]
        dx, dp = cuda_extension().lif_backward_cuda(
            voltage, spike_grad, state_grad, *ctx.config, ctx.alpha, ctx.detach, need_x, need_prev)
        return dx if need_x else None, dp if need_prev else None, None, None, None


class _Reset(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane, edge, threshold, reset):
        # Reset is local to the neuron. The only transmitted spike values are bits.
        # Recompute the comparison for hard-reset backward instead of saving a mask.
        ctx.threshold, ctx.reset = threshold, reset
        fired = membrane >= threshold
        if reset is None:
            return torch.where(fired, membrane - threshold, membrane)
        ctx.save_for_backward(membrane)
        return torch.where(fired, reset, membrane)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        ds = None
        if ctx.reset is None:
            dv = grad
            if ctx.needs_input_grad[1]:
                ds = -ctx.threshold * grad
        else:
            membrane, = ctx.saved_tensors
            dv = grad.masked_fill(membrane >= ctx.threshold, 0)
            if ctx.needs_input_grad[1]:
                ds = grad * (ctx.reset - membrane)
        return dv, ds, None, None


class PackedLIFCell(nn.Module):
    """Return (packed spikes, next floating-point voltage) for one time step.

    Pass state=None at a sequence boundary. Use state.detach() between truncated
    BPTT segments. v_reset=None selects soft reset. detach_reset blocks only
    the reset-to-spike derivative and preserves the outgoing surrogate edge.
    """
    def __init__(self, tau=2., decay_input=True, v_threshold=1., v_reset=0.,
                 detach_reset=False, alpha=4., *, backend="auto"):
        super().__init__()
        if not math.isfinite(tau) or tau <= 1:
            raise ValueError("tau must be finite and > 1")
        if not math.isfinite(v_threshold) or (v_reset is not None and not math.isfinite(v_reset)):
            raise ValueError("threshold and reset voltage must be finite")
        self.tau = float(tau)
        self.decay_input = decay_input
        self.v_threshold = float(v_threshold)
        self.v_reset = None if v_reset is None else float(v_reset)
        self.detach_reset = detach_reset
        self.alpha = alpha
        self.backend = backend

    def forward(self, current, state=None):
        if not isinstance(current, torch.Tensor) or current.dtype not in (torch.float32, torch.float64):
            raise TypeError("expected float32 or float64 synaptic current")
        rest = 0. if self.v_reset is None else self.v_reset
        if state is not None and (not isinstance(state, torch.Tensor) or state.shape != current.shape
                                  or state.device != current.device or state.dtype != current.dtype):
            raise ValueError("state shape, device and dtype must match the current")
        if use_cuda(current, self.backend) and hasattr(cuda_extension(), "lif_step_cuda"):
            config = (self.tau, self.decay_input, self.v_threshold, self.v_reset)
            alpha = float(self.alpha)
            if not math.isfinite(alpha) or alpha <= 0:
                raise ValueError("alpha must be positive and finite")
            if torch.is_grad_enabled() and (current.requires_grad or
                                            (state is not None and state.requires_grad)):
                bits, edge, next_state = _FusedStep.apply(
                    current, state, config, alpha, self.detach_reset)
            else:
                bits, next_state, _ = cuda_extension().lif_step_cuda(current, state, *config, False)
                edge = None
            return PackedSpikes._owned(bits, tuple(current.shape), edge), next_state
        if state is None:
            state = rest
        if self.decay_input:
            voltage = state + (current - (state - rest)) / self.tau
        else:
            voltage = state - (state - rest) / self.tau + current
        spikes = packed_sigmoid(voltage - self.v_threshold, self.alpha, backend=self.backend)
        edge = None if self.detach_reset else spikes._carrier
        state = _Reset.apply(voltage, edge, self.v_threshold, self.v_reset)
        return spikes, state
