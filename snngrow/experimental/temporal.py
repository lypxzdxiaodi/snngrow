# SPDX-License-Identifier: Apache-2.0
"""One packed spike stream and one final state for a sequence of IF/PLIF steps."""
import torch
from torch.autograd.function import once_differentiable

from ._backend import cuda_extension, use_cuda, trace_edge
from .lif import _Reset
from .neurons import PackedIFCell, PackedPLIFCell
from .packed import PackedSpikes
from .surrogate import _SigmoidEdge, packed_sigmoid


def _forward(current, state, w, scale, offset, config, save, slope, tracing):
    if tracing:
        return torch.ops.snngrow.temporal_forward.default(
            current, state, w, scale, offset, *config, save, slope)
    return cuda_extension().temporal_forward_cuda(
        current, state, w, scale, offset, *config, save, slope)


@trace_edge
class _Temporal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, state, w, scale, offset, config, alpha, detach, tracing):
        ctx.tracing = tracing
        ctx.set_materialize_grads(False)
        need_x, _, learn, need_scale, _ = ctx.needs_input_grad[:5]
        bits, final, voltage, slope = _forward(
            current, state, w, scale, offset, config, True, learn, tracing)
        ctx.save_for_backward(voltage, slope if learn else None, w,
                              scale if need_x else None, current if need_scale else None)
        ctx.config, ctx.alpha, ctx.detach = config, alpha, detach
        return bits, current.new_empty(()).expand_as(current), final

    @staticmethod
    @once_differentiable
    def backward(ctx, unused, ds, dv):
        needs = ctx.needs_input_grad[:5]
        args = (*ctx.saved_tensors, ds, dv, *ctx.config, ctx.alpha, ctx.detach, *needs)
        if ctx.tracing:
            grads = torch.ops.snngrow.temporal_backward.default(*args)
        else:
            grads = cuda_extension().temporal_backward_cuda(*args)
        return (*(g if need else None for g, need in zip(grads, needs)), None, None, None, None)


def _reference(current, state, w, scale, offset, config, alpha, detach):
    decay, threshold, reset = config
    rest = reset if reset is not None else 0.
    state = rest if state is None else state
    channel = (1, 1, current.shape[2]) + (1,) * (current.ndim - 3)
    if scale is not None:
        current = current * scale.reshape(channel)
    if offset is not None:
        current = current + offset.reshape(channel)
    k = w.sigmoid() if w is not None else None
    levels = []
    for x in current.unbind(0):
        if k is None:
            u = state + x
        elif decay:
            u = state + (x - (state - rest)) * k
        elif rest == 0.:
            u = state * (1. - k) + x
        else:
            u = state - (state - rest) * k + x
        level = u - threshold
        levels.append(level)
        edge = _SigmoidEdge.apply(level, alpha) if not detach and level.requires_grad else None
        state = _Reset.apply(u, edge, threshold, reset)
    return packed_sigmoid(torch.stack(levels), alpha, backend="reference"), state


def packed_temporal(current, cell, state=None, *, scale=None, offset=None, backend=None):
    """Run an existing PackedIFCell or PackedPLIFCell across [T,N,C,...].

    Optional [C] scale and offset transform the current before integration.
    Return one contiguous PackedSpikes payload with the same logical shape
    as current and a floating [N,C,...] final voltage. No inter-step padding
    or hidden state. Pass the returned voltage into the next chunk for BPTT.
    """
    if not isinstance(cell, (PackedIFCell, PackedPLIFCell)):
        raise TypeError("cell must be a PackedIFCell or PackedPLIFCell")
    if (not isinstance(current, torch.Tensor) or current.layout != torch.strided or
            current.dtype not in (torch.float32, torch.float64)):
        raise TypeError("expected strided float32 or float64 current")
    if current.ndim < 3 or not current.size(0) or not current.size(2):
        raise ValueError("expected [T,N,C,...] with positive T and C")
    w = cell.w if isinstance(cell, PackedPLIFCell) else None
    channel = (current.shape[2],)
    for name, value, shape in (("state", state, current.shape[1:]), ("w", w, ()),
                               ("scale", scale, channel), ("offset", offset, channel)):
        if value is not None and (not isinstance(value, torch.Tensor) or
                                  value.layout != torch.strided or value.shape != shape or
                                  value.device != current.device or value.dtype != current.dtype):
            raise ValueError(f"{name} must have shape {shape} and match current dtype and device")
    config = (cell.decay_input if w is not None else False, cell.v_threshold, cell.v_reset)
    backend = cell.backend if backend is None else backend
    native = use_cuda(current, backend)
    tracing = hasattr(torch, "compiler") and torch.compiler.is_compiling()
    if native and not tracing:
        native = hasattr(cuda_extension(), "temporal_forward_cuda")
        if not native and backend == "cuda":
            raise RuntimeError("rebuild the CUDA extension with packed temporal kernels")
    if not native:
        return _reference(current, state, w, scale, offset, config, cell.alpha, cell.detach_reset)
    inputs = (current, state, w, scale, offset)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        bits, edge, final = _Temporal.apply(*inputs, config, cell.alpha, cell.detach_reset, tracing)
    else:
        bits, final, _, _ = _forward(*inputs, config, False, False, tracing)
        edge = None
    return PackedSpikes._owned(bits, tuple(current.shape), edge), final


class PackedIFSequence(PackedIFCell):
    """PackedIFCell configuration, processing the complete leading time axis."""
    def forward(self, current, state=None, *, scale=None, offset=None):
        return packed_temporal(current, self, state, scale=scale, offset=offset)


class PackedPLIFSequence(PackedPLIFCell):
    """PackedPLIFCell configuration and state_dict, sharing one w across time."""
    def forward(self, current, state=None, *, scale=None, offset=None):
        return packed_temporal(current, self, state, scale=scale, offset=offset)
