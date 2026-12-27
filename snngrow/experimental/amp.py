# SPDX-License-Identifier: Apache-2.0
"""CUDA autocast policy shared by the packed synapses.

Keep master parameters, bias, current, membrane state and gradients in FP32.
Only the weights read by the gate kernels change precision. Their rounded
values also determine dInput. Never round a loss-scaled dOutput to FP16.
"""
from contextlib import contextmanager

import torch


def autocast_weight(weight):
    """Called only on the native CUDA path, inside the autograd function."""
    if not torch.is_autocast_enabled():
        return weight
    dtype = (torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype")
             else torch.get_autocast_gpu_dtype())
    if dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("packed CUDA autocast requires float16 or bfloat16")
    return weight.to(dtype=dtype)


class FP32Readout(torch.nn.Linear):
    """Linear classifier for pooled numeric rates with FP32 AMP arithmetic.

    Gates still consume packed spikes and autocast weights. The final dense
    classifier runs outside autocast, so its logits and loss-scaled gradients
    avoid a half-precision cast. Use FP32 parameters and pooled FP32 inputs.
    Converting an already rounded feature to FP32 cannot recover its low bits.
    Parameter names and shapes match nn.Linear.
    """
    def forward(self, input):
        if (self.weight.dtype != torch.float32 or
                self.bias is not None and self.bias.dtype != torch.float32):
            raise TypeError("FP32Readout needs FP32 parameters")
        if not isinstance(input, torch.Tensor) or input.dtype not in (
                torch.float32, torch.float16, torch.bfloat16):
            raise TypeError("expected FP32, FP16 or BF16 numeric rates")
        with torch.autocast(input.device.type, enabled=False):
            return torch.nn.functional.linear(input.float(), self.weight, self.bias)


class _GateWeight(torch.autograd.Function):
    """Round for the gate and dInput only. Preserve the full master gradient."""
    @staticmethod
    def forward(ctx, w, dtype):
        return w.to(dtype).float()

    @staticmethod
    def backward(ctx, dw):
        return dw, None


def dense_gate_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1,
                      *, pad_kernel_row=False):
    """Native-layout numerical reference for packed CUDA autocast.

    This is a dense torch convolution for independent comparisons or dense
    branches of hybrid models. It takes FP32 numeric inputs, never PackedSpikes.
    Inside CUDA AMP, round the FP32 master for the gate and dInput only.
    Keep currents and the gradient to the master in FP32. Follow directly
    with FP32 BatchNorm and neuron parameters. The surrounding autocast
    state and the caller's TF32, cuDNN and reduction settings are preserved.
    Disable TF32 separately for full-precision comparisons. Per-tap addition
    order and neuron FMA can still cause threshold flips.

    With pad_kernel_row=True, append a zero row to the effective filter and
    a matching zero border to the input. For example, a 3x3 filter becomes
    4x3 without shifting the receptive field or changing the output shape.
    This can change the cuDNN reduction on small maps. It costs extra storage
    and work, and does not guarantee a particular algorithm or precision.
    """
    if (not isinstance(input, torch.Tensor) or input.dtype != torch.float32
            or weight.dtype != torch.float32 or (bias is not None and bias.dtype != torch.float32)):
        raise TypeError("expected dense FP32 inputs and FP32 master parameters")
    if input.is_cuda and torch.is_autocast_enabled():
        dtype = (torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype")
                 else torch.get_autocast_gpu_dtype())
        if dtype not in (torch.float16, torch.bfloat16):
            raise TypeError("expected FP16 or BF16 CUDA autocast")
        weight = _GateWeight.apply(weight, dtype)
    if not isinstance(pad_kernel_row, bool):
        raise TypeError("pad_kernel_row must be a bool")
    with torch.autocast(input.device.type, enabled=False):
        if pad_kernel_row:
            if isinstance(padding, str):
                raise ValueError("pad_kernel_row requires numeric padding")
            # Increasing kernel height by one increases its effective height
            # by dilation[0]. Preserve all output centers, including borders.
            extra = dilation if isinstance(dilation, int) else dilation[0]
            input = torch.nn.functional.pad(input, (0, 0, 0, extra))
            weight = torch.nn.functional.pad(weight, (0, 0, 0, 1))
        return torch.nn.functional.conv2d(input, weight, bias, stride, padding, dilation, groups)


@contextmanager
def rounded_cupy_plif(model, *, require_all=False):
    """Round the FP32 PLIF charge product before addition on this SJ model.

    Use around forward calls of a SpikingJelly 0.0.0.0.14 model with FP32
    CuPy multi-step PLIF neurons. The input-decay form matches packed
    charge order. With decay_input=False the original SJ expression order
    is preserved. The threshold, reset, surrogate, backward kernel and CuPy
    compiler options are unchanged. Other neurons are ignored.

    Yields a tuple of adapted module names. Set require_all=True to verify
    that every adapted kernel ran and at least one was present.
    Contexts may be nested, but
    concurrent forwards on the same model must not overlap the context.
    State, training mode and gradients remain under caller control.
    """
    from spikingjelly.activation_based import neuron
    from spikingjelly.activation_based.auto_cuda.neuron_kernel import ParametricLIFNodeFPTTKernel

    class RoundedPLIFKernel(ParametricLIFNodeFPTTKernel):
        used = False

        def __call__(self, *args, **kwargs):
            super().__call__(*args, **kwargs)
            self.used = True

        def check_attributes(self, **attributes):
            if not super().check_attributes(**attributes):
                raise ValueError("rounded PLIF needs FP32 input and fixed neuron settings")
            return True

        def neuronal_charge(self):
            # Only the charge product is rounded separately. SJ still emits
            # its own firing, reset, loop and memory operations.
            v = "v_v_seq[t]"
            leak = f"__fsub_rn({v}, v_reset)" if self.hard_reset else v
            if self.decay_input:
                delta = f"__fmul_rn(__fsub_rn(x_seq[t], {leak}), decay[0])"
            else:
                delta = f"__fsub_rn(x_seq[t], __fmul_rn({leak}, decay[0]))"
            return f"h_seq[t] = __fadd_rn({v}, {delta});"

    saved, names = [], []
    try:
        for name, cell in model.named_modules():
            if not isinstance(cell, neuron.ParametricLIFNode) or cell.backend != "cupy":
                continue
            if cell.step_mode != "m" or cell.w.dtype != torch.float32:
                raise ValueError("expected FP32 SJ multi-step CuPy PLIF neurons")
            kernel = RoundedPLIFKernel(decay_input=cell.decay_input, dtype="float",
                                       hard_reset=cell.v_reset is not None)
            saved.append((cell, cell.forward_kernel))
            cell.forward_kernel = kernel
            names.append(name)
        if require_all and not names:
            raise ValueError("expected at least one CuPy PLIF neuron")
        yield tuple(names)
        if require_all and any(not isinstance(c.forward_kernel, RoundedPLIFKernel)
                               or not c.forward_kernel.used for c, _ in saved):
            raise RuntimeError("not all rounded PLIF neurons executed")
    finally:
        for cell, previous in reversed(saved):
            cell.forward_kernel = previous
