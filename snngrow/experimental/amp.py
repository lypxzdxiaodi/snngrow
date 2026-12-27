# SPDX-License-Identifier: Apache-2.0
"""CUDA autocast policy shared by the packed synapses.

Keep master parameters, bias, current, membrane state and gradients in FP32.
Only the weights read by the gate kernels change precision. Their rounded
values also determine dInput. Never round a loss-scaled dOutput to FP16.
"""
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
