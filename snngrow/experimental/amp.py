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
