# Copyright 2024 Beijing Institute of Technology AETAS Lab. and Utarn Technology Co., Ltd. All rights reserved. 
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from math import prod
from typing import Optional

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from snngrow.base import SpikeTensor


class LinearFunction(Function):
    """First-order autograd for the byte-bool CUTLASS linear layer."""

    @staticmethod
    def forward(
        ctx,
        inputs: SpikeTensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not isinstance(inputs, SpikeTensor):
            raise TypeError("inputs must be a SpikeTensor")
        if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32:
            raise TypeError("weight must be a float32 tensor")
        if (weight.layout != torch.strided or weight.ndim != 2 or
                not inputs.ndim or inputs.shape[-1] != weight.shape[1]):
            raise ValueError("expected inputs [..., in_features] and weight [out_features, in_features]")
        if bias is not None:
            if (not isinstance(bias, torch.Tensor) or bias.layout != torch.strided or
                    bias.shape != (weight.shape[0],) or bias.dtype != weight.dtype or
                    bias.device != weight.device):
                raise ValueError("bias must have shape [out_features] and match weight dtype and device")
        if not weight.is_cuda or inputs.device != weight.device:
            raise ValueError("inputs and weight must be on the same CUDA device")

        # A CPU-only installation can still import snngrow.base.nn and use
        # ordinary (spike_in=False) modules without loading the CUDA extension.
        import snngrow_backend

        ctx.save_for_backward(inputs.elem, weight)
        output = snngrow_backend.spike_gemm_cuda(inputs.elem, weight.t())
        if bias is not None:
            output.add_(bias)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        spikes, weight = ctx.saved_tensors
        rows = prod(spikes.shape[:-1])
        grad = grad_output.reshape(rows, weight.shape[0])
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            with torch.autocast("cuda", enabled=False):
                grad_input = (grad @ weight).reshape(spikes.shape)
        if ctx.needs_input_grad[1]:
            import snngrow_backend

            grad_weight = snngrow_backend.spike_gemm_cuda(
                grad.t(), spikes.reshape(rows, weight.shape[1]))
        if len(ctx.needs_input_grad) == 3 and ctx.needs_input_grad[2]:
            grad_bias = grad.sum(0)
        return grad_input, grad_weight, grad_bias


def linear(
    inputs: SpikeTensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Map CUDA SpikeTensor [..., K] and float32 weights [N, K] to [..., N]."""
    return LinearFunction.apply(inputs, weight, bias)
