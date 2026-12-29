# SPDX-License-Identifier: Apache-2.0
"""Optional dense controls for benchmark_real_triple, never used by the model."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _sum(a, b, c, output, PACKED: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if PACKED:
        byte = pos >> 3
        left = tl.load(a + byte).to(tl.int32)
        right = tl.load(b + byte).to(tl.int32)
        third = tl.load(c + byte).to(tl.int32)
        shift = pos & 7
        value = ((left >> shift) & 1) + ((right >> shift) & 1) + ((third >> shift) & 1)
    else:
        value = tl.load(a + pos) + tl.load(b + pos) + tl.load(c + pos)
    tl.store(output + pos, value.to(tl.float32))


def sum_inputs(inputs, shape, *, packed):
    """Materialize exactly one FP32 current-count input to the cuDNN control."""
    n = math.prod(shape)
    block = 1024
    dtype = torch.uint8 if packed else torch.float32
    if (n < 1 or n >= 2**31 or n % block or len(inputs) != 3
            or any(x.dtype != dtype or not x.is_cuda or not x.is_contiguous()
                   or x.device != inputs[0].device
                   or x.numel() != (n // 8 if packed else n) for x in inputs)):
        raise ValueError("expected three contiguous whole-block inputs on one GPU")
    with torch.cuda.device(inputs[0].device):
        out = torch.empty(shape, device=inputs[0].device, dtype=torch.float32)
        _sum[(n // block,)](*inputs, out, packed, block)
    return out
