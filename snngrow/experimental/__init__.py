# SPDX-License-Identifier: Apache-2.0
"""Opt-in research APIs. No replacement of the stable SNNGrow backend."""
from .packed import PackedSpikes
from .linear import PackedLinear, linear_reference, packed_linear
from .conv import PackedConv2d, conv2d_reference, packed_conv2d
from .surrogate import PackedSigmoid, packed_sigmoid
from .lif import PackedLIFCell

__all__ = [
    "PackedSpikes", "PackedLinear", "PackedConv2d", "PackedSigmoid", "PackedLIFCell",
    "packed_linear", "packed_conv2d", "packed_sigmoid",
    "linear_reference", "conv2d_reference",
]
