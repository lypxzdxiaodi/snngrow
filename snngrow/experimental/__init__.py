# SPDX-License-Identifier: Apache-2.0
"""Opt-in research APIs. No replacement of the stable SNNGrow backend."""
from .packed import PackedSpikes
from .linear import linear_reference

__all__ = ["PackedSpikes", "linear_reference"]
