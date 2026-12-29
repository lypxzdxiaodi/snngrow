# SPDX-License-Identifier: Apache-2.0
"""Opt-in research APIs. No replacement of the stable SNNGrow backend."""
from . import _ops as _ops
from .packed import PackedSpikes
from .transport import PackedAddPair
from .amp import FP32Readout, dense_gate_conv2d, rounded_cupy_plif
from .tensorcore import packed_tensor_cores
from .multiply import packed_mul
from .linear import PackedLinear, linear_reference, packed_linear
from .conv import PackedConv2d, conv2d_reference, packed_conv2d
from .surrogate import PackedSigmoid, packed_sigmoid
from .lif import PackedLIFCell
from .neurons import PackedIFCell, PackedPLIFCell
from .temporal import PackedIFSequence, PackedPLIFSequence, packed_temporal
from .block import PackedConvBNNeuron
from .skip import packed_skip_add
from .terms import packed_terms_conv2d
from .encoding import encode_rate, encode_latency, encode_static
from .spatial import (PackedAdaptiveAvgPool2d, PackedAdaptiveMaxPool2d, PackedResidualMany,
                      packed_adaptive_avg_pool2d, packed_adaptive_max_pool2d, packed_residual_many)
from .resnet import (PackedBasicBlock, PackedResNet, packed_spiking_resnet18,
                     packed_spiking_resnet34, packed_sew_resnet18, packed_sew_resnet34)
from .norm import PackedBatchNorm2d, packed_batch_norm2d
from .inference import PackedInference
from .training_graph import PackedTrainingGraph
from .training_schedule import calibrate_training_graph
from .edges import PackedDropout, PackedResidual, packed_residual
from .pool import PackedMaxPool2d, packed_max_pool2d
from .reduce import (PackedGlobalSumPool2d, PackedGlobalAvgPool2d,
                     packed_global_sum_pool2d, packed_global_avg_pool2d)

__all__ = [
    "FP32Readout", "rounded_cupy_plif",
    "dense_gate_conv2d", "packed_tensor_cores",
    "PackedAddPair",
    "PackedSpikes", "PackedLinear", "PackedConv2d", "PackedSigmoid", "PackedLIFCell",
    "PackedIFCell", "PackedPLIFCell", "PackedBatchNorm2d", "packed_batch_norm2d",
    "PackedIFSequence", "PackedPLIFSequence", "packed_temporal",
    "PackedConvBNNeuron",
    "PackedInference",
    "PackedTrainingGraph",
    "calibrate_training_graph",
    "packed_skip_add",
    "packed_terms_conv2d",
    "encode_rate", "encode_latency", "encode_static",
    "PackedAdaptiveAvgPool2d", "PackedAdaptiveMaxPool2d", "PackedResidualMany",
    "packed_adaptive_avg_pool2d", "packed_adaptive_max_pool2d", "packed_residual_many",
    "PackedBasicBlock", "PackedResNet", "packed_spiking_resnet18", "packed_spiking_resnet34",
    "packed_sew_resnet18", "packed_sew_resnet34",
    "PackedDropout", "PackedResidual", "packed_residual",
    "packed_linear", "packed_conv2d", "packed_sigmoid", "packed_mul",
    "linear_reference", "conv2d_reference",
    "PackedMaxPool2d", "packed_max_pool2d",
    "PackedGlobalSumPool2d", "PackedGlobalAvgPool2d",
    "packed_global_sum_pool2d", "packed_global_avg_pool2d",
]
