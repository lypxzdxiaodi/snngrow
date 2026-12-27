// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

// Numeric SEW-ADD convolution without bias. One FP32 fused multiply-add
// per input channel and tap, using the exact number of active terms.
at::Tensor packed_counted_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
