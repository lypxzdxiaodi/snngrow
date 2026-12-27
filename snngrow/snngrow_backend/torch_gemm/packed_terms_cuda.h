// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

// Shared, bias-free OIHW filter over 2-8 independent packed NCHW inputs.
// The sum of the inputs is numeric. Repeated payloads are counted repeatedly.
at::Tensor packed_terms_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);

// Same validation and accumulation order with an alternative spatial tile.
at::Tensor packed_ordered_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
