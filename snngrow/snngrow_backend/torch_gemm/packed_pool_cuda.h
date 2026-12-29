// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

at::Tensor packed_max_pool2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape, std::vector<int64_t> kernel,
    std::vector<int64_t> stride, std::vector<int64_t> padding);

at::Tensor packed_max_pool2d_dx_cuda(
    const at::Tensor& data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride, std::vector<int64_t> padding);
