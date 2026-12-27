// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

at::Tensor packed_scale_cuda(const at::Tensor& data, double value,
                             std::vector<int64_t> shape, bool use_double);

at::Tensor packed_mul_cuda(const at::Tensor& data, const at::Tensor& value,
                           std::vector<int64_t> shape, bool reduce_scalar);
