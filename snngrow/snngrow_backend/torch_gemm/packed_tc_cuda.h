// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

at::Tensor packed_tc_cuda(std::vector<at::Tensor> data, const at::Tensor& operand,
                          std::vector<int64_t> shape, int64_t stride, bool dw);

at::Tensor packed_tc_point_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
