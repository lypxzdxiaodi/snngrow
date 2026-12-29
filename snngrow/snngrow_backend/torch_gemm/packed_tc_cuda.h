// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

at::Tensor packed_tc_cuda(std::vector<at::Tensor> data, const at::Tensor& operand,
                          std::vector<int64_t> shape, int64_t stride, bool dw);

at::Tensor packed_tc_tiles_cuda(std::vector<at::Tensor> data, std::vector<int64_t> shape);

at::Tensor packed_tc_from_tiles_cuda(const at::Tensor& tiles, const at::Tensor& weight,
                                     int64_t stride);

at::Tensor packed_tc_point_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);

std::vector<at::Tensor> packed_tc_if_cuda(const at::Tensor& current, bool save);
at::Tensor packed_tc_if_backward_cuda(const at::Tensor& voltage, const at::Tensor& ds,
                                      const at::Tensor& dv);

std::vector<at::Tensor> packed_tc_channel_if_cuda(const at::Tensor& current, bool save);
at::Tensor packed_tc_channel_conv_cuda(const at::Tensor& tiles, const at::Tensor& operand, bool dw);
