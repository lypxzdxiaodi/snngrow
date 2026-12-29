// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

// FP16/BF16 weight storage, packed LSB-first spikes, FP32 currents.
at::Tensor packed_linear_amp_cuda(const at::Tensor& data, const at::Tensor& weight,
                                  int64_t rows);

at::Tensor packed_conv2d_amp_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups);
