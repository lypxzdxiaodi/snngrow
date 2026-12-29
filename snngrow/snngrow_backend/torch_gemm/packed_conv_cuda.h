// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

at::Tensor sew_dx_8x8_cuda(const at::Tensor& grad, const at::Tensor& weight);

// The payload is a single LSB-first bit stream, with no row or channel padding.
at::Tensor packed_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups);

at::Tensor packed_conv2d_dw_cuda(
    const at::Tensor& data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
