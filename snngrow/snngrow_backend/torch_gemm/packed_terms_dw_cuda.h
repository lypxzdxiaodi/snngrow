// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

// Numeric sum of 2..8 independent LSB-first NCHW spike streams.
at::Tensor packed_terms_dw_cuda(
    std::vector<at::Tensor> data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
