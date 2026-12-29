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

// Direct forward for a validated PackedAddPair payload (five counts per byte).
// Shared [Cout, Cin, 3, 3] filter, 32x32 NCHW, unit stride and zero padding 1.
// Cin % 32 == 0, Cout % 8 == 0. The output current is always FP32.
at::Tensor packed_pair_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape);

// Prepared two-plane compute layout with one stripe index per 32 channels.
// Only consume the result of prepare_add_pair_cuda here.
at::Tensor prepare_add_pair_cuda(const at::Tensor& a, const at::Tensor& b);
at::Tensor prepared_pair_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape);
