// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

// Spatial kernels flatten all leading axes into one plane count.
at::Tensor packed_adaptive_pool2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape, std::vector<int64_t> size,
    bool maximum, bool fp64);
// Only maximum pooling needs a saved payload for replaying the first winner.
at::Tensor packed_adaptive_pool2d_dx_cuda(
    const std::optional<at::Tensor>& data, const at::Tensor& grad,
    std::vector<int64_t> shape, std::vector<int64_t> size);

at::Tensor packed_logic_cuda(std::vector<at::Tensor> data, int64_t n, int64_t mode);
at::Tensor packed_logic_dx_cuda(
    std::vector<at::Tensor> data, const at::Tensor& grad,
    int64_t mode, std::vector<int64_t> needed);
