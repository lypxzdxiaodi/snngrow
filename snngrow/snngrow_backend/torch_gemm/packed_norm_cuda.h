// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

std::vector<at::Tensor> packed_batch_norm2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var,
    const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    bool training, double eps);

std::vector<at::Tensor> packed_batch_norm2d_backward_cuda(
    const at::Tensor& data, const at::Tensor& grad, const at::Tensor& mean,
    const at::Tensor& invstd, const std::optional<at::Tensor>& weight,
    bool training, bool need_input);
