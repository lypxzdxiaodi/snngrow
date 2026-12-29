// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

std::vector<at::Tensor> packed_block_cuda(
    const at::Tensor& data, const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& mean, const at::Tensor& variance, const std::optional<at::Tensor>& gamma,
    const std::optional<at::Tensor>& beta, const std::optional<at::Tensor>& initial,
    const std::optional<at::Tensor>& w, std::vector<int64_t> shape, int64_t groups,
    double eps, bool decay, double threshold, std::optional<double> reset);
