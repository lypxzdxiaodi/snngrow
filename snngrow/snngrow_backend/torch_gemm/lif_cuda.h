// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

std::vector<at::Tensor> lif_step_cuda(
    const at::Tensor& input, const std::optional<at::Tensor>& state,
    double tau, bool decay_input, double threshold, std::optional<double> reset,
    bool save_voltage);

std::vector<at::Tensor> lif_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, double tau, bool decay_input,
    double threshold, std::optional<double> reset, double alpha,
    bool detach_reset, bool need_input, bool need_state);
