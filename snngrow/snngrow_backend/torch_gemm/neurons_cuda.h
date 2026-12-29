// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

// w absent selects IF, w present selects PLIF. A null reset means soft reset.
std::vector<at::Tensor> neuron_step_cuda(
    const at::Tensor& input, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope);

std::vector<at::Tensor> neuron_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& slope,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay_input, double threshold,
    std::optional<double> reset, double alpha, bool detach_reset,
    bool need_input, bool need_state, bool need_w);
