// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

// Flat temporal replay after PyTorch BN. Returns dx, d(initial state), d(w).
// For native training BN: save one rounding selector per activation.
at::Tensor bn_rounding_cuda(const at::Tensor& x, const at::Tensor& normalized,
                            const at::Tensor& mean, const at::Tensor& inv,
                            const at::Tensor& gamma, const at::Tensor& beta);
std::vector<at::Tensor> replay_stats_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay, double threshold,
    std::optional<double> reset, double alpha, bool detach,
    const std::optional<at::Tensor>& identity, const std::vector<at::Tensor>& recipe);

std::vector<at::Tensor> replay_normalized_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay, double threshold,
    std::optional<double> reset, double alpha, bool detach,
    const std::optional<at::Tensor>& identity);

// Returns d(normalized current), d(initial state), d(w), d(scale), d(offset).
// The first derivative is with respect to x * scale + offset, not x.
std::vector<at::Tensor> replay_backward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& ds, const std::optional<at::Tensor>& dv,
    bool decay, double threshold, std::optional<double> reset, double alpha, bool detach);

// The first derivative is also the derivative of the numeric shortcut.
std::vector<at::Tensor> replay_skip_backward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& ds, const std::optional<at::Tensor>& dv,
    bool decay, double threshold, std::optional<double> reset, double alpha, bool detach,
    const at::Tensor& identity);
