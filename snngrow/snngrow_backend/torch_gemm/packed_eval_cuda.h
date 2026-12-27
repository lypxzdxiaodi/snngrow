// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>

// Frozen-BN inference from rest. With mean and invstd, scale/offset are
// gamma/beta. Without them, scale/offset are the folded affine parameters.
at::Tensor packed_eval_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& mean,
    const std::optional<at::Tensor>& invstd, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& skip,
    bool decay_input, double threshold, std::optional<double> reset);

// Projected Spiking shortcut: both currents use separate, unfurled torch BN.
at::Tensor packed_eval_projection_cuda(
    const at::Tensor& current, const at::Tensor& mean, const at::Tensor& invstd,
    const at::Tensor& gamma, const at::Tensor& beta, const std::optional<at::Tensor>& w,
    const at::Tensor& shortcut, const at::Tensor& skip_mean, const at::Tensor& skip_invstd,
    const at::Tensor& skip_gamma, const at::Tensor& skip_beta,
    bool decay_input, double threshold, std::optional<double> reset);
