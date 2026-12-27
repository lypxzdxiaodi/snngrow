// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

at::Tensor dropout_mask_cuda(const at::Tensor& payload, int64_t count, double p);
at::Tensor residual_add_cuda(const at::Tensor& a, const at::Tensor& b, int64_t count);

// Modes 0, 1, 2 denote AND, IAND, OR. Only a detached dropout mask can
// repeat across time. Its period is expressed in logical bits, not bytes.
at::Tensor edge_gate_cuda(const at::Tensor& a, const at::Tensor& b, int64_t count,
                          int64_t period, int64_t mode, double scale, bool numeric);
std::vector<at::Tensor> edge_gate_backward_cuda(
    const std::optional<at::Tensor>& a, const std::optional<at::Tensor>& b,
    const at::Tensor& grad, int64_t period, int64_t mode, double scale);
std::vector<at::Tensor> dropout_fused_cuda(const at::Tensor& payload, int64_t count,
                                          double p, bool inverted, bool save_mask);
