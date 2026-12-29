// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

// Post-reduction training step for replay. Returns [3,C] containing inverse
// standard deviations, scale and offset, and updates the running buffers.
at::Tensor packed_bn_coefficients_cuda(
    const at::Tensor& mean, const at::Tensor& var, const std::optional<at::Tensor>& gamma,
    const std::optional<at::Tensor>& beta, at::Tensor running_mean, at::Tensor running_var,
    at::Tensor batches, int64_t count, double eps, std::optional<double> momentum);

// Both APIs return (dCurrent, dGamma). dBeta is already available as doffset.
std::tuple<at::Tensor, at::Tensor> packed_bn_grad_cuda(
    const at::Tensor& dy, const at::Tensor& current, const at::Tensor& scale,
    const at::Tensor& mean, const at::Tensor& invstd, const at::Tensor& dscale,
    const at::Tensor& doffset, bool training);

// Eager backward only. Consumes a private contiguous temporary and returns
// dCurrent in its storage. Do not pass the caller's upstream gradient here.
std::tuple<at::Tensor, at::Tensor> packed_bn_grad_inplace_cuda(
    const at::Tensor& dy, const at::Tensor& current, const at::Tensor& scale,
    const at::Tensor& mean, const at::Tensor& invstd, const at::Tensor& dscale,
    const at::Tensor& doffset, bool training);
