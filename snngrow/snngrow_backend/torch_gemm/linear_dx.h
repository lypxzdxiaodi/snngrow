// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>

at::Tensor packed_linear_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
at::Tensor pointwise_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
at::Tensor pointwise_stride2_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
at::Tensor pointwise_4x4_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
at::Tensor grouped_pointwise_dx_cuda(const at::Tensor& grad, const at::Tensor& weight,
                                      int64_t groups);
