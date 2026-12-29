// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>

// The logical tensor is flattened in row-major order. There is no row padding.
at::Tensor pack_cuda(const at::Tensor& spikes);
at::Tensor threshold_pack_cuda(const at::Tensor& voltage);
at::Tensor unpack_cuda(const at::Tensor& data, int64_t count);

// Private kernels. The Python autograd.Function supplies the derivative.
// X[M,K] @ weight[N,K].T -> [M,N]
at::Tensor packed_linear_cuda(const at::Tensor& data, const at::Tensor& weight,
                              int64_t rows);
// grad[M,N].T @ X[M,K] -> [N,K]
at::Tensor packed_linear_dw_cuda(const at::Tensor& data, const at::Tensor& grad,
                                 int64_t features);
