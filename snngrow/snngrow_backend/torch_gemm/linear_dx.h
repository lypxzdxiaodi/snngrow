// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>

at::Tensor packed_linear_dx_cuda(const at::Tensor& grad, const at::Tensor& weight);
