// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>

at::Tensor packed_skip_cuda(const at::Tensor& current, const at::Tensor& data);
