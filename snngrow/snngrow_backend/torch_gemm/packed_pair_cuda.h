// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <tuple>

at::Tensor encode_add_pair_cuda(const at::Tensor& a, const at::Tensor& b, int64_t n);
std::tuple<at::Tensor, at::Tensor> decode_add_pair_cuda(const at::Tensor& src, int64_t n);
