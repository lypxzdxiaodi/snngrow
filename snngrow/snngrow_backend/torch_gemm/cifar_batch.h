// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <vector>

std::vector<at::Tensor> cifar_batch_cpu(
    const at::Tensor& data, const at::Tensor& labels, const at::Tensor& values,
    const std::vector<int64_t>& indices, bool train, bool pin);
