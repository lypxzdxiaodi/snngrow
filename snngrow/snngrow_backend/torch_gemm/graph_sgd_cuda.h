// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>

// Internal CUDA Graph primitive. The caller publishes parameter and buffer
// version increments after replay, never during capture.
void graph_sgd_cuda(at::Tensor parameter, const at::Tensor& gradient,
                    const std::optional<at::Tensor>& buffer, const at::Tensor& rate,
                    double momentum, double decay);
