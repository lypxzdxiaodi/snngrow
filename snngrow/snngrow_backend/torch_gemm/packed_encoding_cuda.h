// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>

// Append one frame to an existing LSB-first stream. Earlier bits are
// preserved and the unused high bits of the last written byte are cleared.
void rate_frame_cuda(const at::Tensor& images, const at::Tensor& random,
                     at::Tensor data, int64_t bit_offset);
at::Tensor latency_pack_cuda(const at::Tensor& images, int64_t steps);
at::Tensor repeat_pack_cuda(const at::Tensor& data, int64_t count, int64_t steps);
