// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <vector>

// Return one exact int64 count per consecutive plane of 'pixels' bits.
at::Tensor packed_spatial_count_cuda(const at::Tensor& data, int64_t planes, int64_t pixels);

at::Tensor packed_add_pool_cuda(std::vector<at::Tensor> data, int64_t planes, int64_t pixels);
