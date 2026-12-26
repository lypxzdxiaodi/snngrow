/***************************************************************************************************
 * Copyright 2024 Beijing Institute of Technology AETAS Lab. and Utarn Technology Co., Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 **************************************************************************************************/
#include <ATen/ATen.h>
#include <ATen/NamedTensorUtils.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <vector>

#include "spike_gemm_cuda.h"
#include "cutlass_spike_gemm.h"

namespace {

// Fold all rows on the left into a single GEMM. The right operand is [K]
// or [K, N]. Explicit sizes avoid reshape(-1, 0) on an empty contraction.
at::Tensor folded_gemm(const at::Tensor& lhs, const at::Tensor& rhs) {
  const auto k = lhs.size(-1);
  const auto n = rhs.dim() == 1 ? 1 : rhs.size(1);
  std::vector<int64_t> shape = lhs.sizes().vec();
  shape.pop_back();
  if (rhs.dim() == 2) {
    shape.push_back(n);
  }

  const auto options = lhs.options().dtype(at::kFloat);
  if (!lhs.numel() || !rhs.numel()) {
    return at::zeros(shape, options);
  }

  const auto m = lhs.numel() / k;
  TORCH_CHECK(m <= INT_MAX && n <= INT_MAX && k <= INT_MAX,
              "spike_gemm_cuda: problem exceeds CUTLASS int32 dimensions");
  auto a = lhs.resolve_neg().contiguous().view({m, k});
  auto b = rhs.resolve_neg().contiguous().view({k, n});
  auto out = at::empty({m, n}, options);
  if (a.scalar_type() == at::kBool) {
    cutlass_spike_gemm<bool, float>(a, b, out);
  } else {
    cutlass_spike_gemm<float, bool>(a, b, out);
  }
  return out.view(shape);
}

}  // namespace

at::Tensor spike_gemm_cuda(at::Tensor a, at::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.device() == b.device(),
              "spike_gemm_cuda: expected inputs on the same CUDA device");
  TORCH_CHECK(a.layout() == at::kStrided && b.layout() == at::kStrided,
              "spike_gemm_cuda: expected strided inputs");
  TORCH_CHECK((a.scalar_type() == at::kBool && b.scalar_type() == at::kFloat) ||
              (a.scalar_type() == at::kFloat && b.scalar_type() == at::kBool),
              "spike_gemm_cuda: expected one bool and one float32 input");
  TORCH_CHECK(a.dim() && b.dim() && (a.dim() <= 2 || b.dim() <= 2),
              "spike_gemm_cuda: expected vectors or matrices with at most one batched operand");
  TORCH_CHECK(a.size(-1) == b.size(b.dim() == 1 ? 0 : -2),
              "spike_gemm_cuda: incompatible shapes ", a.sizes(), " and ", b.sizes());
  TORCH_CHECK(!at::GradMode::is_enabled() || !(a.requires_grad() || b.requires_grad()),
              "spike_gemm_cuda: use the SNNGrow linear function for autograd");

  const c10::cuda::CUDAGuard guard(a.device());
  const auto names = at::namedinference::compute_matmul_outnames(a, b);
  at::Tensor result;
  {
    at::NoNamesGuard no_names;
    if (b.dim() <= 2) {
      result = folded_gemm(a, b);
    } else {
      // A @ (..., K, N) = ((..., N, K) @ A.T).T. A vector drops M.
      result = folded_gemm(b.transpose(-1, -2), a.t());
      if (a.dim() == 2) {
        result = result.transpose(-1, -2).contiguous();
      }
    }
  }
  at::namedinference::propagate_names_if_nonempty(result, names);
  return result;
}
