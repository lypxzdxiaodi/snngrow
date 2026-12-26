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

#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "gemm/device/gemm_spike.h"

#include <c10/cuda/CUDAStream.h>

#include "cutlass_spike_gemm.h"

template <typename A, typename B>
void cutlass_spike_gemm(const at::Tensor& a, const at::Tensor& b, at::Tensor& out) {
  using RowMajor = cutlass::layout::RowMajor;
  using Gemm = cutlass::gemm::device::GemmSpike<
      A, RowMajor, B, RowMajor, float, RowMajor, float,
      cutlass::arch::OpClassSimt, cutlass::arch::Sm80>;

  const int m = a.size(0);
  const int k = a.size(1);
  const int n = b.size(1);
  // Use packed row strides even for size-1 dimensions, whose logical
  // PyTorch stride can be arbitrary despite is_contiguous() being true.
  typename Gemm::Arguments args(
      {m, n, k},
      {a.data_ptr<A>(), k}, {b.data_ptr<B>(), n},
      {out.data_ptr<float>(), n}, {out.data_ptr<float>(), n},
      {1.0f, 0.0f});

  const auto supported = Gemm::can_implement(args);
  TORCH_CHECK(supported == cutlass::Status::kSuccess,
              "CUTLASS spike GEMM cannot implement (", m, ", ", n, ", ", k,
              "): ", cutlass::cutlassGetStatusString(supported));

  Gemm op;
  const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());
  const auto status = op(args, nullptr, stream.stream());
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS spike GEMM failed (", m, ", ", n, ", ", k,
              "): ", cutlass::cutlassGetStatusString(status));
}

template void cutlass_spike_gemm<bool, float>(
    const at::Tensor&, const at::Tensor&, at::Tensor&);
template void cutlass_spike_gemm<float, bool>(
    const at::Tensor&, const at::Tensor&, at::Tensor&);
