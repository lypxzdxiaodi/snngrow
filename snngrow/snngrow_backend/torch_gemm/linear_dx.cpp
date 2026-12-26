// SPDX-License-Identifier: Apache-2.0
#include "linear_dx.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>

// The derivative w.r.t. a spike is real-valued. Neither operand is packed.
// Borrow PyTorch's cuBLAS handle to respect its current stream and math mode.
at::Tensor packed_linear_dx_cuda(const at::Tensor& grad, const at::Tensor& weight) {
  TORCH_CHECK(grad.is_cuda() && grad.device() == weight.device(),
              "grad and weight must be on the same CUDA device");
  TORCH_CHECK(grad.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
              grad.layout() == at::kStrided && weight.layout() == at::kStrided,
              "expected strided float32 grad and weight");
  TORCH_CHECK(grad.dim() == 2 && weight.dim() == 2 && grad.size(1) == weight.size(0),
              "expected [rows, out_features] and [out_features, in_features]");
  const c10::cuda::CUDAGuard guard(grad.device());
  const auto m = grad.size(0), n = weight.size(1), k = grad.size(1);
  constexpr auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(m <= limit && n <= limit && k <= limit, "cuBLAS dimensions exceed INT_MAX");
  if (!m || !n || !k) return at::zeros({m, n}, weight.options());
  auto dx = at::empty({m, n}, weight.options());
  const auto g = grad.resolve_neg().contiguous(), w = weight.resolve_neg().contiguous();
  // Row-major dx = g @ w becomes column-major dx^T = w^T @ g^T.
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  at::cuda::blas::PointerModeGuard mode(handle, CUBLAS_POINTER_MODE_HOST);
  const float alpha = 1.f, beta = 0.f;
  TORCH_CUDABLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
      &alpha, w.data_ptr<float>(), n, g.data_ptr<float>(), k, &beta, dx.data_ptr<float>(), n));
  return dx;
}
