// SPDX-License-Identifier: Apache-2.0
#include "linear_dx.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>

namespace {
// Present X^T to column-major cuBLAS. Both physical layouts (including
// padded leading dimensions) can be used without a device-side copy.
struct BlasOperand {
  at::Tensor value;
  cublasOperation_t op;
  int ld;

  explicit BlasOperand(const at::Tensor& x) : value(x.resolve_neg()) {
    const auto in_range = [](int64_t n) { return n <= std::numeric_limits<int>::max(); };
    if (value.stride(0) == 1 && value.stride(1) >= value.size(0) && in_range(value.stride(1))) {
      op = CUBLAS_OP_T;
      ld = int(value.stride(1));
    } else {
      if (value.stride(1) != 1 || value.stride(0) < value.size(1) || !in_range(value.stride(0))) {
        value = value.contiguous();
      }
      op = CUBLAS_OP_N;
      ld = value.size(0) == 1 ? int(value.size(1)) : int(value.stride(0));
    }
  }
};
}  // namespace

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
  // A reduced loss often broadcasts one gradient across all samples. Narrow
  // before resolving negative views or unsupported column strides, otherwise
  // contiguous() can materialize the entire repeated input to cuBLAS.
  const bool repeated = m > 1 && grad.stride(0) == 0;
  const int64_t rows = repeated ? 1 : m;
  auto dx = at::empty({rows, n}, weight.options());
  const BlasOperand g(repeated ? grad.narrow(0, 0, 1) : grad), w(weight);
  // Row-major dx = g @ w becomes column-major dx^T = w^T @ g^T.
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  at::cuda::blas::PointerModeGuard mode(handle, CUBLAS_POINTER_MODE_HOST);
  const float alpha = 1.f, beta = 0.f;
  TORCH_CUDABLAS_CHECK(cublasSgemm(handle, w.op, g.op, n, rows, k,
      &alpha, w.value.data_ptr<float>(), w.ld, g.value.data_ptr<float>(), g.ld,
      &beta, dx.data_ptr<float>(), n));
  // Materialize the result so that callers may safely update individual rows.
  if (repeated) return dx.expand({m, n}).contiguous();
  return dx;
}

// Each group's channels are interleaved in an NHWC row. Treat groups as
// the batch of a strided SGEMM. No channel gather or im2col workspace.
at::Tensor grouped_pointwise_dx_cuda(const at::Tensor& grad, const at::Tensor& weight,
                                      int64_t groups) {
  TORCH_CHECK(grad.is_cuda() && grad.device() == weight.device() &&
              grad.layout() == at::kStrided && weight.layout() == at::kStrided &&
              grad.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat,
              "expected strided CUDA FP32 tensors on the same device");
  TORCH_CHECK(grad.dim() == 4 && grad.is_contiguous(at::MemoryFormat::ChannelsLast) &&
              weight.dim() == 4 && weight.size(2) == 1 && weight.size(3) == 1 &&
              grad.size(1) == weight.size(0), "expected channels-last gradient and 1x1 filter");
  const int64_t co = grad.size(1), width = weight.size(1);
  constexpr auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(groups > 0 && co > 0 && co <= limit && co % groups == 0 &&
              width > 0 && width <= limit / groups && grad.size(2) && grad.size(3) &&
              grad.numel() / co <= limit, "invalid grouped pointwise dimensions");
  const c10::cuda::CUDAGuard guard(grad.device());
  const auto ci = width * groups, per = co / groups, pixels = grad.numel() / co;
  auto dx = at::empty({grad.size(0), grad.size(2), grad.size(3), ci}, weight.options());
  if (pixels) {
    const auto g = grad.resolve_neg().contiguous(at::MemoryFormat::ChannelsLast);
    const auto w = weight.resolve_neg().contiguous();
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    at::cuda::blas::PointerModeGuard mode(handle, CUBLAS_POINTER_MODE_HOST);
    const float alpha = 1.f, beta = 0.f;
    TORCH_CUDABLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, width, pixels, per, &alpha,
        w.data_ptr<float>(), width, width * per, g.data_ptr<float>(), co, per,
        &beta, dx.data_ptr<float>(), ci, width, groups));
  }
  return dx.permute({0, 3, 1, 2});
}

// For ungrouped 1x1, stride 1 and no padding, dX[b] = W^T @ dY[b].
at::Tensor pointwise_dx_cuda(const at::Tensor& grad, const at::Tensor& weight) {
  TORCH_CHECK(grad.is_cuda() && grad.device() == weight.device(),
              "grad and weight must be on the same CUDA device");
  TORCH_CHECK(grad.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
              grad.layout() == at::kStrided && weight.layout() == at::kStrided,
              "expected strided float32 grad and weight");
  TORCH_CHECK(grad.dim() == 4 && weight.dim() == 4 && weight.size(2) == 1 &&
              weight.size(3) == 1 && grad.size(1) == weight.size(0),
              "expected NCHW output gradient and matching [O, I, 1, 1] weight");
  const c10::cuda::CUDAGuard guard(grad.device());
  const auto batch = grad.size(0), co = grad.size(1), ci = weight.size(1);
  const auto h = grad.size(2), w = grad.size(3);
  constexpr auto limit = std::numeric_limits<int>::max();
  TORCH_CHECK(batch <= limit && co > 0 && co <= limit && ci > 0 && ci <= limit &&
              h > 0 && w > 0 && h <= limit / w, "invalid pointwise cuBLAS dimensions");
  if (!batch) return at::empty({0, ci, h, w}, weight.options());
  const auto hw = h * w;
  const auto matrix = weight.squeeze(3).squeeze(2);
  // Logical NCHW, physically NHWC. The permutations and views are metadata
  // only. A single GEMM maps [BHW, O] to [BHW, I], preserving channels-last.
  if (batch <= limit / hw && grad.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    const auto pixels = grad.permute({0, 2, 3, 1}).view({batch * hw, co});
    auto dx = packed_linear_dx_cuda(pixels, matrix);
    return dx.view({batch, h, w, ci}).permute({0, 3, 1, 2});
  }
  // NCHW planes are column-major [HW, O]. Use W here, whereas the linear
  // path uses W^T. Invert the flag to also support padded/transposed W.
  const BlasOperand filter(matrix);
  const auto op = filter.op == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N;
  auto dx = at::empty({batch, ci, h, w}, weight.options());
  const auto g = grad.resolve_neg().contiguous();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  at::cuda::blas::PointerModeGuard mode(handle, CUBLAS_POINTER_MODE_HOST);
  const float alpha = 1.f, beta = 0.f;
  TORCH_CUDABLAS_CHECK(cublasSgemmStridedBatched(
      handle, CUBLAS_OP_N, op, hw, ci, co, &alpha,
      g.data_ptr<float>(), hw, co * hw, filter.value.data_ptr<float>(), filter.ld, 0,
      &beta, dx.data_ptr<float>(), hw, ci * hw, batch));
  return dx;
}
