// SPDX-License-Identifier: Apache-2.0
#include "packed_skip_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <algorithm>

namespace {
// Read four adjacent bits into predicates alongside the numeric skip sum.
template <int Width>
__global__ void add(const float* current, const uint8_t* data, float* out, int64_t n) {
    using Values = cutlass::AlignedArray<float, Width>;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * Width;
         i < n; i += int64_t(gridDim.x) * blockDim.x * Width) {
        const unsigned gate = data[i >> 3] >> (i & 7);
        if (i + Width <= n) {
            Values x = reinterpret_cast<const Values*>(current)[i / Width];
            #pragma unroll
            for (int k = 0; k < Width; ++k) x[k] += float((gate >> k) & 1);
            reinterpret_cast<Values*>(out)[i / Width] = x;
        } else {
            for (int k = 0; i + k < n; ++k)
                out[i + k] = current[i + k] + float((gate >> k) & 1);
        }
    }
}
}  // namespace

at::Tensor packed_skip_cuda(const at::Tensor& current, const at::Tensor& data) {
    TORCH_CHECK(current.is_cuda() && current.device() == data.device() &&
                current.layout() == at::kStrided && current.scalar_type() == at::kFloat &&
                data.dim() == 1 && data.scalar_type() == at::kByte && data.is_contiguous(),
                "expected strided CUDA FP32 current and flat contiguous packed uint8 input");
    const auto n = current.numel();
    TORCH_CHECK(data.numel() == n / 8 + (n % 8 != 0), "mismatched spike payload length");
    const c10::cuda::CUDAGuard guard(current.device());
    auto result = at::empty(current.sizes(), current.options());
    if (n) {
        const auto x = current.resolve_neg().contiguous();
        auto ptr = x.data_ptr<float>();
        const bool vector = reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
        const int grid = std::min<int64_t>((n - 1) / (256 * (vector ? 4 : 1)) + 1, 65535);
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (vector) add<4><<<grid, 256, 0, stream>>>(ptr, data.data_ptr<uint8_t>(), result.data_ptr<float>(), n);
        else add<1><<<grid, 256, 0, stream>>>(ptr, data.data_ptr<uint8_t>(), result.data_ptr<float>(), n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}
