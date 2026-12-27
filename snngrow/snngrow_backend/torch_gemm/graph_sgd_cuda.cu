// SPDX-License-Identifier: Apache-2.0
#include "graph_sgd_cuda.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace {

// Match FP32 SGD's add(alpha=...) FMA and separate momentum mul/add.
// Do not overwrite the exposed gradients or allocate a direction tensor.
__global__ void sgd(float* __restrict__ p, const float* __restrict__ g,
                    float* __restrict__ v, const float* __restrict__ lr,
                    int64_t count, float momentum, float decay) {
    const float alpha = -*lr;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        const float x = p[i];
        float direction = decay == 0.f ? g[i] : __fmaf_rn(decay, x, g[i]);
        if (v) {
            direction = __fadd_rn(__fmul_rn(v[i], momentum), direction);
            v[i] = direction;
        }
        p[i] = __fmaf_rn(alpha, direction, x);
    }
}

}  // namespace

void graph_sgd_cuda(at::Tensor parameter, const at::Tensor& gradient,
                    const std::optional<at::Tensor>& buffer, const at::Tensor& rate,
                    double momentum, double decay) {
    const auto valid = [&](const at::Tensor& t) {
        return t.is_cuda() && t.device() == parameter.device() && t.scalar_type() == at::kFloat
            && t.layout() == at::kStrided && t.is_contiguous() && !t.is_neg();
    };
    TORCH_CHECK(valid(parameter) && valid(gradient) && gradient.sizes() == parameter.sizes()
                && valid(rate) && rate.numel() == 1, "expected matching contiguous CUDA FP32 SGD tensors");
    TORCH_CHECK(std::isfinite(momentum) && momentum >= 0 && std::isfinite(decay) && decay >= 0
                && bool(buffer) == (momentum > 0), "invalid SGD settings");
    at::assert_no_overlap(parameter, gradient);
    at::assert_no_overlap(parameter, rate);
    if (buffer) {
        TORCH_CHECK(valid(*buffer) && buffer->sizes() == parameter.sizes(), "invalid SGD momentum");
        at::assert_no_overlap(*buffer, parameter);
        at::assert_no_overlap(*buffer, gradient);
        at::assert_no_overlap(*buffer, rate);
    }
    const auto count = parameter.numel();
    if (!count) return;
    const c10::cuda::CUDAGuard guard(parameter.device());
    const auto blocks = std::min<int64_t>(65535, (count - 1) / 256 + 1);
    sgd<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        parameter.data_ptr<float>(), gradient.data_ptr<float>(),
        buffer ? buffer->data_ptr<float>() : nullptr, rate.data_ptr<float>(),
        count, static_cast<float>(momentum), static_cast<float>(decay));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
