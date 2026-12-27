// SPDX-License-Identifier: Apache-2.0
#include "packed_bn_grad_cuda.h"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

// Match CUDA lerp's stable branch on each side of |weight| == 0.5.
__device__ __forceinline__ float update_stat(float old, float value, float weight) {
    return fabsf(weight) < .5f ? __fmaf_rn(weight, value - old, old)
                               : __fmaf_rn(old - value, 1.f - weight, value);
}

// The T*N*H*W reduction stays with torch.var_mean. A single CTA handles
// all channels so cumulative momentum consumes the incremented count once.
__global__ void training_coefficients(
    const float* mean, const float* var, const float* gamma, const float* beta,
    float* running_mean, float* running_var, int64_t* batches, float* out,
    int64_t channels, float correction, float eps, bool cumulative, float momentum) {
    __shared__ float factor;
    if (threadIdx.x == 0) {
        const auto n = *batches + 1;
        *batches = n;
        factor = cumulative ? __fdiv_rn(1.f, static_cast<float>(n)) : momentum;
    }
    __syncthreads();
    for (int64_t c = threadIdx.x; c < channels; c += blockDim.x) {
        const float m = mean[c], v = var[c], inv = rsqrtf(v + eps);
        const float a = gamma ? __fmul_rn(inv, gamma[c]) : inv;
        const float b = __fmul_rn(-m, a);
        out[c] = inv;
        out[channels + c] = a;
        out[2 * channels + c] = beta ? b + beta[c] : b;
        running_mean[c] = update_stat(running_mean[c], m, factor);
        running_var[c] = update_stat(running_var[c], __fmul_rn(v, correction), factor);
    }
}

struct Stats {
    const float *scale, *mean, *invstd, *dscale, *doffset;
    float reciprocal;
};

struct Coefficients {
    float scale, mean, shift, slope;

    __device__ __forceinline__ Coefficients(Stats s, int64_t c, bool first, float* dgamma) {
        scale = s.scale[c];
        mean = s.mean[c];
        const float inv = s.invstd[c], db = s.doffset[c];
        // Match the separate FP32 product and subtraction used to form dGamma.
        const float dg = inv * (s.dscale[c] - __fmul_rn(mean, db));
        if (first) dgamma[c] = dg;
        shift = db * s.reciprocal;
        slope = inv * dg * s.reciprocal;
    }
};

// Every aligned CUTLASS fragment belongs to exactly one channel. The lane
// visiting that channel's first pixel in the first sample also writes dGamma.
// dy and dx may be the same allocation. Each lane loads its entire fragment
// before overwriting any of it.
template <int V, bool Training>
__global__ void contiguous_finish(const cutlass::AlignedArray<float, V>* dy,
                                  const cutlass::AlignedArray<float, V>* current,
                                  cutlass::AlignedArray<float, V>* dx, float* dgamma,
                                  Stats s, unsigned count, unsigned channels, unsigned plane) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const unsigned c = (i / plane) % channels;
        const Coefficients coeff(s, c, i == c * plane, dgamma);
        auto grad = dy[i];
        if (Training) {
            const auto x = current[i];
            #pragma unroll
            for (int j = 0; j < V; ++j)
                grad[j] = (grad[j] - coeff.shift) - (x[j] - coeff.mean) * coeff.slope;
        }
        #pragma unroll
        for (int j = 0; j < V; ++j) grad[j] *= coeff.scale;
        dx[i] = grad;
    }
}

// Also support transposed, expanded and lazy negative inputs without ever
// materializing a contiguous time sequence solely to read it.
struct View {
    const float* data;
    int64_t stride[5];
    bool negative;

    explicit View(const at::Tensor& x) : data(x.data_ptr<float>()), negative(x.is_neg()) {
        for (int i = 0; i < 5; ++i) stride[i] = x.stride(i);
    }

    __device__ __forceinline__ float read(int64_t t, int64_t n, int64_t c,
                                          int64_t y, int64_t x) const {
        const int64_t i = t * stride[0] + n * stride[1] + c * stride[2]
                        + y * stride[3] + x * stride[4];
        return negative ? -data[i] : data[i];
    }
};

template <bool Training>
__global__ void strided_finish(View dy, View current, float* dx, float* dgamma, Stats s,
                               int64_t total, int64_t batches, int64_t channels,
                               int64_t plane, int64_t width) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        const int64_t sample = (i / plane) / channels;
        const int64_t t = sample / batches, n = sample % batches;
        const int64_t c = (i / plane) % channels, y = (i % plane) / width, x = i % width;
        const Coefficients coeff(s, c, i == c * plane, dgamma);
        float grad = dy.read(t, n, c, y, x);
        if (Training)
            grad = (grad - coeff.shift) - (current.read(t, n, c, y, x) - coeff.mean) * coeff.slope;
        dx[i] = grad * coeff.scale;
    }
}

unsigned blocks(int64_t n) {
    return static_cast<unsigned>(std::min<int64_t>(65535, 1 + (n - 1) / kThreads));
}

template <int V, bool Training>
void contiguous(const at::Tensor& dy, const at::Tensor& current, const at::Tensor& dx,
                const at::Tensor& dgamma, Stats stats, int64_t plane, cudaStream_t stream) {
    using Fragment = cutlass::AlignedArray<float, V>;
    const unsigned n = dy.numel() / V;
    contiguous_finish<V, Training><<<blocks(n), kThreads, 0, stream>>>(
        reinterpret_cast<const Fragment*>(dy.data_ptr<float>()),
        reinterpret_cast<const Fragment*>(current.data_ptr<float>()),
        reinterpret_cast<Fragment*>(dx.data_ptr<float>()), dgamma.data_ptr<float>(),
        stats, n, dy.size(2), plane / V);
}

template <bool Training>
void launch(const at::Tensor& dy, const at::Tensor& current, const at::Tensor& dx,
            const at::Tensor& dgamma, Stats stats) {
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto plane = dy.size(3) * dy.size(4);
    if (dy.numel() <= INT32_MAX && dy.is_contiguous() && !dy.is_neg() &&
        (!Training || (current.is_contiguous() && !current.is_neg()))) {
        constexpr auto alignment = alignof(cutlass::AlignedArray<float, 4>);
        const bool vectorize = plane % 4 == 0 &&
            reinterpret_cast<uintptr_t>(dy.data_ptr<float>()) % alignment == 0 &&
            (!Training || reinterpret_cast<uintptr_t>(current.data_ptr<float>()) % alignment == 0);
        auto kernel = vectorize ? contiguous<4, Training> : contiguous<1, Training>;
        kernel(dy, current, dx, dgamma, stats, plane, stream);
    } else {
        strided_finish<Training><<<blocks(dy.numel()), kThreads, 0, stream>>>(
            View(dy), View(current), dx.data_ptr<float>(), dgamma.data_ptr<float>(), stats,
            dy.numel(), dy.size(1), dy.size(2), plane, dy.size(4));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Comparing storage ranges also rejects separately wrapped CUDA pointers
// into the same allocation, which need not have the same StorageImpl.
bool overlaps(const at::Tensor& a, const at::Tensor& b) {
    if (a.is_alias_of(b)) return true;
    if (!a.numel() || !b.numel()) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.storage().data());
    const auto y = reinterpret_cast<uintptr_t>(b.storage().data());
    return x <= y ? y - x < a.storage().nbytes() : x - y < b.storage().nbytes();
}

std::tuple<at::Tensor, at::Tensor> finish(
    const at::Tensor& dy, const at::Tensor& current, const at::Tensor& scale,
    const at::Tensor& mean, const at::Tensor& invstd, const at::Tensor& dscale,
    const at::Tensor& doffset, bool training, bool inplace) {
    TORCH_CHECK(dy.is_cuda() && dy.dim() == 5 && dy.size(2) > 0 &&
                dy.size(3) > 0 && dy.size(4) > 0 && dy.sizes() == current.sizes(),
                "expected matching [T,N,C,H,W] CUDA tensors with positive C,H,W");
    const auto channels = dy.size(2);
    for (const auto* x : {&dy, &current, &scale, &mean, &invstd, &dscale, &doffset}) {
        TORCH_CHECK(x->device() == dy.device() && x->layout() == at::kStrided &&
                    x->scalar_type() == at::kFloat,
                    "expected strided float32 tensors on the same CUDA device");
        if (x != &dy && x != &current)
            TORCH_CHECK(x->dim() == 1 && x->size(0) == channels, "expected [C] channel statistics");
    }
    if (inplace) {
        TORCH_CHECK(!c10::GradMode::is_enabled() && !dy.requires_grad() && !dy.is_inference(),
                    "in-place BN backward needs a private gradient buffer under no_grad");
        TORCH_CHECK(dy.is_contiguous() && !dy.is_view() && !dy.is_neg() &&
                    dy.storage_offset() == 0 && dy.storage().nbytes() == dy.nbytes() &&
                    dy.storage().use_count() == 1,
                    "in-place BN backward requires exclusive contiguous dy storage");
        for (const auto* input : {&current, &scale, &mean, &invstd, &dscale, &doffset})
            TORCH_CHECK(!overlaps(dy, *input), "in-place BN backward forbids dy overlap");
    }
    const c10::cuda::CUDAGuard guard(dy.device());
    auto dx = inplace ? dy : at::empty(dy.sizes(), dy.options());
    auto dgamma = at::empty({channels}, dy.options());
    if (!dy.numel()) return {dx, dgamma.zero_()};

    // Only channel vectors may need a layout copy.
    const auto g = scale.resolve_neg().contiguous();
    const auto m = mean.resolve_neg().contiguous();
    const auto i = invstd.resolve_neg().contiguous();
    const auto ds = dscale.resolve_neg().contiguous();
    const auto db = doffset.resolve_neg().contiguous();
    const Stats stats{g.data_ptr<float>(), m.data_ptr<float>(), i.data_ptr<float>(),
                      ds.data_ptr<float>(), db.data_ptr<float>(), 1.f / (dy.numel() / channels)};
    if (inplace) dy.unsafeGetTensorImpl()->bump_version();
    auto run = training ? launch<true> : launch<false>;
    run(dy, current, dx, dgamma, stats);
    return {dx, dgamma};
}

}  // namespace

at::Tensor packed_bn_coefficients_cuda(
    const at::Tensor& mean, const at::Tensor& var, const std::optional<at::Tensor>& gamma,
    const std::optional<at::Tensor>& beta, at::Tensor running_mean, at::Tensor running_var,
    at::Tensor batches, int64_t count, double eps, std::optional<double> momentum) {
    TORCH_CHECK(mean.is_cuda() && mean.dim() == 1 && mean.numel() > 0 && count > 1,
                "expected positive channels and at least two observations per channel");
    const c10::cuda::CUDAGuard guard(mean.device());
    auto check = [&](const at::Tensor& t) {
        TORCH_CHECK(t.layout() == at::kStrided && t.device() == mean.device() &&
                    t.sizes() == mean.sizes() && t.scalar_type() == at::kFloat,
                    "expected matching FP32 channel vectors on one CUDA device");
    };
    check(mean);
    check(var);
    check(running_mean);
    check(running_var);
    if (gamma) check(*gamma);
    if (beta) check(*beta);
    TORCH_CHECK(batches.layout() == at::kStrided && batches.device() == mean.device() &&
                batches.dim() == 0 && batches.scalar_type() == at::kLong && !batches.is_neg(),
                "expected a scalar CUDA int64 batch counter");
    TORCH_CHECK(running_mean.is_contiguous() && running_var.is_contiguous() &&
                !running_mean.is_neg() && !running_var.is_neg() &&
                !running_mean.requires_grad() && !running_var.requires_grad(),
                "running statistics must be contiguous writable buffers");
    at::assert_no_overlap(running_mean, running_var);
    for (const auto& dst : {running_mean, running_var, batches}) {
        at::assert_no_overlap(dst, mean);
        at::assert_no_overlap(dst, var);
        if (gamma) at::assert_no_overlap(dst, *gamma);
        if (beta) at::assert_no_overlap(dst, *beta);
    }
    at::assert_no_overlap(batches, running_mean);
    at::assert_no_overlap(batches, running_var);
    const auto m = mean.resolve_neg().contiguous(), v = var.resolve_neg().contiguous();
    const auto g = gamma ? gamma->resolve_neg().contiguous() : at::Tensor();
    const auto b = beta ? beta->resolve_neg().contiguous() : at::Tensor();
    auto out = at::empty({3, mean.numel()}, mean.options());
    training_coefficients<<<1, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        m.data_ptr<float>(), v.data_ptr<float>(), gamma ? g.data_ptr<float>() : nullptr,
        beta ? b.data_ptr<float>() : nullptr, running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(), batches.data_ptr<int64_t>(), out.data_ptr<float>(),
        mean.numel(), float(double(count) / (count - 1)), float(eps), !momentum,
        float(momentum.value_or(0.)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<at::Tensor, at::Tensor> packed_bn_grad_cuda(
    const at::Tensor& dy, const at::Tensor& current, const at::Tensor& scale,
    const at::Tensor& mean, const at::Tensor& invstd, const at::Tensor& dscale,
    const at::Tensor& doffset, bool training) {
    return finish(dy, current, scale, mean, invstd, dscale, doffset, training, false);
}

std::tuple<at::Tensor, at::Tensor> packed_bn_grad_inplace_cuda(
    const at::Tensor& dy, const at::Tensor& current, const at::Tensor& scale,
    const at::Tensor& mean, const at::Tensor& invstd, const at::Tensor& dscale,
    const at::Tensor& doffset, bool training) {
    return finish(dy, current, scale, mean, invstd, dscale, doffset, training, true);
}
