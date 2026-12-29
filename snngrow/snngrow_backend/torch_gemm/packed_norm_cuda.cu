// SPDX-License-Identifier: Apache-2.0
#include "packed_norm_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr int threads = 256;

template <int Threads = threads, typename T>
__device__ __forceinline__ T block_sum(T x, T* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffffu, x, d);
    if (!lane) scratch[warp] = x;
    __syncthreads();
    if (!warp) {
        x = lane < Threads / 32 ? scratch[lane] : T(0);
        #pragma unroll
        for (int d = Threads / 64; d; d /= 2) x += __shfl_down_sync(0xffffffffu, x, d);
    }
    return x;  // Only thread 0 consumes this value.
}

// A channel plane has no byte padding. Handle both partial boundary words
// explicitly, including payload views whose first byte is not word-aligned.
__device__ __forceinline__ unsigned long long plane_count(
    const uint8_t* data, int64_t bytes, int64_t first, int64_t last) {
    unsigned long long count = 0;
    for (int64_t j = first / 32 + threadIdx.x; j <= last / 32; j += threads) {
        const uint8_t* p = data + j * 4;
        const int64_t left = bytes - j * 4;
        uint32_t word;
        if (left >= 4 && reinterpret_cast<uintptr_t>(p) % 4 == 0) {
            word = *reinterpret_cast<const uint32_t*>(p);
        } else {
            word = p[0];
            if (left > 1) word |= uint32_t(p[1]) << 8;
            if (left > 2) word |= uint32_t(p[2]) << 16;
            if (left > 3) word |= uint32_t(p[3]) << 24;
        }
        if (j == first / 32) word &= 0xffffffffu << (first % 32);
        if (j == last / 32) word &= 0xffffffffu >> (31 - last % 32);
        count += __popc(word);
    }
    return count;
}

__global__ void batch_stats(const uint8_t* data, int64_t bytes, int64_t n,
                            int64_t channels, int64_t pixels, double eps,
                            float* mean, float* inv, float* unbiased) {
    __shared__ unsigned long long scratch[threads / 32];
    const int64_t c = blockIdx.x;
    unsigned long long count = 0;
    // Distribute aligned words across the whole batch, including small planes.
    if (pixels % 32 == 0 && reinterpret_cast<uintptr_t>(data) % 4 == 0) {
        const auto* words = reinterpret_cast<const uint32_t*>(data);
        const int64_t pitch = pixels / 32;
        for (int64_t t = threadIdx.x; t < n * pitch; t += threads) {
            const int64_t index = (t / pitch * channels + c) * pitch + t % pitch;
            count += __popc(words[index]);
        }
    } else {
        for (int64_t b = 0; b < n; ++b) {
            const int64_t first = (b * channels + c) * pixels;
            count += plane_count(data, bytes, first, first + pixels - 1);
        }
    }
    count = block_sum(count, scratch);
    if (!threadIdx.x) {
        const int64_t samples = n * pixels;
        const double p = double(count) / samples;
        // Compute zeros from the exact count, avoiding cancellation near p=1.
        const double zeros = double(samples - count);
        const double var = p * zeros / samples;
        mean[c] = float(p);
        inv[c] = var + eps == 0.0 ? 0.f : float(1.0 / sqrt(var + eps));
        unbiased[c] = float(p * zeros / (samples - 1));
    }
}

__device__ __forceinline__ float4 choose(unsigned bits, float low, float high) {
    return make_float4(bits & 1 ? high : low, bits & 2 ? high : low,
                       bits & 4 ? high : low, bits & 8 ? high : low);
}

// Map a channel-local sample to NCHW. The same calculation works in units
// of either 32 spikes (popcount) or four values (float4 read and write).
__device__ __forceinline__ int channel_offset(int t, int c, int channels, int shift) {
    const int batch = t >> shift;
    return t + ((batch * (channels - 1) + c) << shift);
}

// Each block emits 1024 currents. Recount a bounded number of packed words
// per block so small channel counts can use many SMs without global barriers.
__global__ void train_tiles(const uint32_t* words, int channels, int samples,
                            int pixel_shift, float eps, const float* weight,
                            const float* bias, float4* out, float* mean,
                            float* inv, float* unbiased) {
    __shared__ unsigned scratch[threads / 32];
    __shared__ float2 levels;
    const int c = blockIdx.x;
    unsigned count = 0;
    for (int j = threadIdx.x; j < samples / 32; j += threads) {
        const int i = channel_offset(j, c, channels, pixel_shift - 5);
        count += __popc(words[i]);
    }
    count = block_sum(count, scratch);
    if (threadIdx.x == 0) {
        const float p = float(count) / samples;
        const float ss = p * (samples - count);
        const float variance = ss / samples;
        const float inverse = variance + eps == 0.f ? 0.f : rsqrtf(variance + eps);
        if (blockIdx.y == 0) {
            mean[c] = p;
            inv[c] = inverse;
            unbiased[c] = ss / (samples - 1);
        }
        const float scale = inverse * (weight ? weight[c] : 1.f);
        const float b = bias ? bias[c] : 0.f;
        levels = make_float2(-p * scale + b, (1.f - p) * scale + b);
    }
    __syncthreads();
    const int j = blockIdx.y * threads + threadIdx.x;
    const int i = channel_offset(j, c, channels, pixel_shift - 2);
    out[i] = choose(words[i / 8] >> (4 * (i % 8)), levels.x, levels.y);
}

// A binary channel has two affine outputs. In evaluation each block reads
// running statistics directly. A unique first sample per channel snapshots
// the same values for backward, without a clone or separate rsqrt launch.
template <int Width, typename Index>
__global__ void apply_norm(const uint8_t* data, float* mean, float* inv,
                           const float* weight, const float* bias, float* out,
                           Index size, Index channels, Index pixels, const float* rm,
                           const float* rv, float eps) {
    for (Index t = Index(blockIdx.x) * threads + threadIdx.x; t < size / Width;
         t += Index(gridDim.x) * threads) {
        const Index i = t * Width;
        const Index c = (i / pixels) % channels;
        const float p = rm ? rm[c] : mean[c];
        const float inverse = rv ? rsqrtf(rv[c] + eps) : inv[c];
        if (rm && i == c * pixels) {
            mean[c] = p;
            inv[c] = inverse;
        }
        const float scale = inverse * (weight ? weight[c] : 1.f);
        const float offset = bias ? bias[c] : 0.f;
        const float low = -p * scale + offset;
        const float high = (1.f - p) * scale + offset;
        const unsigned gates = data[i / 8] >> (i % 8);
        if (Width == 4) {
            reinterpret_cast<float4*>(out)[t] = choose(gates, low, high);
        } else {
            out[i] = gates & 1 ? high : low;
        }
    }
}

// A channel with up to 8192 samples fits in a CTA's registers. The same
// float4 loads serve both gradient reductions and dX, avoiding a second pass
// over the output gradient. Only the two projection values are shared.
template <int Vectors, int Threads>
__global__ void grad_tiles(const uint8_t* data, const float4* grad,
                           const float* mean, const float* inv, const float* weight,
                           float* dw, float* db, float4* dx, int channels,
                           int pixel_shift, bool training) {
    __shared__ float scratch[2][Threads / 32];
    __shared__ float2 correction;
    const int c = blockIdx.x;
    constexpr int samples = Vectors * Threads * 4;
    float pos = 0.f, neg = 0.f;
    float4 values[Vectors];
    unsigned gates[Vectors];
    #pragma unroll
    for (int j = 0; j < Vectors; ++j) {
        const int i = channel_offset(j * Threads + threadIdx.x, c, channels, pixel_shift - 2);
        const float4 v = grad[i];
        const unsigned bits = data[i / 2] >> (4 * (i % 2));
        gates[j] = bits;
        values[j] = v;
        if (bits & 1u) pos += v.x; else neg += v.x;
        if (bits & 2u) pos += v.y; else neg += v.y;
        if (bits & 4u) pos += v.z; else neg += v.z;
        if (bits & 8u) pos += v.w; else neg += v.w;
    }
    pos = block_sum<Threads>(pos, scratch[0]);
    neg = block_sum<Threads>(neg, scratch[1]);
    const float p = mean[c], inverse = inv[c];
    if (!threadIdx.x) {
        const float sum = pos + neg;
        const float dgamma = ((1.f - p) * pos - p * neg) * inverse;
        db[c] = sum;
        dw[c] = dgamma;
        const float projection = inverse * dgamma;
        correction = training ? make_float2((sum - p * projection) / samples,
                                             (sum + (1.f - p) * projection) / samples)
                              : make_float2(0.f, 0.f);
    }
    if (!dx) return;
    __syncthreads();
    const float scale = inverse * (weight ? weight[c] : 1.f);
    #pragma unroll
    for (int j = 0; j < Vectors; ++j) {
        const int i = channel_offset(j * Threads + threadIdx.x, c, channels, pixel_shift - 2);
        const float4 d = choose(gates[j], correction.x, correction.y);
        const float4 g = values[j];
        dx[i] = make_float4((g.x - d.x) * scale, (g.y - d.y) * scale,
                            (g.z - d.z) * scale, (g.w - d.w) * scale);
    }
}

// Accumulate the two populations separately. For constant channels the
// centered gradient is exactly zero without subtracting nearly equal sums.
__global__ void reduce_grad(const uint8_t* data, const float* grad, const float* mean,
                            const float* inv, float* dw, float* db, int64_t samples,
                            int64_t channels, int64_t pixels) {
    __shared__ float scratch[2][threads / 32];
    const int64_t c = blockIdx.x;
    float pos = 0.f, neg = 0.f;
    for (int64_t j = threadIdx.x; j < samples; j += threads) {
        const int64_t i = (j / pixels * channels + c) * pixels + j % pixels;
        const float g = grad[i];
        if (data[i / 8] & (1u << (i % 8))) pos += g;
        else neg += g;
    }
    pos = block_sum(pos, scratch[0]);
    neg = block_sum(neg, scratch[1]);
    if (!threadIdx.x) {
        db[c] = pos + neg;
        dw[c] = ((1.f - mean[c]) * pos - mean[c] * neg) * inv[c];
    }
}

__global__ void input_grad(const uint8_t* data, const float* grad, const float* mean,
                           const float* inv, const float* weight, const float* dw,
                           const float* db, float* dx, int64_t size, int64_t channels,
                           int64_t pixels, float reciprocal, bool training) {
    for (int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x; i < size;
         i += int64_t(gridDim.x) * threads) {
        const int64_t c = (i / pixels) % channels;
        float g = grad[i];
        if (training) {
            const float centered = ((data[i / 8] >> (i % 8)) & 1u) - mean[c];
            g -= db[c] * reciprocal + centered * inv[c] * dw[c] * reciprocal;
        }
        dx[i] = g * inv[c] * (weight ? weight[c] : 1.f);
    }
}

int blocks(int64_t n) {
    return int(std::min<int64_t>(65535, (n - 1) / threads + 1));
}

void check_shape(const at::Tensor& data, at::IntArrayRef shape, bool training) {
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.dim() == 1 && data.scalar_type() == at::kByte,
                "expected flat CUDA uint8 payload");
    TORCH_CHECK(shape.size() == 4 && shape[0] >= 0 && shape[1] > 0 && shape[2] > 0 &&
                shape[3] > 0 && shape[1] <= std::numeric_limits<int>::max(),
                "expected [N, C, H, W] with positive C, H, W");
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    TORCH_CHECK(shape[2] <= limit / shape[3] && shape[1] <= limit / shape[2] / shape[3] &&
                shape[0] <= limit / shape[1] / shape[2] / shape[3], "shape overflow");
    const int64_t samples = shape[0] * shape[2] * shape[3];
    const int64_t total = samples * shape[1];
    TORCH_CHECK(!training || samples != 1, "training needs more than one value per channel");
    TORCH_CHECK(data.numel() == total / 8 + (total % 8 != 0), "invalid packed byte count");
}

at::Tensor vector_arg(const std::optional<at::Tensor>& tensor, const at::Tensor& data,
                      int64_t channels) {
    if (!tensor) return {};
    TORCH_CHECK(tensor->device() == data.device() && tensor->layout() == at::kStrided &&
                tensor->scalar_type() == at::kFloat && tensor->dim() == 1 &&
                tensor->size(0) == channels, "expected float32 [C] on the payload device");
    return tensor->resolve_neg().contiguous();
}

const float* ptr(const at::Tensor& tensor) {
    return tensor.defined() ? tensor.data_ptr<float>() : nullptr;
}

template <int Width, typename Index>
void launch_apply(const at::Tensor& bits, at::Tensor& mean, at::Tensor& inv,
                  const at::Tensor& w, const at::Tensor& b, at::Tensor& out,
                  const at::Tensor& rm, const at::Tensor& rv, bool training, float eps) {
    apply_norm<Width, Index><<<blocks(out.numel() / Width), threads, 0,
                              c10::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>(), mean.data_ptr<float>(), inv.data_ptr<float>(),
        ptr(w), ptr(b), out.data_ptr<float>(), out.numel(), out.size(1),
        out.size(2) * out.size(3), training ? nullptr : ptr(rm), training ? nullptr : ptr(rv), eps);
}

template <int Vectors, int Threads>
void launch_grad(const at::Tensor& bits, const at::Tensor& grad, const at::Tensor& mean,
                 const at::Tensor& inv, const at::Tensor& weight, at::Tensor& dw, at::Tensor& db,
                 at::Tensor& dx, int shift, bool training) {
    grad_tiles<Vectors, Threads><<<grad.size(1), Threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>(), reinterpret_cast<const float4*>(ptr(grad)),
        ptr(mean), ptr(inv), ptr(weight), dw.data_ptr<float>(), db.data_ptr<float>(),
        dx.numel() ? reinterpret_cast<float4*>(dx.data_ptr<float>()) : nullptr,
        grad.size(1), shift, training);
}

bool tiled(int64_t pixels, int64_t total) {
    return pixels >= 32 && !(pixels & (pixels - 1)) &&
           total <= std::numeric_limits<int>::max();
}
}  // namespace

std::vector<at::Tensor> packed_batch_norm2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape,
    const std::optional<at::Tensor>& running_mean, const std::optional<at::Tensor>& running_var,
    const std::optional<at::Tensor>& weight, const std::optional<at::Tensor>& bias,
    bool training, double eps) {
    check_shape(data, shape, training);
    TORCH_CHECK(std::isfinite(eps) && eps >= 0, "eps must be finite and non-negative");
    TORCH_CHECK(bool(running_mean) == bool(running_var) && (training || running_mean),
                "supply both running statistics for evaluation");
    const c10::cuda::CUDAGuard guard(data.device());
    const auto c = shape[1], pixels = shape[2] * shape[3];
    const auto w = vector_arg(weight, data, c), b = vector_arg(bias, data, c);
    const auto rm = vector_arg(running_mean, data, c), rv = vector_arg(running_var, data, c);
    const auto options = data.options().dtype(at::kFloat);
    auto out = at::empty(shape, options);
    if (!out.numel()) return {out, at::zeros({c}, options), at::zeros({c}, options),
                              at::zeros({c}, options)};
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto input = data.contiguous();
    auto mean = at::empty({c}, options);
    auto inv = at::empty_like(mean);
    auto unbiased = at::empty({training ? c : 0}, options);
    if (training) {
        const int64_t samples = shape[0] * pixels;
        if (tiled(pixels, out.numel()) && samples % 1024 == 0 && samples <= 16384 &&
            reinterpret_cast<uintptr_t>(input.data_ptr<uint8_t>()) % 4 == 0 &&
            (eps == 0.0 || (eps >= std::numeric_limits<float>::min() &&
                            eps <= std::numeric_limits<float>::max()))) {
            train_tiles<<<dim3(c, samples / 1024), threads, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(input.data_ptr<uint8_t>()), c, samples,
                std::ilogb(double(pixels)), eps, ptr(w), ptr(b),
                reinterpret_cast<float4*>(out.data_ptr<float>()), mean.data_ptr<float>(),
                inv.data_ptr<float>(), unbiased.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {out, mean, inv, unbiased};
        }
        batch_stats<<<c, threads, 0, stream>>>(input.data_ptr<uint8_t>(), input.numel(),
            shape[0], c, pixels, eps, mean.data_ptr<float>(), inv.data_ptr<float>(),
            unbiased.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    const auto launch = out.numel() <= std::numeric_limits<int>::max()
        ? (pixels % 4 == 0 ? launch_apply<4, uint32_t> : launch_apply<1, uint32_t>)
        : (pixels % 4 == 0 ? launch_apply<4, uint64_t> : launch_apply<1, uint64_t>);
    launch(input, mean, inv, w, b, out, rm, rv, training, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, mean, inv, unbiased};
}

std::vector<at::Tensor> packed_batch_norm2d_backward_cuda(
    const at::Tensor& data, const at::Tensor& grad, const at::Tensor& mean,
    const at::Tensor& invstd, const std::optional<at::Tensor>& weight,
    bool training, bool need_input) {
    check_shape(data, grad.sizes(), training);
    TORCH_CHECK(grad.device() == data.device() && grad.scalar_type() == at::kFloat &&
                grad.layout() == at::kStrided, "expected a float32 gradient on the payload device");
    const c10::cuda::CUDAGuard guard(data.device());
    const auto c = grad.size(1), pixels = grad.size(2) * grad.size(3);
    const auto mu = vector_arg(mean, data, c), inv = vector_arg(invstd, data, c);
    const auto w = vector_arg(weight, data, c);
    auto dx = need_input ? at::empty(grad.sizes(), grad.options()) : at::empty({0}, grad.options());
    auto dw = at::empty({c}, grad.options()), db = at::empty_like(dw);
    if (!grad.numel()) return {dx, dw.zero_(), db.zero_()};
    const auto g = grad.resolve_neg().contiguous();
    const auto input = data.contiguous();
    const auto samples = grad.size(0) * pixels;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (tiled(pixels, grad.numel()) && reinterpret_cast<uintptr_t>(ptr(g)) % alignof(float4) == 0 &&
        (samples == 1024 || samples == 2048 || samples == 4096 || samples == 8192)) {
        const auto launch = samples == 1024 ? launch_grad<1, 256> :
                            samples == 2048 ? launch_grad<1, 512> :
                            samples == 4096 ? launch_grad<2, 512> : launch_grad<4, 512>;
        launch(input, g, mu, inv, w, dw, db, dx, std::ilogb(double(pixels)), training);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx, dw, db};
    }
    reduce_grad<<<c, threads, 0, stream>>>(input.data_ptr<uint8_t>(), ptr(g), ptr(mu),
        ptr(inv), dw.data_ptr<float>(), db.data_ptr<float>(), samples, c, pixels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (need_input) {
        input_grad<<<blocks(grad.numel()), threads, 0, stream>>>(input.data_ptr<uint8_t>(),
            ptr(g), ptr(mu), ptr(inv), ptr(w), ptr(dw), ptr(db), dx.data_ptr<float>(),
            grad.numel(), c, pixels, 1.f / samples, training);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx, dw, db};
}
