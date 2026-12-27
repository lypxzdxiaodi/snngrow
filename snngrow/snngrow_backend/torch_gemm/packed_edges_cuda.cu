// SPDX-License-Identifier: Apache-2.0
#include "packed_edges_cuda.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/PhiloxUtils.cuh>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <curand_kernel.h>
#include <cutlass/array.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace {
constexpr int threads = 256;

void check(const at::Tensor& x, int64_t n) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.dim() == 1 &&
                x.scalar_type() == at::kByte && n >= 0 &&
                x.numel() == n / 8 + (n % 8 != 0), "invalid packed CUDA edge");
}

using Fragment = cutlass::AlignedArray<float, 4>;

__device__ __forceinline__ void store4(float* out, int64_t i, int64_t n, Fragment x) {
    if (n - i >= 4) reinterpret_cast<Fragment*>(out)[i / 4] = x;
    else for (int j = 0; j < n - i; ++j) out[i + j] = x[j];
}

__device__ __forceinline__ Fragment readout(unsigned gates, float scale) {
    Fragment result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) result[j] = gates & (1u << j) ? scale : 0.f;
    return result;
}

// The independent and lockable versions use identical Philox subsequences.
// In the independent case emit the result directly, saving one mask byte
// only when needed for a later gradient, even at sites with no input spike.
template <bool Fused, bool Numeric>
__global__ void draw(at::PhiloxCudaState rng, uint8_t* mask, int64_t n, float p,
                     const uint8_t* input, uint8_t* bits, float* currents, float scale) {
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto seed_offset = at::cuda::philox::unpack(rng);
    curandStatePhilox4_32_10_t state;
    curand_init(std::get<0>(seed_offset), tid, std::get<1>(seed_offset), &state);
    for (int64_t i = tid; i < n / 8 + (n % 8 != 0); i += int64_t(gridDim.x) * blockDim.x) {
        unsigned word = 0;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto v = curand_uniform4(&state);
            word |= ((v.x > p) | ((v.y > p) << 1) |
                     ((v.z > p) << 2) | ((v.w > p) << 3)) << (4 * j);
        }
        if (n - i * 8 < 8) word &= (1u << (n - i * 8)) - 1;
        if (mask) mask[i] = word;
        if (Fused) {
            const unsigned kept = input[i] & word;
            if (Numeric) {
                store4(currents, i * 8, n, readout(kept, scale));
                if (n - i * 8 > 4) store4(currents, i * 8 + 4, n, readout(kept >> 4, scale));
            } else {
                bits[i] = kept;
            }
        }
    }
}

// Read eight consecutive periodic bits. The usual case is an aligned mask
// or a single step. A short final byte must wrap into the next time step.
__device__ __forceinline__ unsigned mask_byte(const uint8_t* b, int64_t byte,
                                              int64_t count, int64_t period) {
    if (period == count) return b[byte];
    if (period % 8 == 0) return b[byte % (period / 8)];
    int64_t i = (byte * 8) % period;
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        word |= ((b[i / 8] >> (i % 8)) & 1u) << j;
        if (++i == period) i = 0;
    }
    return word;
}

// A full mask tile fits within one time step. Map time to grid.y so the
// mask uses the same offsets on every step, with no per-thread remainder.
// Adjacent lanes read adjacent nibbles and write a full aligned FP32 vector.
template <bool Backward>
__global__ void locked_numeric(const uint8_t* __restrict__ spikes,
                               const uint8_t* __restrict__ mask,
                               const Fragment* __restrict__ grad,
                               Fragment* __restrict__ out, float scale) {
    const unsigned sample = blockIdx.x * threads + threadIdx.x;
    const unsigned t = sample + blockIdx.y * (gridDim.x * threads);
    const unsigned shift = (sample & 1u) * 4;
    const unsigned keep = mask[sample / 2];
    if (Backward) {
        const Fragment g = grad[t];
        Fragment dx;
        const unsigned gates = keep >> shift;
        #pragma unroll
        for (int j = 0; j < 4; ++j) dx[j] = gates & (1u << j) ? g[j] * scale : 0.f;
        out[t] = dx;
    } else {
        out[t] = readout((spikes[t / 2] & keep) >> shift, scale);
    }
}

__global__ void locked_bits(const uint8_t* spikes, const uint8_t* mask, uint8_t* out) {
    const unsigned sample = blockIdx.x * threads + threadIdx.x;
    const unsigned i = sample + blockIdx.y * (gridDim.x * threads);
    out[i] = spikes[i] & mask[sample];
}

bool full_steps(int64_t count, int64_t period, int width) {
    // Positive, divisible periods are checked before entering this path.
    return period > 0 && count > period && count <= INT32_MAX && period % (threads * width) == 0 &&
           count / period <= 65535;
}

template <bool Numeric>
__global__ void gate(const uint8_t* a, const uint8_t* b, int64_t count, int64_t period,
                     int mode, float scale, float* currents, uint8_t* bits) {
    constexpr int width = Numeric ? 4 : 8;
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         t < count / width + (count % width != 0); t += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = t * width;
        const unsigned x = a[i / 8], y = mask_byte(b, i / 8, count, period);
        const unsigned value = mode == 0 ? x & y : (mode == 1 ? x & ~y : x | y);
        if (Numeric) {
            store4(currents, i, count, readout(value >> (i % 8), scale));
        } else {
            bits[t] = count - i >= 8 ? value : value & ((1u << (count - i)) - 1);
        }
    }
}

// The saved right operand gates dLeft and vice versa. Compute both in one
// pass over the same incoming gradient. A reduction loss may provide one
// scalar through a zero-stride expand; in that case never materialize it.
__global__ void gate_grad(const uint8_t* a, const uint8_t* b, const float* grad,
                          int64_t count, int64_t period, int mode, float scale,
                          bool scalar, float* da, float* db) {
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         t < count / 4 + (count % 4 != 0); t += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = t * 4;
        const unsigned x = a ? a[i / 8] : 0u;
        const unsigned y = b ? mask_byte(b, i / 8, count, period) : 0u;
        const unsigned left = (mode == 0 ? y : ~y) >> (i % 8);
        const unsigned right = (mode == 2 ? ~x : x) >> (i % 8);
        Fragment g, dx, dy;
        if (!scalar && count - i >= 4 && reinterpret_cast<uintptr_t>(grad) % alignof(Fragment) == 0) {
            g = reinterpret_cast<const Fragment*>(grad)[t];
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                g[j] = scalar ? grad[0] : (j < count - i ? grad[i + j] : 0.f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = g[j] * scale;
            dx[j] = left & (1u << j) ? v : 0.f;
            dy[j] = right & (1u << j) ? (mode == 1 ? -v : v) : 0.f;
        }
        if (da) store4(da, i, count, dx);
        if (db) store4(db, i, count, dy);
    }
}

__global__ void add_bits(const uint8_t* a, const uint8_t* b, float* out, int64_t n) {
    for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         v < n / 4 + (n % 4 != 0); v += int64_t(gridDim.x) * blockDim.x) {
        const int shift = (v & 1) * 4;
        const unsigned left = a[v / 2] >> shift, right = b[v / 2] >> shift;
        Fragment y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned bit = 1u << i;
            y[i] = ((left | right) & bit) ? (((left & right) & bit) ? 2.f : 1.f) : 0.f;
        }
        store4(out, v * 4, n, y);
    }
}

int blocks(int64_t count, int width) {
    return int(std::min<int64_t>(65535, 1 + (count - 1) / (threads * width)));
}

void check_gate(int64_t count, int64_t period, int64_t mode, double scale) {
    TORCH_CHECK(mode >= 0 && mode <= 2 && std::isfinite(scale), "invalid edge mode or scale");
    TORCH_CHECK(period == count || (period > 0 && count % period == 0 && mode == 0),
                "invalid dropout mask period");
}

at::PhiloxCudaState reserve_rng(const at::Tensor& payload, int grid) {
    const auto gen = at::cuda::detail::getDefaultCUDAGenerator(payload.get_device());
    auto* impl = gen.get<at::CUDAGeneratorImpl>();
    std::lock_guard<std::mutex> lock(impl->mutex_);
    return impl->philox_cuda_state(8 * (1 + (payload.numel() - 1) / (threads * grid)));
}
}  // namespace

at::Tensor dropout_mask_cuda(const at::Tensor& payload, int64_t count, double p) {
    check(payload, count);
    TORCH_CHECK(0. <= p && p <= 1., "invalid dropout probability");
    const c10::cuda::CUDAGuard guard(payload.device());
    auto mask = at::empty({payload.numel()}, payload.options());
    if (!count) return mask;
    const int grid = blocks(count, 8);
    draw<false, false><<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reserve_rng(payload, grid), mask.data_ptr<uint8_t>(), count, float(p),
        nullptr, nullptr, nullptr, 1.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return mask;
}

std::vector<at::Tensor> dropout_fused_cuda(const at::Tensor& payload, int64_t count,
                                          double p, bool inverted, bool save_mask) {
    check(payload, count);
    TORCH_CHECK(0. <= p && p <= 1., "invalid dropout probability");
    const c10::cuda::CUDAGuard guard(payload.device());
    const auto input = payload.contiguous();
    auto out = inverted ? at::empty({count}, payload.options().dtype(at::kFloat))
                        : at::empty({payload.numel()}, payload.options());
    auto mask = at::empty({save_mask ? payload.numel() : 0}, payload.options());
    if (!count) return {out, mask};
    const int grid = blocks(count, 8);
    const auto state = reserve_rng(payload, grid);
    auto* saved = save_mask ? mask.data_ptr<uint8_t>() : nullptr;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (inverted) {
        draw<true, true><<<grid, threads, 0, stream>>>(state, saved, count, float(p),
            input.data_ptr<uint8_t>(), nullptr, out.data_ptr<float>(),
            p == 1. ? 0.f : float(1. / (1. - p)));
    } else {
        draw<true, false><<<grid, threads, 0, stream>>>(state, saved, count, float(p),
            input.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), nullptr, 1.f);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, mask};
}

at::Tensor edge_gate_cuda(const at::Tensor& a, const at::Tensor& b, int64_t count,
                          int64_t period, int64_t mode, double scale, bool numeric) {
    check(a, count);
    check(b, period);
    check_gate(count, period, mode, scale);
    TORCH_CHECK(a.device() == b.device(), "mismatched edge devices");
    TORCH_CHECK(numeric || scale == 1., "scaling requires numeric output");
    const c10::cuda::CUDAGuard guard(a.device());
    const auto x = a.contiguous(), y = b.contiguous();
    auto out = numeric ? at::empty({count}, a.options().dtype(at::kFloat))
                       : at::empty({a.numel()}, a.options());
    if (!count) return out;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int width = numeric ? 4 : 8;
    if (full_steps(count, period, width)) {
        // check_gate only permits a repeated mask for the AND operation.
        const dim3 grid(period / (width * threads), count / period);
        if (numeric) {
            locked_numeric<false><<<grid, threads, 0, stream>>>(
                x.data_ptr<uint8_t>(), y.data_ptr<uint8_t>(), nullptr,
                reinterpret_cast<Fragment*>(out.data_ptr<float>()), scale);
        } else {
            locked_bits<<<grid, threads, 0, stream>>>(
                x.data_ptr<uint8_t>(), y.data_ptr<uint8_t>(), out.data_ptr<uint8_t>());
        }
    } else if (numeric) {
        gate<true><<<blocks(count, 4), threads, 0, stream>>>(x.data_ptr<uint8_t>(),
            y.data_ptr<uint8_t>(), count, period, mode, scale, out.data_ptr<float>(), nullptr);
    } else {
        gate<false><<<blocks(count, 8), threads, 0, stream>>>(x.data_ptr<uint8_t>(),
            y.data_ptr<uint8_t>(), count, period, mode, scale, nullptr, out.data_ptr<uint8_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> edge_gate_backward_cuda(
    const std::optional<at::Tensor>& a, const std::optional<at::Tensor>& b,
    const at::Tensor& grad, int64_t period, int64_t mode, double scale) {
    TORCH_CHECK((a || b) && grad.is_cuda() && grad.layout() == at::kStrided &&
                grad.scalar_type() == at::kFloat, "expected CUDA float32 edge gradient and gates");
    const auto count = grad.numel();
    check_gate(count, period, mode, scale);
    if (a) {
        check(*a, count);
        TORCH_CHECK(a->device() == grad.device() && period == count,
                    "right gradient requires equal-shape residuals on one device");
    }
    if (b) {
        check(*b, period);
        TORCH_CHECK(b->device() == grad.device(), "mismatched edge devices");
    }
    const c10::cuda::CUDAGuard guard(grad.device());
    auto da = b ? at::empty(grad.sizes(), grad.options()) : at::empty({0}, grad.options());
    auto db = a ? at::empty(grad.sizes(), grad.options()) : at::empty({0}, grad.options());
    if (!count) return {da, db};
    const auto x = a ? a->contiguous() : at::Tensor();
    const auto y = b ? b->contiguous() : at::Tensor();
    bool scalar = true;
    for (int64_t d = 0; d < grad.dim(); ++d)
        if (grad.size(d) > 1 && grad.stride(d)) scalar = false;
    const auto g = scalar ? grad.as_strided({}, {}).resolve_neg() : grad.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (!scalar && full_steps(count, period, 4) &&
        reinterpret_cast<uintptr_t>(g.data_ptr<float>()) % alignof(Fragment) == 0) {
        // Only the input has a gradient for a shared, detached mask.
        const dim3 grid(period / (4 * threads), count / period);
        locked_numeric<true><<<grid, threads, 0, stream>>>(
            nullptr, y.data_ptr<uint8_t>(), reinterpret_cast<const Fragment*>(g.data_ptr<float>()),
            reinterpret_cast<Fragment*>(da.data_ptr<float>()), scale);
    } else {
        gate_grad<<<blocks(count, 4), threads, 0, stream>>>(
            a ? x.data_ptr<uint8_t>() : nullptr, b ? y.data_ptr<uint8_t>() : nullptr,
            g.data_ptr<float>(), count, period, mode, scale, scalar,
            b ? da.data_ptr<float>() : nullptr, a ? db.data_ptr<float>() : nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {da, db};
}

at::Tensor residual_add_cuda(const at::Tensor& a, const at::Tensor& b, int64_t count) {
    check(a, count);
    check(b, count);
    TORCH_CHECK(a.device() == b.device(), "mismatched residual devices");
    const c10::cuda::CUDAGuard guard(a.device());
    auto y = at::empty({count}, a.options().dtype(at::kFloat));
    if (!count) return y;
    auto left = a.contiguous(), right = b.contiguous();
    const int blocks = std::min<int64_t>(65535, 1 + (count - 1) / (4 * threads));
    add_bits<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        left.data_ptr<uint8_t>(), right.data_ptr<uint8_t>(), y.data_ptr<float>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
