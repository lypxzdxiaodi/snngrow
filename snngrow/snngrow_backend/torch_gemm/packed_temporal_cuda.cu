// SPDX-License-Identifier: Apache-2.0
#include "packed_temporal_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>

namespace {

constexpr int threads = snngrow_temporal::bptt_threads;

struct Config {
    int64_t steps, frame, channels, spatial;
    float threshold, rest;
    bool decay, hard;
};

Config config(const at::Tensor& x, bool decay, double threshold, std::optional<double> reset) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.scalar_type() == at::kFloat,
                "expected strided FP32 CUDA current or pre-reset voltage");
    TORCH_CHECK(x.dim() >= 3 && x.size(0) && x.size(2), "expected [T,N,C,...], T,C > 0");
    const float rest = reset.value_or(0.);
    TORCH_CHECK(std::isfinite(float(threshold)) && std::isfinite(rest),
                "invalid threshold or reset voltage");
    const int64_t frame = x.numel() / x.size(0);
    return {x.size(0), frame, x.size(2), frame ? frame / x.size(1) / x.size(2) : 0,
            float(threshold), rest, decay, reset.has_value()};
}

at::Tensor operand(const at::Tensor& x, const std::optional<at::Tensor>& y, at::IntArrayRef shape) {
    if (!y) return {};
    TORCH_CHECK(y->device() == x.device() && y->layout() == at::kStrided &&
                y->scalar_type() == at::kFloat && y->sizes() == shape,
                "expected FP32 operand of shape ", shape, " on ", x.device());
    return y->resolve_neg().contiguous();
}

float* ptr(const at::Tensor& t) {
    return t.defined() && t.numel() ? t.data_ptr<float>() : nullptr;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ bool advance(float& prev, float x, const float* w, float k,
                                        Config p, float* voltage, float* slope) {
    float u;
    if (!w) {
        u = prev + x;
    } else {
        const float leak = prev - p.rest;
        if (p.decay) {
            u = prev + __fmul_rn(x - leak, k);
            if (slope) *slope = x - leak;
        } else {
            const float retained = p.rest == 0.f
                ? __fmul_rn(prev, 1.f - k) : prev - __fmul_rn(leak, k);
            u = retained + x;
            if (slope) *slope = -leak;
        }
    }
    if (voltage) *voltage = u;
    const bool spike = u >= p.threshold;
    prev = spike ? (p.hard ? p.rest : u - p.threshold) : u;
    return spike;
}

// For byte-aligned frames every warp writes four independent bytes. For
// unaligned frames a warp owns 24 neurons, and simulates up to seven extra
// neighbors solely to finish bytes that begin within its range. At a time
// boundary those neighbors are the first neurons of the next frame. Even
// for frames smaller than one byte, exactly one warp owns each output byte.
template <bool Aligned>
__global__ void sequence(const float* x, const float* initial, const float* w,
                         const float* scale, const float* offset, const uint8_t* identity, Config p,
                         uint8_t* bits, float* final, float* voltage, float* slope) {
    constexpr int tile = Aligned ? 32 : 24;
    const int lane = threadIdx.x % 32;
    const float k = w ? sigmoid(*w) : 0.f;
    const int64_t warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    for (int64_t base = warp * tile; base < p.frame;
         base += int64_t(gridDim.x) * (threads / 32) * tile) {
        const int owned = p.frame - base < tile ? int(p.frame - base) : tile;
        const bool live = lane < owned + (Aligned ? 0 : 7);
        const int64_t raw = base + lane;
        const int skip = Aligned ? 0 : int(raw / p.frame);
        const int64_t i = live ? raw - skip * p.frame : 0;
        const int64_t c = (scale || offset) ? (i / p.spatial) % p.channels : 0;
        const float a = scale ? scale[c] : 1.f;
        const float b = offset ? offset[c] : 0.f;
        float prev = initial ? initial[i] : p.rest;

        // A wrapped neighbor must advance to its first contributing step.
        if (!Aligned && live) {
            for (int t = 0; t < skip && t < p.steps; ++t) {
                const float current = snngrow_temporal::normalized(x, t * p.frame + i, a, b, identity);
                advance(prev, current, w, k, p, nullptr, nullptr);
            }
        }
        for (int64_t t = 0; t < p.steps; ++t) {
            const int64_t start = t * p.frame + base;
            const int64_t index = start + lane;
            bool active = false;
            if (live && t + skip < p.steps) {
                const float current = snngrow_temporal::normalized(x, index, a, b, identity);
                active = advance(prev, current, w, k, p,
                                 voltage && lane < owned ? voltage + index : nullptr,
                                 slope && lane < owned ? slope + index : nullptr);
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, active);
            const int shift = (Aligned ? 0 : int((8 - start % 8) % 8)) + 8 * lane;
            if (shift < owned) bits[(start + shift) / 8] = uint8_t(mask >> shift);
        }
        if (lane < owned) final[i] = prev;
    }
}

// Save the four independent voltage and upstream loads before starting
// the register-only reverse recurrence. The surrogate and reset formulas
// mirror bptt<false>, including the order of the FP32 operations.
__global__ void bptt_if4(const float* __restrict__ voltage, const float* __restrict__ ds,
                         Config p, float alpha, bool detach, float* __restrict__ dx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.frame) return;
    float u[4], g[4], s[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        u[t] = voltage[t * p.frame + i];
        g[t] = ds[t * p.frame + i];
        s[t] = sigmoid(alpha * (u[t] - p.threshold));
    }
    float state_grad = 0.f;
    #pragma unroll
    for (int t = 3; t >= 0; --t) {
        float du = p.hard && u[t] >= p.threshold ? 0.f : state_grad;
        if (!detach) g[t] += state_grad * (p.hard ? p.rest - u[t] : -p.threshold);
        du += g[t] * (1.f - s[t]) * s[t] * alpha;
        dx[t * p.frame + i] = du;
        state_grad = du;
    }
}

// One thread follows an entire neuron in reverse time. Accumulate channel
// gradients in registers before reducing across batch and spatial positions.
template <bool Pooled>
__global__ void bptt(const float* voltage, const float* slope, const float* w,
                     const float* scale, const float* x, const float* ds, const float* dv,
                     Config p, float alpha, bool detach, float* dx, float* dp, float* dw,
                     float* da, float* db, int shift) {
    const int tid = threadIdx.x;
    const float k = w ? sigmoid(*w) : 0.f;
    float dk = 0.f;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + tid; i < p.frame;
         i += int64_t(gridDim.x) * blockDim.x) {
        const float a = scale ? scale[(i / p.spatial) % p.channels] : 1.f;
        float state_grad = dv ? dv[i] : 0.f;
        float ga = 0.f, gb = 0.f;
        for (int64_t t = p.steps - 1; t >= 0; --t) {
            const int64_t pos = t * p.frame + i;
            const float u = voltage[pos];
            float du = p.hard && u >= p.threshold ? 0.f : state_grad;
            if (ds || !detach) {
                // Pooling broadcasts one upstream value across an entire
                // channel. Read it directly instead of expanding the image.
                const int64_t source = Pooled ? (pos >> shift) : pos;
                float g = ds ? ds[source] : 0.f;
                if (!detach) g += state_grad * (p.hard ? p.rest - u : -p.threshold);
                const float s = sigmoid(alpha * (u - p.threshold));
                du += g * (1.f - s) * s * alpha;
            }
            if (dw) dk += du * slope[pos];
            const float dcurrent = w && p.decay ? du * k : du;
            if (dx) dx[pos] = dcurrent * a;
            if (da) ga += dcurrent * x[pos];
            if (db) gb += dcurrent;
            state_grad = !w ? du : (!p.decay && p.rest == 0.f
                ? du * (1.f - k) : du - __fmul_rn(du, k));
        }
        if (dp) dp[i] = state_grad;
        if (da) da[i] = ga;
        if (db) db[i] = gb;
    }
    if (dw) snngrow_temporal::finish_decay_grad(dk, k, dw);
}

at::Tensor channel_sum(const at::Tensor& values, Config p) {
    if (!p.frame) return at::zeros({p.channels}, values.options());
    return values.view({-1, p.channels, p.spatial}).sum(at::IntArrayRef{0, 2});
}

}  // namespace

static std::vector<at::Tensor> temporal_forward_impl(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& offset, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope,
    const at::Tensor* identity) {
    const auto p = config(current, decay_input, threshold, reset);
    TORCH_CHECK(!save_slope || w.has_value(), "saving du/dk requires PLIF w");
    const c10::cuda::CUDAGuard guard(current.device());
    const auto x = current.resolve_neg().contiguous();
    const auto skip = snngrow_temporal::identity_bytes(x, identity);
    const auto prev = operand(x, state, x.sizes().slice(1)), weight = operand(x, w, {});
    const auto a = operand(x, scale, {p.channels}), b = operand(x, offset, {p.channels});
    const auto n = x.numel();
    auto bits = at::empty({n / 8 + (n % 8 != 0)}, x.options().dtype(at::kByte));
    auto final = at::empty(x.sizes().slice(1), x.options());
    auto v = save_voltage ? at::empty_like(x) : at::empty({0}, x.options());
    auto slope = save_slope ? at::empty_like(x) : at::empty({0}, x.options());
    if (n) {
        const auto skip_ptr = skip.defined() ? skip.data_ptr<uint8_t>() : nullptr;
        const bool aligned = p.frame % 8 == 0;
        const int block_tile = (threads / 32) * (aligned ? 32 : 24);
        const int blocks = std::min<int64_t>((p.frame - 1) / block_tile + 1, 65535);
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (aligned) {
            sequence<true><<<blocks, threads, 0, stream>>>(
                ptr(x), ptr(prev), ptr(weight), ptr(a), ptr(b), skip_ptr, p,
                bits.data_ptr<uint8_t>(), ptr(final), ptr(v), ptr(slope));
        } else {
            sequence<false><<<blocks, threads, 0, stream>>>(
                ptr(x), ptr(prev), ptr(weight), ptr(a), ptr(b), skip_ptr, p,
                bits.data_ptr<uint8_t>(), ptr(final), ptr(v), ptr(slope));
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {bits, final, v, slope};
}

std::vector<at::Tensor> temporal_forward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& offset, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope) {
    return temporal_forward_impl(current, state, w, scale, offset, decay_input, threshold,
                                 reset, save_voltage, save_slope, nullptr);
}

std::vector<at::Tensor> temporal_skip_forward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& offset, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope,
    const at::Tensor& identity) {
    return temporal_forward_impl(current, state, w, scale, offset, decay_input, threshold,
                                 reset, save_voltage, save_slope, &identity);
}

std::vector<at::Tensor> temporal_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& slope,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& current, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay_input, double threshold,
    std::optional<double> reset, double alpha, bool detach_reset,
    bool need_input, bool need_state, bool need_w, bool need_scale, bool need_offset) {
    const auto p = config(voltage, decay_input, threshold, reset);
    TORCH_CHECK(std::isfinite(float(alpha)) && float(alpha) > 0, "invalid surrogate alpha");
    TORCH_CHECK(!need_w || (w && slope), "gradient of w requires w and du/dk");
    TORCH_CHECK(!need_scale || current.has_value(), "gradient of scale requires current");
    const c10::cuda::CUDAGuard guard(voltage.device());
    const auto v = voltage.resolve_neg().contiguous();
    const auto s = operand(v, slope, v.sizes()), weight = operand(v, w, {});
    const auto a = operand(v, scale, {p.channels}), x = operand(v, current, v.sizes());
    // The pooled gradient is a contiguous [T,N,C] tensor with zero
    // spatial strides. Guard every stride before reading compact storage.
    bool pooled = ds && ds->device() == v.device() && ds->layout() == at::kStrided &&
                  ds->scalar_type() == at::kFloat && ds->sizes() == v.sizes() &&
                  !ds->is_neg() && p.spatial > 1 && !(p.spatial & (p.spatial - 1));
    int shift = 0;
    if (pooled) {
        for (int64_t d = 3; d < v.dim(); ++d)
            if (v.size(d) > 1 && ds->stride(d) != 0) pooled = false;
        int64_t stride = 1;
        for (int d = 2; d >= 0; --d) {
            if (v.size(d) > 1 && ds->stride(d) != stride) pooled = false;
            stride *= v.size(d);
        }
        for (auto n = p.spatial; n > 1; n >>= 1) ++shift;
    }
    // A sum over the full sequence supplies one scalar at every position.
    // Shifting any valid nonnegative int64 offset by 63 selects element
    // zero. Preserve storage_offset and do not allocate a dense dSpike.
    if (!pooled && ds && ds->device() == v.device() && ds->layout() == at::kStrided &&
        ds->scalar_type() == at::kFloat && ds->sizes() == v.sizes() && !ds->is_neg() &&
        ds->numel() > 1) {
        bool scalar = true;
        for (int64_t d = 0; d < ds->dim(); ++d)
            if (ds->size(d) > 1 && ds->stride(d) != 0) scalar = false;
        if (scalar) {
            pooled = true;
            shift = 63;
        }
    }
    const auto spike_grad = pooled ? *ds : operand(v, ds, v.sizes());
    const auto state_grad = operand(v, dv, v.sizes().slice(1));
    const int grid = p.frame ? std::min<int64_t>((p.frame - 1) / threads + 1, 65535) : 0;
    auto dx = need_input ? at::empty_like(v) : at::empty({0}, v.options());
    auto dp = need_state ? at::empty(v.sizes().slice(1), v.options()) : at::empty({0}, v.options());
    auto dw = at::empty({need_w ? grid : 0}, v.options());
    auto da = at::empty({need_scale ? p.frame : 0}, v.options());
    auto db = at::empty({need_offset ? p.frame : 0}, v.options());
    if (grid && p.steps == 4 && p.frame <= 65535LL * threads && !pooled &&
        !weight.defined() && !a.defined() && !state_grad.defined() &&
        spike_grad.defined() && need_input && !need_state && !need_w &&
        !need_scale && !need_offset) {
        bptt_if4<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            ptr(v), ptr(spike_grad), p, float(alpha), detach_reset, ptr(dx));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else if (grid) {
        const auto kernel = pooled ? bptt<true> : bptt<false>;
        kernel<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            ptr(v), ptr(s), ptr(weight), ptr(a), ptr(x), ptr(spike_grad), ptr(state_grad),
            p, float(alpha), detach_reset, ptr(dx), ptr(dp), ptr(dw), ptr(da), ptr(db), shift);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (need_w) dw = grid == 1 ? dw.reshape({}) : dw.sum();
    if (need_scale) da = channel_sum(da, p);
    if (need_offset) db = channel_sum(db, p);
    return {dx, dp, dw, da, db};
}

#include "packed_if_bn.cuh"

std::vector<at::Tensor> if_bn_backward_cuda(
    const at::Tensor& current, const at::Tensor& voltage, const at::Tensor& bits,
    const at::Tensor& ds, const at::Tensor& mean, const at::Tensor& inv,
    const at::Tensor& gamma, double threshold, std::optional<double> reset,
    double alpha, bool detach_reset) {
    const auto p = config(current, false, threshold, reset);
    TORCH_CHECK(p.steps == 4 && current.dim() == 5 && current.size(1) > 0 &&
                current.size(1) <= 32 && current.size(3) == current.size(4) &&
                (current.size(3) == 16 || current.size(3) == 32) &&
                current.numel() <= INT32_MAX, "expected four steps, 1..32 samples, 16x16 or 32x32");
    TORCH_CHECK(std::isfinite(float(alpha)) && float(alpha) > 0, "invalid surrogate alpha");
    const c10::cuda::CUDAGuard guard(current.device());
    const auto x = current.resolve_neg().contiguous();
    const auto u = operand(x, voltage, x.sizes()), g = operand(x, ds, x.sizes());
    const auto mu = operand(x, mean, {p.channels}), r = operand(x, inv, {p.channels});
    const auto a = operand(x, gamma, {p.channels});
    const auto b = snngrow_temporal::identity_bytes(x, &bits);
    TORCH_CHECK(!(reinterpret_cast<uintptr_t>(b.data_ptr<uint8_t>()) % alignof(unsigned)),
                "expected aligned packed IF decisions");
    const auto n = x.size(1), tiles = p.spatial / snngrow_if_bn::tile;
    auto partial = at::empty({p.channels, n, tiles, 2}, x.options());
    auto dx = at::empty_like(x), dg = at::empty_like(a), db = at::empty_like(a);
    auto launch = tiles == 1 ? snngrow_if_bn::launch<1> : snngrow_if_bn::launch<4>;
    launch(ptr(x), ptr(u), reinterpret_cast<const unsigned*>(b.data_ptr<uint8_t>()),
           ptr(g), ptr(mu), ptr(r), ptr(a), reinterpret_cast<float2*>(ptr(partial)),
           ptr(dx), ptr(dg), ptr(db), n, p.channels, float(alpha), p.threshold, p.rest,
           p.hard, detach_reset, c10::cuda::getCurrentCUDAStream());
    return {dx, dg, db};
}
