// SPDX-License-Identifier: Apache-2.0
#include "replay_cuda.h"
#include "packed_temporal_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {

struct Replay {
    const float *x, *state, *w, *scale, *offset, *ds, *dv;
    const uint8_t* identity;
    float *normalized_grad, *initial_grad, *weight_grad, *scale_grad, *offset_grad;
    int64_t steps, frame, channels, spatial, tiles;
    float threshold, rest, alpha;
    bool hard, decay, detach;
    const float *mean = nullptr, *inv = nullptr, *gamma = nullptr, *beta = nullptr;
    const uint8_t *centered = nullptr, *fired = nullptr;
};

__device__ __forceinline__ bool bit(const uint8_t* data, int64_t i) {
    return (data[i >> 3] >> (i & 7)) & 1;
}

__device__ __forceinline__ float centered(float x, float m, float r, float g, float b) {
    return __fmaf_rn(__fmul_rn(x - m, g), r, b);
}

// Native training BN can use either centered or folded arithmetic depending
// on geometry. Record its choice without guessing cutoffs or reading the host.
__global__ void recipe_bits(const float* x, const float* norm, const float* m, const float* r,
                            const float* g, const float* b, int64_t count, int64_t channels,
                            int64_t plane, uint8_t* out) {
    for (int64_t base = int64_t(blockIdx.x) * blockDim.x; base < count;
         base += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = base + threadIdx.x;
        const int64_t c = (i / plane) % channels;
        const bool match = i < count && centered(x[i], m[c], r[c], g[c], b[c]) == norm[i];
        const unsigned votes = __ballot_sync(0xffffffffu, match);
        if (i < count && !(threadIdx.x & 7)) out[i >> 3] = uint8_t(votes >> (threadIdx.x & 31));
    }
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

// Match packed_temporal_cuda.cu, including the rounding boundaries before
// threshold comparisons. Both the checkpoint pass and replay use this step.
template <bool Stats>
__device__ __forceinline__ float advance(const Replay& p, float k, float a, float b,
                                         int64_t index, float& prev, float& slope) {
    float z;
    if constexpr (Stats) {
        const int64_t c = (index / p.spatial) % p.channels;
        const float m = p.mean[c], r = p.inv[c], g = p.gamma[c], bias = p.beta[c];
        const float scale = __fmul_rn(g, r);
        z = bit(p.centered, index) ? centered(p.x[index], m, r, g, bias)
                                  : __fmaf_rn(p.x[index], scale, bias - __fmul_rn(m, scale));
        if (p.identity && bit(p.identity, index)) z += 1.f;
    } else {
        z = snngrow_temporal::normalized(p.x, index, a, b, p.identity);
    }
    float u;
    if (!p.w) {
        u = prev + z;
    } else {
        const float leak = prev - p.rest;
        slope = p.decay ? z - leak : -leak;
        if (p.decay) {
            u = prev + __fmul_rn(slope, k);
        } else {
            const float retained = p.rest == 0.f
                ? __fmul_rn(prev, 1.f - k) : prev - __fmul_rn(leak, k);
            u = retained + z;
        }
    }
    const bool spike = Stats ? bit(p.fired, index) : u >= p.threshold;
    prev = spike ? (p.hard ? p.rest : u - p.threshold) : u;
    return u;
}

struct Sums {
    float scale, offset, k;

    template <bool Weight>
    __device__ __forceinline__ void reduce_warp() {
        #pragma unroll
        for (int d = 16; d; d /= 2) {
            scale += __shfl_down_sync(0xffffffffu, scale, d);
            offset += __shfl_down_sync(0xffffffffu, offset, d);
            if constexpr (Weight) k += __shfl_down_sync(0xffffffffu, k, d);
        }
    }
};

template <int Span, bool Long, bool Affine = true, bool Stats = false>
__device__ __forceinline__ Sums replay_one(const Replay& p, int64_t i, float k, float a, float b) {
    Sums sums{};
    const float initial = p.state ? p.state[i] : p.rest;
    float state_grad = p.dv ? p.dv[i] : 0.f;
    const int64_t last = Long ? (p.steps - 1) / Span * Span : 0;
    if (Long) {
        // Store only segment boundaries, in the output slots that will
        // eventually contain their gradients. The same thread reads them
        // before overwriting them, so this requires no extra workspace.
        float prev = initial, unused;
        for (int64_t t = 0; t < last; ++t) {
            advance<Stats>(p, k, a, b, t * p.frame + i, prev, unused);
            if ((t + 1) % Span == 0) p.normalized_grad[(t + 1) * p.frame + i] = prev;
        }
    }
    for (int64_t start = last; start >= 0; start -= Span) {
        float voltage[Span], slope[Span];
        float prev = start ? p.normalized_grad[start * p.frame + i] : initial;
        #pragma unroll
        for (int j = 0; j < Span; ++j) {
            if (start + j < p.steps) {
                const auto pos = (start + j) * p.frame + i;
                voltage[j] = advance<Stats>(p, k, a, b, pos, prev, slope[j]);
            }
        }
        #pragma unroll
        for (int j = Span - 1; j >= 0; --j) {
            if (start + j < p.steps) {
                const auto pos = (start + j) * p.frame + i;
                const float u = voltage[j];
                const bool spike = Stats ? bit(p.fired, pos) : u >= p.threshold;
                float du = p.hard && spike ? 0.f : state_grad;
                if (p.ds || !p.detach) {
                    float g = p.ds ? p.ds[pos] : 0.f;
                    if (!p.detach) g += state_grad * (p.hard ? p.rest - u : -p.threshold);
                    const float s = sigmoid(p.alpha * (u - p.threshold));
                    du += g * (1.f - s) * s * p.alpha;
                }
                if (p.w) sums.k += du * slope[j];
                const float dz = p.w && p.decay ? du * k : du;
                // This is BN's *output* gradient; its own backward applies
                // the channel scale after centering and projection.
                p.normalized_grad[pos] = dz;
                if constexpr (Affine) {
                    sums.scale += dz * p.x[pos];
                    sums.offset += dz;
                }
                state_grad = !p.w ? du : (!p.decay && p.rest == 0.f
                    ? du * (1.f - k) : du - __fmul_rn(du, k));
            }
        }
    }
    if (p.initial_grad) p.initial_grad[i] = state_grad;
    return sums;
}

constexpr int max_threads = 128;

template <int Span, bool Long, bool Full = false, bool Weight = true>
__global__ void replay(Replay p) {
    // Blocks own a range of positions from just one channel. Reduce
    // dscale, doffset and dk together without global atomics.
    __shared__ Sums partial[max_threads / 32];
    const int tid = threadIdx.x;
    if constexpr (Full) p.steps = Span;
    if constexpr (!Weight) p.w = nullptr;
    const float k = p.w ? sigmoid(*p.w) : 0.f;
    for (int64_t tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
        Sums sum{};
        if constexpr (Full) {
            // Common CIFAR stages have full tiles and power-of-two C, H*W.
            // Preserve the original lane mapping and reduction association.
            const unsigned channels = p.channels, spatial = p.spatial;
            const unsigned c = unsigned(tile) & (channels - 1);
            const unsigned pos = (unsigned(tile) >> (__ffs(channels) - 1)) * max_threads + tid;
            const unsigned sample = pos >> (__ffs(spatial) - 1);
            const unsigned i = (sample * channels + c) * spatial + (pos & (spatial - 1));
            sum = replay_one<Span, false>(p, i, k, p.scale[c], p.offset[c]);
        } else {
            const int64_t c = tile % p.channels;
            const int64_t pos = (tile / p.channels) * blockDim.x + tid;
            if (pos < p.frame / p.channels) {
                const int64_t i = ((pos / p.spatial) * p.channels + c) * p.spatial + pos % p.spatial;
                sum = replay_one<Span, Long>(p, i, k, p.scale[c], p.offset[c]);
            }
        }
        sum.reduce_warp<Weight>();
        if (tid % 32 == 0) partial[tid / 32] = sum;
        __syncthreads();
        if (tid < 32) {
            sum = tid < blockDim.x / 32 ? partial[tid] : Sums{};
            sum.reduce_warp<Weight>();
            if (tid == 0) {
                p.scale_grad[tile] = sum.scale;
                p.offset_grad[tile] = sum.offset;
                if constexpr (Weight) {
                    if (p.weight_grad) p.weight_grad[tile] = sum.k * (1.f - k) * k;
                }
            }
        }
        __syncthreads();
    }
}

// Normalization has already been replayed by the native BN backend. A flat
// frame tile avoids a division per spatial position, two unused reductions
// and two gradient workspaces. Only PLIF has a shared scalar derivative.
template <int Span, bool Long, bool Stats = false>
__global__ void replay_normalized(Replay p) {
    __shared__ float partial[max_threads / 32];
    const int tid = threadIdx.x;
    const float k = p.w ? sigmoid(*p.w) : 0.f;
    for (int64_t tile = blockIdx.x; tile < p.tiles; tile += gridDim.x) {
        const int64_t i = tile * blockDim.x + tid;
        float dk = i < p.frame ? replay_one<Span, Long, false, Stats>(p, i, k, 1.f, 0.f).k : 0.f;
        if (!p.w) continue;
        #pragma unroll
        for (int d = 16; d; d /= 2) dk += __shfl_down_sync(0xffffffffu, dk, d);
        if (tid % 32 == 0) partial[tid / 32] = dk;
        __syncthreads();
        if (tid == 0) {
            float total = partial[0];
            #pragma unroll
            for (int j = 1; j < max_threads / 32; ++j) total += partial[j];
            p.weight_grad[tile] = total * (1.f - k) * k;
        }
        __syncthreads();
    }
}

at::Tensor operand(const at::Tensor& x, const std::optional<at::Tensor>& y,
                   at::IntArrayRef shape) {
    if (!y) return {};
    TORCH_CHECK(y->device() == x.device() && y->layout() == at::kStrided &&
                y->scalar_type() == at::kFloat && y->sizes() == shape,
                "expected FP32 tensor of shape ", shape, " on ", x.device());
    return y->resolve_neg().contiguous();
}

float* ptr(const at::Tensor& t) {
    return t.defined() && t.numel() ? t.data_ptr<float>() : nullptr;
}

}  // namespace

at::Tensor bn_rounding_cuda(const at::Tensor& x, const at::Tensor& normalized,
                            const at::Tensor& mean, const at::Tensor& inv,
                            const at::Tensor& gamma, const at::Tensor& beta) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.layout() == at::kStrided &&
                x.dim() == 5 && x.numel() && x.is_contiguous() && !x.is_neg(),
                "expected contiguous nonempty FP32 CUDA sequence");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto n = x.numel(), c = x.size(2);
    const auto y = operand(x, normalized, x.sizes());
    const auto m = operand(x, mean, {c}), r = operand(x, inv, {c});
    const auto g = operand(x, gamma, {c}), b = operand(x, beta, {c});
    auto out = at::empty({(n - 1) / 8 + 1}, x.options().dtype(at::kByte));
    const int grid = std::min<int64_t>((n - 1) / 256 + 1, 65535);
    recipe_bits<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        ptr(x), ptr(y), ptr(m), ptr(r), ptr(g), ptr(b), n, c, x.size(3) * x.size(4),
        out.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

static std::vector<at::Tensor> replay_backward_impl(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& ds, const std::optional<at::Tensor>& dv,
    bool decay, double threshold, std::optional<double> reset, double alpha, bool detach,
    const at::Tensor* identity, bool normalized = false,
    const std::vector<at::Tensor>& recipe = {}) {
    TORCH_CHECK(current.is_cuda() && current.layout() == at::kStrided &&
                current.scalar_type() == at::kFloat, "expected FP32 CUDA current");
    TORCH_CHECK(current.dim() >= 3 && current.size(0) && current.size(2),
                "expected [T,N,C,...] with T,C > 0");
    const float rest = reset.value_or(0.);
    TORCH_CHECK(std::isfinite(float(threshold)) && std::isfinite(rest) &&
                std::isfinite(float(alpha)) && float(alpha) > 0, "invalid neuron parameters");
    const c10::cuda::CUDAGuard guard(current.device());
    const auto x = current.resolve_neg().contiguous();
    const auto skip = snngrow_temporal::identity_bytes(x, identity);
    const auto steps = x.size(0), channels = x.size(2), frame = x.numel() / steps;
    const auto sizes = x.sizes().slice(1);
    const auto initial = operand(x, state, sizes), weight = operand(x, w, {});
    const auto a = normalized ? at::Tensor() : operand(x, scale, {channels});
    const auto b = normalized ? at::Tensor() : operand(x, offset, {channels});
    const auto spike_grad = operand(x, ds, x.sizes()), state_grad = operand(x, dv, sizes);
    auto dz = at::empty_like(x);
    auto dp = state ? at::empty(sizes, x.options()) : at::empty({0}, x.options());
    const auto per_channel = frame / channels;
    const int threads = !normalized && per_channel <= 32 ? 32 : max_threads;
    const int64_t groups = per_channel ? (per_channel - 1) / threads + 1 : 0;
    const int64_t tiles = normalized ? (frame ? (frame - 1) / threads + 1 : 0) : groups * channels;
    auto da = normalized ? at::Tensor() : at::empty({groups, channels}, x.options());
    auto db = normalized ? at::Tensor() : at::empty_like(da);
    auto dw = at::empty({w ? tiles : 0}, x.options());
    if (frame) {
        Replay p{ptr(x), ptr(initial), ptr(weight), ptr(a), ptr(b), ptr(spike_grad), ptr(state_grad),
                 skip.defined() ? skip.data_ptr<uint8_t>() : nullptr,
                 ptr(dz), ptr(dp), ptr(dw), ptr(da), ptr(db), steps, frame, channels,
                 per_channel / x.size(1), tiles, float(threshold), rest, float(alpha),
                 reset.has_value(), decay, detach};
        const int grid = std::min<int64_t>(p.tiles, 65535);
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (!recipe.empty()) {
            const auto m = operand(x, recipe[0], {channels}), r = operand(x, recipe[1], {channels});
            const auto g = operand(x, recipe[2], {channels}), b = operand(x, recipe[3], {channels});
            const auto flags = snngrow_temporal::identity_bytes(x, &recipe[4]);
            const auto spikes = snngrow_temporal::identity_bytes(x, &recipe[5]);
            p.mean = ptr(m); p.inv = ptr(r); p.gamma = ptr(g); p.beta = ptr(b);
            p.centered = flags.data_ptr<uint8_t>(); p.fired = spikes.data_ptr<uint8_t>();
            if (steps <= 4) replay_normalized<4, false, true><<<grid, threads, 0, stream>>>(p);
            else if (steps <= 8) replay_normalized<8, false, true><<<grid, threads, 0, stream>>>(p);
            else replay_normalized<16, true, true><<<grid, threads, 0, stream>>>(p);
        } else if (normalized) {
            if (steps <= 4)
                replay_normalized<4, false><<<grid, threads, 0, stream>>>(p);
            else if (steps <= 8)
                replay_normalized<8, false><<<grid, threads, 0, stream>>>(p);
            else if (steps <= 16)
                replay_normalized<16, false><<<grid, threads, 0, stream>>>(p);
            else
                replay_normalized<16, true><<<grid, threads, 0, stream>>>(p);
        } else if ((steps == 4 || steps == 8) && x.numel() <= std::numeric_limits<int>::max()
                   && per_channel % max_threads == 0 && !(channels & (channels - 1))
                   && !(p.spatial & (p.spatial - 1))) {
            if (steps == 4) {
                if (w) replay<4, false, true, true><<<grid, threads, 0, stream>>>(p);
                else replay<4, false, true, false><<<grid, threads, 0, stream>>>(p);
            } else {
                if (w) replay<8, false, true, true><<<grid, threads, 0, stream>>>(p);
                else replay<8, false, true, false><<<grid, threads, 0, stream>>>(p);
            }
        } else if (steps <= 4)
            replay<4, false><<<grid, threads, 0, stream>>>(p);
        else if (steps <= 8)
            replay<8, false><<<grid, threads, 0, stream>>>(p);
        else if (steps <= 16)
            replay<16, false><<<grid, threads, 0, stream>>>(p);
        else
            replay<16, true><<<grid, threads, 0, stream>>>(p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (w) dw = dw.numel() == 1 ? dw.reshape({}) : dw.sum();
    if (normalized) return {dz, dp, dw};
    if (groups == 1) return {dz, dp, dw, da.view({channels}), db.view({channels})};
    return {dz, dp, dw, da.sum(at::IntArrayRef{0}), db.sum(at::IntArrayRef{0})};
}

std::vector<at::Tensor> replay_stats_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay, double threshold,
    std::optional<double> reset, double alpha, bool detach,
    const std::optional<at::Tensor>& identity, const std::vector<at::Tensor>& recipe) {
    TORCH_CHECK(recipe.size() == 6, "expected BN statistics, affine, rounding and spike bits");
    return replay_backward_impl(current, state, w, {}, {}, ds, dv, decay, threshold, reset, alpha,
                                detach, identity ? &*identity : nullptr, true, recipe);
}

std::vector<at::Tensor> replay_normalized_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay, double threshold,
    std::optional<double> reset, double alpha, bool detach,
    const std::optional<at::Tensor>& identity) {
    return replay_backward_impl(current, state, w, {}, {}, ds, dv, decay, threshold,
                                reset, alpha, detach, identity ? &*identity : nullptr, true);
}

std::vector<at::Tensor> replay_backward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& ds, const std::optional<at::Tensor>& dv,
    bool decay, double threshold, std::optional<double> reset, double alpha, bool detach) {
    return replay_backward_impl(current, state, w, scale, offset, ds, dv, decay, threshold,
                                reset, alpha, detach, nullptr);
}

std::vector<at::Tensor> replay_skip_backward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& ds, const std::optional<at::Tensor>& dv,
    bool decay, double threshold, std::optional<double> reset, double alpha, bool detach,
    const at::Tensor& identity) {
    return replay_backward_impl(current, state, w, scale, offset, ds, dv, decay, threshold,
                                reset, alpha, detach, &identity);
}
