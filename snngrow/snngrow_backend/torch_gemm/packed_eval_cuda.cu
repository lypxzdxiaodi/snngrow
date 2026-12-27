// SPDX-License-Identifier: Apache-2.0
#include "packed_eval_cuda.h"
#include "packed_temporal_cuda.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr int threads = 256;

struct Params {
    const float *x, *mean, *invstd, *scale, *offset, *w;
    const uint8_t* skip;
    uint8_t* bits;
    int64_t steps, frame, channels, spatial;
    float threshold, rest;
    bool decay, hard;
};

struct Projected : Params {
    const float *shortcut, *skip_mean, *skip_invstd, *skip_gamma, *skip_beta;
};

struct Channel {
    float scale, offset, mean, invstd;
};

struct Pair {
    Channel main, shortcut;
};

__device__ __forceinline__ Channel channel(const Params& p, int64_t c) {
    return {p.scale[c], p.offset[c], p.mean ? p.mean[c] : 0.f,
            p.invstd ? p.invstd[c] : 1.f};
}

__device__ __forceinline__ Pair channel(const Projected& p, int64_t c) {
    return {channel(static_cast<const Params&>(p), c),
            {p.skip_gamma[c], p.skip_beta[c], p.skip_mean[c], p.skip_invstd[c]}};
}

__device__ __forceinline__ float normalize(float x, Channel a) {
    return __fmaf_rn(__fmul_rn(x - a.mean, a.scale), a.invstd, a.offset);
}

template <typename Index>
__device__ __forceinline__ float read_current(const Params& p, Channel a, Index i) {
    const float x = p.x[i];
    // The observed NCHW CUDA BN ordering rounds gamma * (x - mean) first.
    // Folded coefficients retain temporal_forward_cuda's two roundings.
    const float z = p.mean ? normalize(x, a) : __fmul_rn(x, a.scale) + a.offset;
    return p.skip && ((p.skip[i >> 3] >> (i & 7)) & 1) ? z + 1.f : z;
}

template <typename Index>
__device__ __forceinline__ float read_current(const Projected& p, Pair a, Index i) {
    // Match two distinct eval-mode BatchNorm calls followed by torch.add.
    // No normalized image, merged current or final voltage is materialized.
    return __fadd_rn(normalize(p.x[i], a.main), normalize(p.shortcut[i], a.shortcut));
}

// Match packed_temporal for the PLIF charge and for both reset modes.
template <bool Plif>
__device__ __forceinline__ bool advance(const Params& p, float& v, float x, float k) {
    float u;
    if (!Plif) {
        u = v + x;
    } else if (p.decay) {
        u = v + __fmul_rn(x - (v - p.rest), k);
    } else {
        const float retained = p.rest == 0.f ? __fmul_rn(v, 1.f - k)
                                             : v - __fmul_rn(v - p.rest, k);
        u = retained + x;
    }
    const bool hit = u >= p.threshold;
    v = hit ? (p.hard ? p.rest : u - p.threshold) : u;
    return hit;
}

// One lane owns one neuron across the full sequence. Specialize T=4 and
// T=8 so independent current loads can issue ahead of the state recurrence.
template <int Steps, bool Plif, typename Input>
__global__ void aligned(Input p) {
    const unsigned frame = p.frame;
    const unsigned spatial = p.spatial;
    const unsigned channels = p.channels;
    const unsigned lane = threadIdx.x & 31;
    const float k = Plif ? 1.f / (1.f + expf(-*p.w)) : 0.f;
    const unsigned start = blockIdx.x * threads + (threadIdx.x & ~31u);
    for (unsigned base = start; base < frame; base += gridDim.x * threads) {
        const unsigned i = base + lane;
        const bool live = i < frame;
        const unsigned plane = !(spatial & (spatial - 1)) ? i >> (__ffs(spatial) - 1) : i / spatial;
        const unsigned c = !(channels & (channels - 1)) ? plane & (channels - 1) : plane % channels;
        const auto a = channel(p, c);
        float v = p.rest;
        const int steps = Steps ? Steps : int(p.steps);
        #pragma unroll
        for (int t = 0; t < steps; ++t) {
            const unsigned index = t * frame + i;
            const bool hit = live && advance<Plif>(p, v, read_current(p, a, index), k);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            if (lane < 4 && base + lane * 8 < frame)
                p.bits[(t * frame + base) / 8 + lane] = uint8_t(mask >> (8 * lane));
        }
    }
}

// In the general path a warp owns all bytes starting within a 24-neuron
// interval. Seven extra lanes finish the last byte, wrapping into later
// frames if necessary. Their state is replayed up to the first needed step.
template <bool Plif, typename Input>
__global__ void irregular(Input p) {
    const int lane = threadIdx.x & 31;
    const int64_t warp = (int64_t(blockIdx.x) * threads + threadIdx.x) / 32;
    const float k = Plif ? 1.f / (1.f + expf(-*p.w)) : 0.f;
    for (int64_t base = warp * 24; base < p.frame;
         base += int64_t(gridDim.x) * (threads / 32) * 24) {
        const int owned = p.frame - base < 24 ? int(p.frame - base) : 24;
        const bool live = lane < owned + 7;
        const int64_t raw = base + lane;
        const int64_t wrap = raw / p.frame;
        const int64_t i = raw - wrap * p.frame;
        const auto a = channel(p, (i / p.spatial) % p.channels);
        float v = p.rest;
        for (int64_t t = 0; live && t < wrap && t < p.steps; ++t)
            advance<Plif>(p, v, read_current(p, a, t * p.frame + i), k);
        for (int64_t t = 0; t < p.steps; ++t) {
            const int64_t first = t * p.frame + base;
            const bool hit = live && t + wrap < p.steps &&
                             advance<Plif>(p, v, read_current(p, a, first + lane), k);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            const int shift = int((8 - first % 8) % 8) + 8 * lane;
            if (shift < owned) p.bits[(first + shift) / 8] = uint8_t(mask >> shift);
        }
    }
}

template <bool Plif, typename Input>
void launch(Input p) {
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const bool fast = p.frame % 8 == 0 && p.steps * p.frame <= std::numeric_limits<int>::max();
    const int tile = (threads / 32) * (fast ? 32 : 24);
    const int blocks = std::min<int64_t>((p.frame - 1) / tile + 1, 65535);
    if (!fast) irregular<Plif><<<blocks, threads, 0, stream>>>(p);
    else if (p.steps == 4) aligned<4, Plif><<<blocks, threads, 0, stream>>>(p);
    else if (p.steps == 8) aligned<8, Plif><<<blocks, threads, 0, stream>>>(p);
    else aligned<0, Plif><<<blocks, threads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor operand(const at::Tensor& current, const at::Tensor& value, at::IntArrayRef shape) {
    TORCH_CHECK(value.layout() == at::kStrided && value.device() == current.device() &&
                value.scalar_type() == at::kFloat && value.sizes() == shape,
                "expected FP32 operand of shape ", shape, " on ", current.device());
    return value.resolve_neg().contiguous();
}

at::Tensor evaluate(
    const at::Tensor& current, const std::optional<at::Tensor>& mean,
    const std::optional<at::Tensor>& invstd, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& skip,
    bool decay_input, double threshold, std::optional<double> reset,
    at::TensorList projection) {
    TORCH_CHECK(current.is_cuda() && current.layout() == at::kStrided &&
                current.scalar_type() == at::kFloat && current.dim() == 5 &&
                current.size(0) > 0 && current.size(2) > 0,
                "expected FP32 CUDA current [T,N,C,H,W] with positive T and C");
    TORCH_CHECK(mean.has_value() == invstd.has_value(), "mean and invstd must be supplied together");
    const float rest = reset.value_or(0.);
    TORCH_CHECK(std::isfinite(float(threshold)) && std::isfinite(rest),
                "expected finite threshold and reset voltage");
    const c10::cuda::CUDAGuard guard(current.device());
    const auto x = current.resolve_neg().contiguous();
    const auto channels = x.size(2);
    const auto m = mean ? operand(x, *mean, {channels}) : at::Tensor();
    const auto r = invstd ? operand(x, *invstd, {channels}) : at::Tensor();
    const auto a = operand(x, scale, {channels});
    const auto b = operand(x, offset, {channels});
    const auto weight = w ? operand(x, *w, {}) : at::Tensor();
    const auto identity = snngrow_temporal::identity_bytes(x, skip ? &*skip : nullptr);
    const auto n = x.numel();
    auto result = at::empty({n / 8 + (n % 8 != 0)}, x.options().dtype(at::kByte));
    Params p{x.data_ptr<float>(), mean ? m.data_ptr<float>() : nullptr,
             invstd ? r.data_ptr<float>() : nullptr, a.data_ptr<float>(), b.data_ptr<float>(),
             w ? weight.data_ptr<float>() : nullptr, skip ? identity.data_ptr<uint8_t>() : nullptr,
             result.data_ptr<uint8_t>(), x.size(0), n / x.size(0), channels, x.size(3) * x.size(4),
             float(threshold), rest, decay_input, reset.has_value()};
    if (projection.empty()) {
        if (!n) return result;
        if (w) launch<true>(p);
        else launch<false>(p);
    } else {
        const auto y = operand(x, projection[0], x.sizes());
        const auto ym = operand(x, projection[1], {channels});
        const auto yr = operand(x, projection[2], {channels});
        const auto ya = operand(x, projection[3], {channels});
        const auto yb = operand(x, projection[4], {channels});
        if (!n) return result;
        Projected pair{p, y.data_ptr<float>(), ym.data_ptr<float>(), yr.data_ptr<float>(),
                       ya.data_ptr<float>(), yb.data_ptr<float>()};
        if (w) launch<true>(pair);
        else launch<false>(pair);
    }
    return result;
}
} // namespace

at::Tensor packed_eval_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& mean,
    const std::optional<at::Tensor>& invstd, const at::Tensor& scale, const at::Tensor& offset,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& skip,
    bool decay_input, double threshold, std::optional<double> reset) {
    return evaluate(current, mean, invstd, scale, offset, w, skip, decay_input, threshold, reset, {});
}

at::Tensor packed_eval_projection_cuda(
    const at::Tensor& current, const at::Tensor& mean, const at::Tensor& invstd,
    const at::Tensor& gamma, const at::Tensor& beta, const std::optional<at::Tensor>& w,
    const at::Tensor& shortcut, const at::Tensor& skip_mean, const at::Tensor& skip_invstd,
    const at::Tensor& skip_gamma, const at::Tensor& skip_beta,
    bool decay_input, double threshold, std::optional<double> reset) {
    return evaluate(current, mean, invstd, gamma, beta, w, std::nullopt,
                    decay_input, threshold, reset,
                    {shortcut, skip_mean, skip_invstd, skip_gamma, skip_beta});
}
