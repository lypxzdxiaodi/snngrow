// SPDX-License-Identifier: Apache-2.0
#pragma once
// Four IF steps and N <= 32. Each block covers one 256-element tile.
// Partial sums are laid out by channel, batch, then spatial tile.
#include <cuda_runtime.h>

namespace snngrow_if_bn {
constexpr unsigned full = 0xffffffffu;
constexpr int tile = 256;

__device__ __forceinline__ float2 sum_warp(float2 v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        v.x += __shfl_down_sync(full, v.x, d);
        v.y += __shfl_down_sync(full, v.y, d);
    }
    return v;
}

// The packed forward decision gates the hard-reset Jacobian. Voltage is
// still required for the sigmoid surrogate and the undetached reset term.
template<int Tiles>
__global__ void if_bn_partials(
    const float* x, const float* u, const unsigned* bits, const float* ds,
    const float* mean, float* dy, float2* partial, int batch, int channels,
    float alpha, float threshold, float reset, int hard, int detach) {
    const int tid = threadIdx.x, lane = tid % 32;
    const int n = blockIdx.x / (channels * Tiles), c = (blockIdx.x / Tiles) % channels;
    const int part = n * Tiles + blockIdx.x % Tiles;
    const int frame = batch * channels * tile * Tiles;
    const int i = blockIdx.x * tile + tid;
    const float mu = mean[c];
    float carry = 0.f;
    float2 total = make_float2(0.f, 0.f);
    #pragma unroll
    for (int t = 3; t >= 0; --t) {
        const int k = i + t * frame;
        const float v = u[k];
        float g = ds[k];
        if (!detach) g += carry * (hard ? reset - v : -threshold);
        const float s = 1.f / (1.f + expf(-alpha * (v - threshold)));
        const bool fired = hard && (bits[k / 32] & (1u << lane));
        carry = (fired ? 0.f : carry) + g * (1.f - s) * s * alpha;
        dy[k] = carry;
        total.x += carry;
        total.y += carry * (x[k] - mu);
    }
    __shared__ float2 warps[8];
    total = sum_warp(total);
    if (!lane) warps[tid / 32] = total;
    __syncthreads();
    if (tid < 32) {
        total = sum_warp(tid < 8 ? warps[tid] : make_float2(0.f, 0.f));
        if (!tid) partial[c * batch * Tiles + part] = total;
    }
}

// Replicate the final channel reduction across warps. Each warp owns
// disjoint positions in the private dY scratch. Only one stores dGamma,dBeta.
template<int Tiles>
__global__ void bn_finish(
    const float* x, const float* mean, const float* inv, const float* gamma,
    const float2* partial, float* dy, float* dg, float* db, int batch, int channels) {
    const int tid = threadIdx.x, lane = tid % 32;
    const int c = (blockIdx.x / Tiles) % channels;
    const int frame = batch * channels * tile * Tiles;
    const float mu = mean[c], r = inv[c], a = gamma[c] * r;
    const float reciprocal = 1.f / (4 * batch * tile * Tiles);
    float2 v = make_float2(0.f, 0.f);
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) {
        const int i = j * 32 + lane;
        if (i < batch * Tiles) {
            const float2 value = partial[c * batch * Tiles + i];
            v.x += value.x;
            v.y += value.y;
        }
    }
    v = sum_warp(v);
    const float beta_grad = __shfl_sync(full, v.x, 0);
    const float gamma_grad = __shfl_sync(full, v.y, 0) * r;
    if (blockIdx.x < channels * Tiles && !(blockIdx.x % Tiles) && !tid) {
        dg[c] = gamma_grad;
        db[c] = beta_grad;
    }
    const float shift = beta_grad * reciprocal;
    const float slope = r * gamma_grad * reciprocal;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int k = t * frame + blockIdx.x * tile + tid;
        dy[k] = a * ((dy[k] - shift) - (x[k] - mu) * slope);
    }
}
template<int Tiles>
inline void launch(const float* x, const float* u, const unsigned* bits, const float* ds,
                   const float* mean, const float* inv, const float* gamma,
                   float2* partial, float* dx, float* dg, float* db,
                   int batch, int channels, float alpha, float threshold, float reset,
                   bool hard, bool detach, cudaStream_t stream) {
    const int blocks = batch * channels * Tiles;
    if_bn_partials<Tiles><<<blocks, tile, 0, stream>>>(
        x, u, bits, ds, mean, dx, partial, batch, channels, alpha, threshold, reset, hard, detach);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    bn_finish<Tiles><<<blocks, tile, 0, stream>>>(
        x, mean, inv, gamma, partial, dx, dg, db, batch, channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace snngrow_if_bn
