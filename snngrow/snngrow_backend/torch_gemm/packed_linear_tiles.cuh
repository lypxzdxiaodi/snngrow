// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "packed_linear_forward.cuh"

#include <cutlass/gemm_coord.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

namespace snngrow {
namespace linear_tiles {

// dW = G[M,N].T @ X[M,K]. Four warps share 32 rows of gradients and
// bitmasks. Within a warp each lane tests a different bit of the same word
// and conditionally adds four gradients. X stays in its original orientation.
using GradWarp = cutlass::gemm::GemmShape<4, 128, 32>;
using GradBlock = cutlass::gemm::GemmShape<4 * GradWarp::kM,
                                          GradWarp::kN, GradWarp::kK>;

__global__ void weight_grad(const uint4* __restrict__ words,
                            const float4* __restrict__ grad,
                            float* __restrict__ out, int m, int n, int k) {
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int row = blockIdx.y * GradBlock::kM;
    const int col = blockIdx.x * GradBlock::kN;
    const uint32_t bit = 1u << lane;
    __shared__ uint4 masks[GradBlock::kK];
    __shared__ float4 tile[GradBlock::kK][4];
    float acc[4][4] = {};
    for (int z = 0; z < m; z += GradBlock::kK) {
        if (warp == 0) masks[lane] = words[(z + lane) * (k / 128) + blockIdx.x];
        tile[t / 4][t % 4] = grad[(z + t / 4) * (n / 4) + row / 4 + t % 4];
        __syncthreads();
        #pragma unroll 8
        for (int q = 0; q < GradBlock::kK; ++q) {
            const float4 v = tile[q][warp];
            const uint4 a = masks[q];
            const uint32_t gates[4] = {a.x, a.y, a.z, a.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (gates[j] & bit) {
                    acc[0][j] += v.x;
                    acc[1][j] += v.y;
                    acc[2][j] += v.z;
                    acc[3][j] += v.w;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[(row + warp * 4 + r) * k + col + j * 32 + lane] = acc[r][j];
        }
    }
}

// For small batches the whole reduction fits in registers. Map the grid
// directly to the [N,K] gradient, so even N=1 has no padded channel work.
__global__ void head_grad(const uint32_t* __restrict__ words,
                          const float* __restrict__ grad,
                          float* __restrict__ out, int m, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 512 + (threadIdx.x / 32) * 128;
    const int row = blockIdx.y;
    const uint32_t bit = 1u << lane;
    float acc[4] = {};
    #pragma unroll 8
    for (int i = 0; i < m; ++i) {
        const float g = grad[i * n + row];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (words[i * (k / 32) + col / 32 + j] & bit) acc[j] += g;
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out[row * k + col + j * 32 + lane] = acc[j];
}

// The caller has verified shapes, devices, payload length and non-empty
// dimensions. Fall back to the generic int64 tiles for oversized problems,
// misaligned storage offsets, and tiles crossing a matrix boundary.
template <bool DW>
bool try_launch(const uint8_t* bytes, const float* dense, float* out,
                int64_t m, int64_t n, int64_t k, cudaStream_t stream) {
    constexpr int64_t limit = std::numeric_limits<int>::max();
    if (m > limit / k || n > limit / k || m > limit / n ||
        reinterpret_cast<uintptr_t>(bytes) % alignof(uint32_t)) return false;
    const auto* words = reinterpret_cast<const uint32_t*>(bytes);
    if (DW && m <= 16 && n <= 32 && k >= 1024 && k % 512 == 0) {
        head_grad<<<dim3(k / 512, n), 128, 0, stream>>>(words, dense, out, m, n, k);
        return true;
    }
    if (reinterpret_cast<uintptr_t>(dense) % alignof(float4)) return false;
    const auto* values = reinterpret_cast<const float4*>(dense);
    if (DW) {
        if (n % GradBlock::kM || k % GradBlock::kN || m % GradBlock::kK ||
            n / GradBlock::kM > 65535 || reinterpret_cast<uintptr_t>(bytes) % alignof(uint4))
            return false;
        const dim3 grid(k / GradBlock::kN, n / GradBlock::kM);
        weight_grad<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint4*>(bytes), values, out, m, n, k);
    } else {
        return try_forward(words, values, out, m, n, k, stream);
    }
    return true;
}

}  // namespace linear_tiles
}  // namespace snngrow
