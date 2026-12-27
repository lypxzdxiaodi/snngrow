// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cutlass/gemm_coord.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

namespace snngrow {
namespace linear_tiles {

// CUTLASS coordinates are (output rows, output columns, reduction depth).
// The default weight layout is [N,K], so a group of eight adjacent lanes
// can read all 32 features of a packed word with one aligned quartet per lane.
using ForwardWarp = cutlass::gemm::GemmShape<4, 16, 32>;
using ForwardBlock = cutlass::gemm::GemmShape<4 * ForwardWarp::kM,
                                             ForwardWarp::kN, ForwardWarp::kK>;

// Four lane groups per warp. Each group computes a 4x4 fragment, with each
// lane accumulating every eighth nibble. Only the final reduction needs
// communication. We never write the decoded gates to a temporary tensor.
template <typename Quartet>
__global__ void forward(const uint32_t* __restrict__ words,
                        const Quartet* __restrict__ weight,
                        float* __restrict__ out, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = blockIdx.y * ForwardBlock::kM + warp * ForwardWarp::kM;
    const int col = blockIdx.x * ForwardBlock::kN + (lane / 8) * 4;
    const int shift = (lane % 8) * 4;
    const int pitch = k / ForwardBlock::kK;
    float acc[4][4] = {};
    #pragma unroll 2
    for (int z = 0; z < pitch; ++z) {
        uint32_t gates[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            gates[r] = words[(row + r) * pitch + z] >> shift;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            // Materialize the aligned quartet before conversion so the load
            // stays vectorized for both float4 and low-precision fragments.
            const Quartet packed = weight[(col + c) * (k / 4) + z * 8 + lane % 8];
            const float4 v = packed;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (gates[r] & 1u) acc[r][c] += v.x;
                if (gates[r] & 2u) acc[r][c] += v.y;
                if (gates[r] & 4u) acc[r][c] += v.z;
                if (gates[r] & 8u) acc[r][c] += v.w;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int d = 4; d; d /= 2) {
                acc[r][c] += __shfl_down_sync(0xffffffffu, acc[r][c], d, 8);
            }
        }
        if (lane % 8 == 0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) out[(row + r) * n + col + c] = acc[r][c];
        }
    }
}

// For long rows, have the warp read 32 consecutive mask words per row,
// one word per lane. A shuffle broadcasts the next word to all four lane
// groups. Keep the same nibble assignment and reduction order as forward.
using WideWarp = cutlass::gemm::GemmShape<ForwardWarp::kM, ForwardWarp::kN,
                                         32 * ForwardWarp::kK>;

template <bool Tail, typename Quartet>
__global__ void forward_wide(const uint32_t* __restrict__ words,
                             const Quartet* __restrict__ weight,
                             float4* __restrict__ out, int m, int n, int k) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = blockIdx.y * ForwardBlock::kM + warp * WideWarp::kM;
    const int col = blockIdx.x * ForwardBlock::kN + (lane / 8) * 4;
    if (Tail && row >= m) return;  // warp-uniform
    // All lanes must participate in the shuffles. Inactive groups read
    // a legal quartet and discard their result at the store.
    const int src = Tail && col >= n ? 0 : col;
    const int shift = (lane % 8) * 4;
    float acc[4][4] = {};
    for (int start = 0; start < k; start += WideWarp::kK) {
        uint32_t local[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            local[r] = Tail && (row + r >= m || start + lane * 32 >= k)
                ? 0u : words[(row + r) * (k / 32) + start / 32 + lane];
        }
        // A warp shares a 4 x 1024 region. The ballot tells us which
        // groups of 32 features have any spike across the four rows.
        // Enumerating only occupied groups preserves the accumulation order.
        auto accumulate = [&](int i) {
            uint32_t gates[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                gates[r] = __shfl_sync(0xffffffffu, local[r], i) >> shift;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const Quartet packed = weight[(src + c) * (k / 4) + start / 4 + i * 8 + lane % 8];
                const float4 v = packed;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (gates[r] & 1u) acc[r][c] += v.x;
                    if (gates[r] & 2u) acc[r][c] += v.y;
                    if (gates[r] & 4u) acc[r][c] += v.z;
                    if (gates[r] & 8u) acc[r][c] += v.w;
                }
            }
        };
        unsigned occupied = __ballot_sync(0xffffffffu,
            (local[0] | local[1] | local[2] | local[3]) != 0);
        if (__popc(occupied) <= 16) {
            while (occupied) {
                accumulate(__ffs(occupied) - 1);
                occupied &= occupied - 1;
            }
        } else {
            #pragma unroll 4
            for (int i = 0; i < (Tail ? min(32, (k - start) / 32) : 32); ++i) accumulate(i);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            #pragma unroll
            for (int d = 4; d; d /= 2) {
                acc[r][c] += __shfl_down_sync(0xffffffffu, acc[r][c], d, 8);
            }
        }
        if (lane % 8 == 0 && (!Tail || (row + r < m && col < n))) {
            out[(row + r) * (n / 4) + col / 4] =
                make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        }
    }
}

// Callers check matrix sizes and alignment for the specific weight quartet.
template <typename Quartet>
bool try_forward(const uint32_t* words, const Quartet* values, float* out,
                 int m, int n, int k, cudaStream_t stream) {
    if (n % 4 || k % ForwardBlock::kK || m > 65535 * ForwardBlock::kM) return false;
    const dim3 grid((n + ForwardBlock::kN - 1) / ForwardBlock::kN,
                    (m + ForwardBlock::kM - 1) / ForwardBlock::kM);
    const bool partial = m % ForwardBlock::kM || n % ForwardBlock::kN;
    if (k >= WideWarp::kK && reinterpret_cast<uintptr_t>(out) % alignof(float4) == 0) {
        auto kernel = partial || k % WideWarp::kK
            ? forward_wide<true, Quartet> : forward_wide<false, Quartet>;
        kernel<<<grid, 128, 0, stream>>>(
            words, values, reinterpret_cast<float4*>(out), m, n, k);
    } else {
        if (partial) return false;
        forward<Quartet><<<grid, 128, 0, stream>>>(words, values, out, n, k);
    }
    return true;
}

}  // namespace linear_tiles
}  // namespace snngrow
