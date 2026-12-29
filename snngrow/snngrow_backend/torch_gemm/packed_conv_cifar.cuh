// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cutlass/array.h>
#include <cutlass/gemm_coord.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <type_traits>

namespace snngrow {
namespace cifar {

// Each register fragment covers four channels and at least 512 pixels. For
// smaller planes the tile spans multiple independent batch/time samples.
// The K step is 32 input channels, each consisting of nine ordered taps.
template <int Width, int Stride>
struct Tile {
    static constexpr int output = Width / Stride;
    static constexpr int pixels = output * output;
    using Shape = cutlass::gemm::GemmShape<4, pixels < 512 ? 512 : pixels, 32>;
    static constexpr int images = Shape::kN / pixels;
    static constexpr int threads = Shape::kN / 4;
};

template <int W, int S, class Scalar, bool Wide = false>
__global__ void forward(const uint32_t* __restrict__ bits, const Scalar* __restrict__ weight,
                        cutlass::AlignedArray<float, 4>* __restrict__ out, int inputs, int outputs) {
    using T = Tile<W, S>;
    using Shape = typename T::Shape;
    using Vec = cutlass::AlignedArray<float, 4>;
    using Row = std::conditional_t<W == 32, uint32_t,
                std::conditional_t<W == 16, uint16_t, uint8_t>>;
    static_assert(!Wide || (W == 32 && S == 1), "wide tile requires whole 32-bit rows");
    // For 64->64 on 32x32 a second register fragment reuses each gate
    // across eight filters. Insert the two zero rows once during staging.
    constexpr int fragments = Wide ? 2 : 1;
    constexpr int unroll_channels = Wide ? 4 : 2;
    constexpr int pitch = W + (Wide ? 2 : 0);
    constexpr int words = W * W / 32;
    constexpr int chunk = Shape::kK;
    constexpr int image_words = Wide ? chunk * pitch : chunk * words;
    constexpr int vectors = T::pixels / 4;
    // Pad by one plane between images to avoid bank conflicts when a warp
    // spans several images. Each sample stays in its native packed layout.
    __shared__ uint32_t tile[T::images][image_words + words];
    __shared__ Vec filter[fragments][chunk * 9];
    const int ci = Wide ? 64 : inputs, co = Wide ? 64 : outputs;
    const int tid = threadIdx.x;
    const int oc = blockIdx.x * Shape::kM * fragments;
    const int batch = blockIdx.y * T::images;
    const int sample = tid / vectors, v = tid % vectors;
    const int y = (v * 4 / T::output) * S;
    const int x = (v * 4 % T::output) * S;
    Vec sum[Shape::kM * fragments];
    #pragma unroll
    for (int j = 0; j < Shape::kM * fragments; ++j) sum[j].clear();
    for (int base = 0; base < ci; base += chunk) {
        if (base) __syncthreads();
        // Coalesced OIHW reads, then a shared tap-major vector broadcast.
        // AMP weights are widened only on the staging path.
        #pragma unroll
        for (int i = tid; i < chunk * 9; i += T::threads) {
            #pragma unroll
            for (int l = 0; l < fragments; ++l) {
                Vec f;
                #pragma unroll
                for (int o = 0; o < Shape::kM; ++o)
                    f[o] = float(weight[((oc + l * Shape::kM + o) * ci + base) * 9 + i]);
                filter[l][i] = f;
            }
        }
        #pragma unroll
        for (int i = tid; i < T::images * image_words; i += T::threads) {
            if constexpr (Wide) {
                const int row = i % pitch - 1;
                tile[0][i] = unsigned(row) < W
                    ? bits[((batch * ci + base + i / pitch) * W) + row] : 0;
            } else {
                const int b = i / image_words, index = i % image_words;
                tile[b][index] = bits[((batch + b) * ci + base) * words + index];
            }
        }
        __syncthreads();
        const Row* rows = reinterpret_cast<const Row*>(tile[sample]);
        // The wide warp owns four adjacent rows. One lane examines
        // the six padded input rows of each channel, including halos.
        // One ballot covers all 32 channels of this K tile.
        unsigned occupied = 0;
        if constexpr (Wide) {
            static_assert(chunk == 32 && T::output == 32);
            const Row* stripe = rows + (tid % 32) * pitch + (tid / 32) * 4;
            unsigned any = 0;
            #pragma unroll
            for (int r = 0; r < 6; ++r) any |= stripe[r];
            occupied = __ballot_sync(0xffffffffu, any != 0);
        }
        #pragma unroll unroll_channels
        for (int c = 0; c < chunk; ++c) {
            const Row* center = rows + c * pitch + y + int(Wide);
            const unsigned patch[] = {Wide || y ? unsigned(center[-1]) : 0u, unsigned(center[0]),
                                      Wide || y + 1 < W ? unsigned(center[1]) : 0u};
            if constexpr (Wide) {
                if (!(occupied & (1u << c))) continue;
            } else if (!__any_sync(0xffffffffu, (patch[0] | patch[1] | patch[2]) != 0)) continue;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                // Whole 32-bit rows use lane-local tap selectors reused
                // across the K loop. The left and right halos select zero.
                // The other tiles keep the aligned row window.
                const unsigned line = patch[r];
                const unsigned gates = Wide ? line : __funnelshift_r(line << 1, line >> 31, x);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    #pragma unroll
                    for (int l = 0; l < fragments; ++l) {
                        const Vec f = filter[l][c * 9 + r * 3 + s];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const unsigned tap = 1u << (j * S + s);
                            const unsigned selector = Wide ? (x ? tap << (x - 1) : tap >> 1) : tap;
                            if (gates & selector) {
                                #pragma unroll
                                for (int o = 0; o < Shape::kM; ++o) sum[l * Shape::kM + o][j] += f[o];
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < Shape::kM * fragments; ++o)
        out[((batch + sample) * co + oc + o) * vectors + v] = sum[o];
}

template <int W, int S, class Scalar>
bool launch(const uint8_t* data, const Scalar* weight, float* result, int n, int ci, int co,
            cudaStream_t stream) {
    using T = Tile<W, S>;
    if (n % T::images || n / T::images > 65535) return false;
    if constexpr (W == 32 && S == 1) {
        if (ci == 64 && co == 64) {
            forward<W, S, Scalar, true><<<dim3(8, n), T::threads, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(data), weight,
                reinterpret_cast<cutlass::AlignedArray<float, 4>*>(result), ci, co);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return true;
        }
    }
    const dim3 grid(co / 4, n / T::images);
    forward<W, S><<<grid, T::threads, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(data), weight,
        reinterpret_cast<cutlass::AlignedArray<float, 4>*>(result), ci, co);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// A full 4x4 plane occupies half a word. Each warp computes one output
// row for 16 images: half of the lanes handle columns 0/1, the rest 2/3.
// Keep eight FP32 accumulators per thread to expose more independent warps
// than the 4x4 register tiles used on larger maps.
using Small = cutlass::gemm::GemmShape<4, 16, 32>;

template <class Scalar>
__global__ void small_forward(const uint32_t* __restrict__ bits,
                              const Scalar* __restrict__ weight,
                              cutlass::AlignedArray<float, 2>* __restrict__ out,
                              int ci, int co) {
    using Filter = cutlass::AlignedArray<float, Small::kM>;
    using Pair = cutlass::AlignedArray<float, 2>;
    __shared__ Filter filter[Small::kK * 9];
    // Odd pitch avoids conflicts between images when reading channel pairs.
    __shared__ uint32_t packed[Small::kN][Small::kK / 2 + 1];
    const int tid = threadIdx.x;
    const int oc = blockIdx.x * Small::kM;
    const int batch = blockIdx.y * Small::kN;
    const int sample = tid % Small::kN, y = tid / 32, right = tid % 32 / Small::kN;
    const int first = y == 0 ? 3 : 0;
    const int shift = y == 0 ? 0 : 4 * (y - 1);
    Pair sum[Small::kM];
    #pragma unroll
    for (int o = 0; o < Small::kM; ++o) sum[o].clear();
    for (int base = 0; base < ci; base += Small::kK) {
        if (base) __syncthreads();
        #pragma unroll
        for (int i = tid; i < Small::kK * 9; i += 128) {
            Filter f;
            #pragma unroll
            for (int o = 0; o < Small::kM; ++o)
                f[o] = float(weight[((oc + o) * ci + base) * 9 + i]);
            filter[i] = f;
        }
        #pragma unroll
        for (int i = tid; i < Small::kN * (Small::kK / 2); i += 128) {
            const int n = i / (Small::kK / 2), idx = i % (Small::kK / 2);
            packed[n][idx] = bits[((batch + n) * ci + base) / 2 + idx];
        }
        __syncthreads();
        #pragma unroll 2
        for (int c = 0; c < Small::kK; ++c) {
            const unsigned plane = (packed[sample][c / 2] >> (16 * (c % 2))) & 0xffffu;
            // Each nibble becomes one zero-padded four-bit window. Mask
            // before the left shift or after the right shift to isolate rows.
            const unsigned windows = (right ? (plane >> 1) & 0x7777u
                                            : (plane & 0x7777u) << 1) >> shift;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                // The top and bottom warps both visit just two rows, in
                // increasing kernel order. They differ in their first tap.
                if (r == 2 && (y == 0 || y == 3)) continue;
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const Filter f = filter[c * 9 + first + r * 3 + s];
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (windows & (1u << (r * 4 + s + j))) {
                            #pragma unroll
                            for (int o = 0; o < Small::kM; ++o) sum[o][j] += f[o];
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < Small::kM; ++o)
        out[((batch + sample) * co + oc + o) * 8 + y * 2 + right] = sum[o];
}

template <class Scalar, class Params>
bool try_forward(const uint8_t* data, const Scalar* weight, float* result,
                 Params p, int per_group, cudaStream_t stream) {
    if (p.n < 64 || p.ci < 64 || p.ci % 32 || p.co < 32 || p.co % 4 ||
        per_group != p.ci || p.h != p.w || (p.w != 4 && p.w != 8 && p.w != 16 && p.w != 32) ||
        p.kh != 3 || p.kw != 3 || p.sy != p.sx || p.sy > 2 ||
        p.py != 1 || p.px != 1 || p.dy != 1 || p.dx != 1 ||
        int64_t(p.n) * p.ci > INT_MAX / (p.w == 4 ? 1 : p.h * p.w / 32) ||
        int64_t(p.n) * p.co > INT_MAX / (p.oh * p.ow) ||
        int64_t(p.co) * p.filter > INT_MAX ||
        reinterpret_cast<uintptr_t>(data) % alignof(uint32_t)) return false;
    if (p.w == 4) {
        if (p.sy != 1 || p.n % Small::kN || p.n / Small::kN > 65535) return false;
        const dim3 grid(p.co / Small::kM, p.n / Small::kN);
        small_forward<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(data), weight,
            reinterpret_cast<cutlass::AlignedArray<float, 2>*>(result), p.ci, p.co);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return true;
    }
    auto kernel = p.w == 32
        ? (p.sy == 1 ? launch<32, 1, Scalar> : launch<32, 2, Scalar>)
        : p.w == 16 ? (p.sy == 1 ? launch<16, 1, Scalar> : launch<16, 2, Scalar>)
                    : (p.sy == 1 ? launch<8, 1, Scalar> : launch<8, 2, Scalar>);
    return kernel(data, weight, result, p.n, p.ci, p.co, stream);
}

}  // namespace cifar
}  // namespace snngrow
