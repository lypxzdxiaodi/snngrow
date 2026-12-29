// SPDX-License-Identifier: Apache-2.0
#include "packed_terms_dw_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <cutlass/gemm_coord.h>
#include <algorithm>
#include <climits>
#include <type_traits>

namespace {

struct Sources {
    const uint8_t* ptr[8];
    int terms;
};

struct Conv {
    int n, ci, co, h, w, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    int ci_group, co_group, plane, out_plane, filter;
};

// Carry-save addition on independent bit positions. The masks never carry
// across a pixel, channel, or batch boundary. Two or three streams need
// just two masks, and eight simultaneous spikes require the fourth mask.
__device__ __forceinline__ unsigned add3(unsigned a, unsigned b, unsigned c, unsigned& hi) {
    hi = (a & b) | ((a ^ b) & c);
    return a ^ b ^ c;
}

template <int Levels, class Word = uint32_t>
__device__ __forceinline__ void count_words(
    const Sources& src, int64_t index, unsigned (&m)[Levels]) {
    unsigned v[8] = {};
    #pragma unroll
    for (int t = 0; t < (Levels == 2 ? 3 : 8); ++t)
        if (t < src.terms) v[t] = reinterpret_cast<const Word*>(src.ptr[t])[index];
    unsigned a, b, c, d;
    const unsigned x = add3(v[0], v[1], v[2], a);
    if constexpr (Levels == 2) {
        m[0] = x;
        m[1] = a;
    } else {
        const unsigned y = add3(v[3], v[4], v[5], b);
        const unsigned z = add3(v[6], v[7], x, c);
        m[0] = y ^ z;
        const unsigned t = add3(a, b, c, d);
        const unsigned e = y & z;
        m[1] = t ^ e;
        const unsigned f = t & e;
        m[2] = d ^ f;
        m[3] = d & f;
    }
}

// For very small maps the entire spatial input fits in one register per
// bit plane. A warp visits 32 input channels and broadcasts dy across them.
// All valid taps, including the reduced support at stride two, are known
// at compile time. One thread owns every tap of an output/input pair.
using Tile = cutlass::gemm::GemmShape<4, 32, 1>;

template <int W, int K, int S, int Levels>
__global__ void tiny(Sources src, const float* __restrict__ grad,
                     float* __restrict__ out, Conv p) {
    constexpr int width = (W + S - 1) / S;
    const int ic = blockIdx.x * Tile::kN + threadIdx.x % Tile::kN;
    const int oc = blockIdx.y * Tile::kM + threadIdx.x / Tile::kN;
    cutlass::Array<float, K*K> acc;
    acc.clear();
    #pragma unroll 1
    for (int n = 0; n < p.n; ++n) {
        const int bit = (n * p.ci + ic) * (W*W);
        unsigned m[Levels];
        count_words(src, bit / 32, m);
        #pragma unroll
        for (int l = 0; l < Levels; ++l) m[l] >>= bit % 32;
        #pragma unroll
        for (int i = 0; i < width * width; ++i) {
            float g = grad[(n * p.co + oc) * (width*width) + i];
            #pragma unroll
            for (int l = 0; l < Levels; ++l) {
                #pragma unroll
                for (int j = 0; j < K*K; ++j) {
                    const int y = (i / width) * S + j / K - K / 2;
                    const int x = (i % width) * S + j % K - K / 2;
                    if (unsigned(y) < W && unsigned(x) < W &&
                        (m[l] & (1u << (y * W + x)))) acc[j] += g;
                }
                g += g;
            }
        }
    }
    // Reorder 32 adjacent filters so the warp writes contiguous OIHW.
    if constexpr (K == 1) {
        out[oc * p.ci + ic] = acc[0];
    } else {
        __shared__ float taps[Tile::kM][Tile::kN * K*K];
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        #pragma unroll
        for (int j = 0; j < K*K; ++j) taps[warp][lane * K*K + j] = acc[j];
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < K*K; ++j) {
            const int pos = j * 32 + lane;
            out[(oc * p.ci + ic - lane) * K*K + pos] = taps[warp][pos];
        }
    }
}

using Pixels = cutlass::AlignedArray<float, 4>;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

// One block per OI pair. Four adjacent FP32 gradients share each packed
// window, and all taps reuse the gradient vector. The row mask excludes
// neighboring rows in the same word for widths 8 and 16.
template <int K, int S, int Levels>
__global__ void spatial(Sources src, const Pixels* __restrict__ grad,
                        float* __restrict__ out, Conv p) {
    const int ic = blockIdx.x, oc = blockIdx.y, tid = threadIdx.x;
    const unsigned mask = ~0u >> (32 - p.w);
    const int vectors = p.out_plane / 4;
    float sum[K*K] = {};
    for (int q = tid; q < p.n * vectors; q += blockDim.x) {
        const int n = q / vectors, pos = q % vectors;
        const int y = (pos * 4 / p.ow) * S;
        const int x = (pos * 4 % p.ow) * S;
        const Pixels g = grad[(n * p.co + oc) * vectors + pos];
        #pragma unroll
        for (int r = 0; r < K; ++r) {
            const int row = y + r - K / 2;
            if (unsigned(row) >= unsigned(p.h)) continue;
            const int bit = (n * p.ci + ic) * p.plane + row * p.w;
            unsigned m[Levels];
            count_words(src, bit / 32, m);
            #pragma unroll
            for (int l = 0; l < Levels; ++l) {
                const unsigned line = (m[l] >> (bit % 32)) & mask;
                // Insert a left padding bit without discarding column 31.
                const unsigned gates = K == 3 ? __funnelshift_r(line << 1, line >> 31, x)
                                               : line >> x;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = g[j];
                    #pragma unroll
                    for (int k = 0; k < l; ++k) v += v;
                    #pragma unroll
                    for (int s = 0; s < K; ++s)
                        if (gates & (1u << (j * S + s))) sum[r*K + s] += v;
                }
            }
        }
    }
    __shared__ float partial[4][K*K];
    #pragma unroll
    for (int t = 0; t < K*K; ++t) {
        const float v = warp_sum(sum[t]);
        if (tid % 32 == 0) partial[tid / 32][t] = v;
    }
    __syncthreads();
    if (tid < K*K) {
        float v = 0.f;
        for (int j = 0; j < blockDim.x / 32; ++j) v += partial[j][tid];
        out[(oc * p.ci + ic) * K*K + tid] = v;
    }
}

// Each exchange halves both the tap count and the remaining warp span.
// For every tap, keep the original lower + upper order at distances
// 16, 8, 4, 2 and 1. The first 32 taps share 31 shuffles.
template <int Count, int Distance = 16>
__device__ __forceinline__ float fold(float* sums, int lane) {
    if constexpr (Count == 1) {
        float total = sums[0];
        #pragma unroll
        for (int d = Distance; d; d >>= 1)
            total += __shfl_down_sync(0xffffffffu, total, d);
        return total;
    } else {
        const bool upper = (lane & Distance) != 0;
        #pragma unroll
        for (int i = 0; i < Count / 2; ++i) {
            const float a = sums[i], b = sums[i + Count / 2];
            const float peer = __shfl_xor_sync(0xffffffffu, upper ? a : b, Distance);
            sums[i] = upper ? peer + b : a + peer;
        }
        return fold<Count / 2, Distance / 2>(sums, lane);
    }
}

// For aligned 32x32 ADD keep both binary count planes in registers.
// A low bit gates dy and a carry gates dy + dy, exactly as in training_tile.
// Move the plane loop outside the tap loops, keeping the low plane first
// and ascending pixel order within each tap. The reduction tree is unchanged.
template <int I, int O, int Streams, int S>
__device__ __forceinline__ void pair_windows(
    const Sources& src, const Pixels (&g)[O], float (&sum)[I * O * 9],
    int n, int ci, int ic, int y, int x) {
    static_assert(Streams == 2 || Streams == 3);
    static_assert(S == 1 || S == 2);
    constexpr int taps = 9;
    constexpr unsigned window = (1u << (3 * S + 3)) - 1u;
    unsigned bits[2][I][3];
    unsigned live[2]{};
    #pragma unroll
    for (int i = 0; i < I; ++i) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int row = y + r - 1;
            // Keep even speculative reads in this channel. The select below
            // discards both halo rows even if the opposite edge fires.
            const int idx = (n * ci + ic + i) * 32 + (row & 31);
            const unsigned a = reinterpret_cast<const uint32_t*>(src.ptr[0])[idx];
            const unsigned b = reinterpret_cast<const uint32_t*>(src.ptr[1])[idx];
            const unsigned c = Streams == 3
                ? reinterpret_cast<const uint32_t*>(src.ptr[2])[idx] : 0u;
            // XOR and majority reduce to XOR and AND for two inputs.
            unsigned m[2];
            m[0] = add3(a, b, c, m[1]);
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const unsigned line = m[l];
                bits[l][i][r] = unsigned(row) < 32 ? __funnelshift_r(line << 1, line >> 31, x) : 0;
                live[l] |= bits[l][i][r];
            }
        }
    }
    #pragma unroll
    for (int l = 0; l < 2; ++l) {
        // Four dy pixels cover six input bits at stride one, nine at
        // stride two. One test skips the plane across all filter taps.
        if (!(live[l] & window)) continue;
        #pragma unroll
        for (int i = 0; i < I; ++i) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        if (bits[l][i][r] & (1u << (j * S + s))) {
                            #pragma unroll
                            for (int o = 0; o < O; ++o)
                                sum[(o * I + i) * taps + r * 3 + s] +=
                                    l ? g[o][j] + g[o][j] : g[o][j];
                        }
                    }
                }
            }
        }
    }
}

template <int I, int O, int taps>
__device__ __forceinline__ void store_tile(float (&sum)[I * O * taps], float* out,
                                           Conv p, int ic, int oc, int tid) {
    constexpr int size = I * O * taps;
    __shared__ float partial[4][size];
    constexpr int span = size >= 32 ? 32 : size;
    static_assert((span & (span - 1)) == 0, "warp fold needs a power of two");
    const int lane = tid % 32, warp = tid / 32;
    const float v = fold<span>(sum, lane);
    if (lane % (32 / span) == 0) partial[warp][lane / (32 / span)] = v;
    #pragma unroll
    for (int tap = span; tap < size; ++tap) {
        const float value = warp_sum(sum[tap]);
        if (!lane) partial[warp][tap] = value;
    }
    __syncthreads();
    if (tid < size) {
        const int o = tid / (I * taps);
        float v = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) v += partial[j][tid];
        out[((oc + o) * p.ci + ic) * taps + tid % (I * taps)] = v;
    }
}

// Isolate the 32x32 specialization. Passing the accumulator array to
// pair_windows inside the general template can force other shapes to use
// 144 bytes of local storage per thread with CUDA 11.7.
// Seven 128-thread CTAs target up to 72 registers per lane on SM86.
// Recheck local memory with tools/check_dw_resources.py when retuning.
template <int I, int O, int Streams, int S>
__global__ void __launch_bounds__(128, 7) pair_tile(
    Sources src, const Pixels* __restrict__ grad, float* __restrict__ out, Conv p) {
    constexpr int ow = 32 / S, vectors = ow * ow / 4, taps = 9;
    const int ic = blockIdx.x * I, oc = blockIdx.y * O;
    const int tid = threadIdx.x;
    float sum[I * O * taps] = {};
    for (int q = tid; q < p.n * vectors; q += 128) {
        const int n = q / vectors, pos = q % vectors;
        Pixels g[O];
        #pragma unroll
        for (int o = 0; o < O; ++o) g[o] = grad[(n * p.co + oc + o) * vectors + pos];
        pair_windows<I, O, Streams, S>(
            src, g, sum, n, p.ci, ic, (pos * 4 / ow) * S, (pos * 4 % ow) * S);
    }
    store_tile<I, O, taps>(sum, out, p, ic, oc, tid);
}

// Keep the original four-gradient fragment and 128-lane reduction order.
// Each block owns several neighboring filters. A column of input gates
// serves all O outputs, and a gradient fragment serves all I inputs.
template <int W, int K, int S, int I, int O, int Streams>
__global__ void training_tile(Sources src, const Pixels* __restrict__ grad,
                              float* __restrict__ out, Conv p) {
    // Resolve the number of packed sources once at dispatch. Separate
    // instantiations keep the third pointer and its loads out of dual ADD.
    static_assert(Streams == 2 || Streams == 3);
    constexpr int ow = W / S, vectors = ow * ow / 4, taps = K * K;
    constexpr unsigned window = (1u << (3 * S + K)) - 1;
    static_assert(I * O * taps <= 128, "each filter tap needs one final lane");
    const int ic = blockIdx.x * I, oc = blockIdx.y * O;
    const int tid = threadIdx.x;
    float sum[I * O * taps] = {};
    // A 1x1 projection has no halo. Expose the next vector's loads
    // only for the shortest rows, without changing the accumulation order.
    constexpr int unroll_q = W == 8 && K == 1 && S == 2 ? 2 : 1;
    #pragma unroll unroll_q
    for (int q = tid; q < p.n * vectors; q += 128) {
        const int n = q / vectors, pos = q % vectors;
        const int y = (pos * 4 / ow) * S, x = (pos * 4 % ow) * S;
        Pixels g[O];
        #pragma unroll
        for (int o = 0; o < O; ++o) g[o] = grad[(n * p.co + oc + o) * vectors + pos];
        #pragma unroll
        for (int i = 0; i < I; ++i) {
            #pragma unroll
            for (int r = 0; r < K; ++r) {
                const int row = y + r - K / 2;
                if (K != 1 && unsigned(row) >= W) continue;
                // Each row fits one unsigned load. Use its natural size to
                // avoid shifting neighboring rows out of the packed word.
                using Row = std::conditional_t<W == 32, uint32_t,
                            std::conditional_t<W == 16, uint16_t, uint8_t>>;
                const int idx = (n * p.ci + ic + i) * W + (K == 1 ? (row & (W - 1)) : row);
                const unsigned a = reinterpret_cast<const Row*>(src.ptr[0])[idx];
                const unsigned b = reinterpret_cast<const Row*>(src.ptr[1])[idx];
                const unsigned c = Streams == 3
                    ? reinterpret_cast<const Row*>(src.ptr[2])[idx] : 0u;
                unsigned m[2];
                m[0] = add3(a, b, c, m[1]);
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const unsigned line = m[l];
                    const unsigned mask = K == 3 ? __funnelshift_r(line << 1, line >> 31, x)
                                                  : line >> x;
                    // Predicate individual low bits. Only the less common
                    // carry plane benefits from skipping whole windows.
                    if (l && !(mask & window)) continue;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (int s = 0; s < K; ++s) {
                            if (mask & (1u << (j * S + s))) {
                                #pragma unroll
                                for (int o = 0; o < O; ++o)
                                    sum[(o * I + i) * taps + r * K + s] +=
                                        l ? g[o][j] + g[o][j] : g[o][j];
                            }
                        }
                    }
                }
            }
        }
    }
    store_tile<I, O, taps>(sum, out, p, ic, oc, tid);
}

// Prepare each padded 3-row window once for all filters. A pair of
// 32-bit words holds the low and carry planes, including multiplicity 3.
template <int W, int S>
__global__ void build_windows(Sources src, uint2* __restrict__ windows, int ci) {
    constexpr int ow = W / S, vectors = ow * ow / 4, width = 3 * S + 3;
    constexpr unsigned mask = (1u << width) - 1;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = index % (128 * vectors), c = index / (128 * vectors);
    const int n = q / vectors, pos = q % vectors;
    const int y = (pos * 4 / ow) * S, x = (pos * 4 % ow) * S;
    unsigned low = 0, high = 0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int row = y + r - 1;
        if (unsigned(row) >= W) continue;
        using Row = std::conditional_t<W == 8, uint8_t,
                      std::conditional_t<W == 16, uint16_t, uint32_t>>;
        const int idx = (n * ci + c) * W + row;
        const unsigned a = reinterpret_cast<const Row*>(src.ptr[0])[idx];
        const unsigned b = reinterpret_cast<const Row*>(src.ptr[1])[idx];
        const unsigned d = src.terms == 3 ? reinterpret_cast<const Row*>(src.ptr[2])[idx] : 0;
        unsigned carry;
        const unsigned bit = add3(a, b, d, carry);
        low |= (__funnelshift_r(bit << 1, bit >> 31, x) & mask) << (r * width);
        high |= (__funnelshift_r(carry << 1, carry >> 31, x) & mask) << (r * width);
    }
    windows[index] = make_uint2(low, high);
}

template <int W, int S, int I, int O>
__global__ void window_dw(const uint2* __restrict__ windows, const Pixels* __restrict__ grad,
                          float* __restrict__ out, Conv p) {
    constexpr int ow = W / S, vectors = ow * ow / 4, width = 3 * S + 3;
    const int ic = blockIdx.x * I, oc = blockIdx.y * O;
    const int tid = threadIdx.x;
    // Keep the original 128-lane fold, low before carry, then pixels 0..3.
    float sum[I * O * 9] = {};
    #pragma unroll 1
    for (int q = tid; q < 128 * vectors; q += 128) {
        Pixels g[O];
        #pragma unroll
        for (int o = 0; o < O; ++o)
            g[o] = grad[((q / vectors) * p.co + oc + o) * vectors + (q % vectors)];
        // Reuse the rounded carry contribution for every gate in the tile.
        // Doubling inside the gate duplicates adds across neighboring taps.
        Pixels twice[O];
        #pragma unroll
        for (int o = 0; o < O; ++o) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                twice[o][j] = __fadd_rn(g[o][j], g[o][j]);
        }
        #pragma unroll
        for (int i = 0; i < I; ++i) {
            const uint2 gates = windows[(ic + i) * (128 * vectors) + q];
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const unsigned bits = l ? gates.y : gates.x;
                if (l && !bits) continue;
                // Each input bit gates up to three neighboring output pixels.
                // Walk columns left to right so every tap still sees j=0..3
                // in order, with the low plane entirely before the carry.
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    #pragma unroll
                    for (int b = 0; b < width; ++b) {
                        if (bits & (1u << (r * width + b))) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int s = b - j * S;
                                if (unsigned(s) < 3) {
                                    #pragma unroll
                                    for (int o = 0; o < O; ++o)
                                        sum[(o * I + i) * 9 + 3 * r + s] +=
                                            l ? twice[o][j] : g[o][j];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    store_tile<I, O, 9>(sum, out, p, ic, oc, tid);
}

template <int W, int K, int S>
void launch_training(Sources src, const float* grad, float* out, Conv p, cudaStream_t stream) {
    // Share dy across two inputs down to 8x8 outputs. A 4x4
    // output reuses one packed mask across four filters instead.
    constexpr int inputs = K == 1 || W / S >= 8 ? 2 : 1;
    constexpr int outputs = K == 1 ? 4 : 4 / inputs;
    const dim3 grid(p.ci / inputs, p.co / outputs);
    const auto* dy = reinterpret_cast<const Pixels*>(grad);
    if constexpr (K == 3) {
        // The channel-major scratch is shared by all filter pairs. Bound
        // the allocation to the tested SEW stages (at most 16 MiB).
        if (p.n == 128 && p.ci == 2048 / W && p.co == p.ci * S) {
            constexpr int vectors = (W / S) * (W / S) / 4;
            constexpr int ni = 2, no = 2;
            auto scratch = at::empty({p.ci, 128 * vectors, 2},
                                     at::device(at::kCUDA).dtype(at::kInt));
            auto* windows = reinterpret_cast<uint2*>(scratch.data_ptr<int>());
            build_windows<W, S><<<p.ci * vectors, 128, 0, stream>>>(src, windows, p.ci);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            window_dw<W, S, ni, no><<<dim3(p.ci / ni, p.co / no), 128, 0, stream>>>(
                windows, dy, out, p);
            return;
        }
    }
    if constexpr (W == 32 && K == 3) {
        if (src.terms == 2)
            pair_tile<inputs, outputs, 2, S><<<grid, 128, 0, stream>>>(src, dy, out, p);
        else
            pair_tile<inputs, outputs, 3, S><<<grid, 128, 0, stream>>>(src, dy, out, p);
    } else if (src.terms == 2) {
        training_tile<W, K, S, inputs, outputs, 2><<<grid, 128, 0, stream>>>(src, dy, out, p);
    } else {
        training_tile<W, K, S, inputs, outputs, 3><<<grid, 128, 0, stream>>>(src, dy, out, p);
    }
}

// General grouped/dilated path. Use bounded byte reads and 64-bit addresses
// for arbitrary shapes, storage offsets, and partial final bytes.
__global__ void generic(Sources src, const float* __restrict__ grad,
                        float* __restrict__ out, Conv p, int64_t total) {
    const int lane = threadIdx.x % 32;
    for (int64_t t = int64_t(blockIdx.x) * 4 + threadIdx.x / 32; t < total;
         t += int64_t(gridDim.x) * 4) {
        const int oc = t / p.filter, tap = t % p.filter;
        const int ic = (oc / p.co_group) * p.ci_group + tap / (p.kh * p.kw);
        const int y0 = (tap / p.kw % p.kh) * p.dy - p.py;
        const int x0 = (tap % p.kw) * p.dx - p.px;
        float sum = 0.f;
        for (int64_t i = lane; i < int64_t(p.n) * p.out_plane; i += 32) {
            const int pos = i % p.out_plane;
            const int y = pos / p.ow * p.sy + y0;
            const int x = pos % p.ow * p.sx + x0;
            if (unsigned(y) >= unsigned(p.h) || unsigned(x) >= unsigned(p.w)) continue;
            const int64_t n = i / p.out_plane;
            const int64_t bit = (n * p.ci + ic) * p.plane + y * p.w + x;
            unsigned m[4];
            count_words<4, uint8_t>(src, bit / 8, m);
            float v = grad[(n * p.co + oc) * p.out_plane + pos];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                if (m[l] & (1u << (bit % 8))) sum += v;
                v += v;
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) out[t] = sum;
    }
}

template <int K, int S, int Levels>
void launch(Sources src, const float* grad, float* out, Conv p, cudaStream_t stream) {
    if constexpr (Levels == 2 && (K == 3 || S == 2)) {
        if (p.w >= 8 && p.n >= 32 && p.ci >= 32 && p.co >= 32 &&
            p.ci % 2 == 0 && p.co % 4 == 0) {
            if (p.w == 32) return launch_training<32, K, S>(src, grad, out, p, stream);
            if (p.w == 16) return launch_training<16, K, S>(src, grad, out, p, stream);
            return launch_training<8, K, S>(src, grad, out, p, stream);
        }
    }
    if (p.w <= 4) {
        const dim3 grid(p.ci / Tile::kN, p.co / Tile::kM);
        const int threads = Tile::kM * Tile::kN;
        if (p.w == 1) tiny<1, K, 1, Levels><<<grid, threads, 0, stream>>>(src, grad, out, p);
        if (p.w == 2) tiny<2, K, S, Levels><<<grid, threads, 0, stream>>>(src, grad, out, p);
        if (p.w == 4) tiny<4, K, S, Levels><<<grid, threads, 0, stream>>>(src, grad, out, p);
    } else {
        const int threads = p.n * p.out_plane <= 256 ? 32 : 128;
        spatial<K, S, Levels><<<dim3(p.ci, p.co), threads, 0, stream>>>(
            src, reinterpret_cast<const Pixels*>(grad), out, p);
    }
}

template <int Levels>
void tiled(Sources src, const float* grad, float* out, Conv p, cudaStream_t stream) {
    auto kernel = p.kh == 3
        ? (p.sy == 1 ? launch<3, 1, Levels> : launch<3, 2, Levels>)
        : (p.sy == 1 ? launch<1, 1, Levels> : launch<1, 2, Levels>);
    kernel(src, grad, out, p, stream);
}

int checked(int64_t value, int low = 1) {
    TORCH_CHECK(value >= low && value <= INT_MAX, "invalid convolution argument: ", value);
    return int(value);
}

int output_size(int input, int kernel, int stride, int padding, int dilation) {
    const int span = checked(input + 2LL * padding);
    const int effective = checked(1 + int64_t(kernel - 1) * dilation);
    TORCH_CHECK(span >= effective, "kernel exceeds padded input");
    return 1 + (span - effective) / stride;
}

}  // namespace

at::Tensor packed_terms_dw_cuda(
    std::vector<at::Tensor> data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups) {
    TORCH_CHECK(data.size() >= 2 && data.size() <= 8, "expected 2 to 8 packed terms");
    TORCH_CHECK(grad.is_cuda() && grad.layout() == at::kStrided &&
                grad.scalar_type() == at::kFloat && grad.dim() == 4,
                "expected FP32 CUDA output gradient in NCHW");
    TORCH_CHECK(shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 &&
                padding.size() == 2 && dilation.size() == 2, "invalid Conv2d geometry");
    Conv p{};
    p.n = checked(shape[0], 0);
    p.ci = checked(shape[1]);
    p.co = checked(grad.size(1));
    p.h = checked(shape[2]);
    p.w = checked(shape[3]);
    p.kh = checked(kernel[0]);
    p.kw = checked(kernel[1]);
    p.sy = checked(stride[0]);
    p.sx = checked(stride[1]);
    p.py = checked(padding[0], 0);
    p.px = checked(padding[1], 0);
    p.dy = checked(dilation[0]);
    p.dx = checked(dilation[1]);
    TORCH_CHECK(groups > 0 && p.ci % groups == 0 && p.co % groups == 0,
                "groups must divide both channel counts");
    p.ci_group = p.ci / groups;
    p.co_group = p.co / groups;
    p.oh = output_size(p.h, p.kh, p.sy, p.py, p.dy);
    p.ow = output_size(p.w, p.kw, p.sx, p.px, p.dx);
    TORCH_CHECK(grad.size(0) == p.n && grad.size(2) == p.oh && grad.size(3) == p.ow,
                "incorrect Conv2d gradient shape");
    p.plane = checked(int64_t(p.h) * p.w);
    p.out_plane = checked(int64_t(p.oh) * p.ow);
    p.filter = checked(int64_t(p.ci_group) * checked(int64_t(p.kh) * p.kw));
    TORCH_CHECK(int64_t(p.n) * p.ci <= INT64_MAX / p.plane, "input too large");
    const int64_t bits = int64_t(p.n) * p.ci * p.plane;
    const c10::cuda::CUDAGuard guard(grad.device());
    Sources src{};
    src.terms = int(data.size());
    bool aligned = true;
    for (int t = 0; t < src.terms; ++t) {
        auto& b = data[t];
        TORCH_CHECK(b.device() == grad.device() && b.layout() == at::kStrided &&
                    b.scalar_type() == at::kByte && b.dim() == 1 &&
                    b.numel() == bits / 8 + (bits % 8 != 0), "invalid packed term ", t);
        b = b.resolve_neg().contiguous();
        src.ptr[t] = b.data_ptr<uint8_t>();
        aligned &= reinterpret_cast<uintptr_t>(src.ptr[t]) % alignof(uint32_t) == 0;
    }
    auto result = at::empty({p.co, p.ci_group, p.kh, p.kw}, grad.options());
    if (!p.n) return result.zero_();
    const auto g = grad.resolve_neg().contiguous();
    const auto* dy = g.data_ptr<float>();
    auto* dw = result.data_ptr<float>();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (aligned && groups == 1 && p.kh == p.kw && (p.kh == 1 || p.kh == 3) &&
        p.sy == p.sx && p.sy <= 2 && p.dy == 1 && p.dx == 1 &&
        p.py == p.kh / 2 && p.px == p.py && p.h == p.w && p.w <= 32 &&
        (p.w & (p.w - 1)) == 0 && p.co <= 65535 &&
        bits <= INT_MAX && g.numel() <= INT_MAX && result.numel() <= INT_MAX &&
        (p.w <= 4 ? p.ci % Tile::kN == 0 && p.co % Tile::kM == 0
                  : reinterpret_cast<uintptr_t>(dy) % alignof(Pixels) == 0)) {
        (src.terms <= 3 ? tiled<2> : tiled<4>)(src, dy, dw, p, stream);
    } else {
        const int blocks = std::min<int64_t>(65535, (result.numel() + 3) / 4);
        generic<<<blocks, 128, 0, stream>>>(src, dy, dw, p, result.numel());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
