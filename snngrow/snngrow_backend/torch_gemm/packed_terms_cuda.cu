// SPDX-License-Identifier: Apache-2.0
#include "packed_terms_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <cuda_runtime.h>

#include <climits>
#include <type_traits>

namespace {

constexpr int kThreads = 128;
constexpr int kMaxTerms = 8;

// Pass the pointers as launch arguments. No concatenation or device-side
// pointer table is needed, including when capturing a CUDA graph.
struct Terms {
    const uint8_t* src[kMaxTerms];
    int count, bytes, ci, co, h, w, ow, plane, out_plane, stride, filter;
};

// Count one gate, or three adjacent gates in separate 4-bit fields. Multiplying
// the three bits by (1 + 8 + 64) scatters them into bit positions 0, 4 and 8.
// Each field sums at most eight ones, so carries cannot cross between gates.
template <bool Three>
__device__ __forceinline__ unsigned gates(const Terms& p, int bit) {
    const int b = bit >> 3, shift = bit & 7;
    unsigned result = 0;
    #pragma unroll
    for (int t = 0; t < kMaxTerms; ++t) {
        if (t >= p.count) break;
        const auto* data = p.src[t];
        unsigned word = data[b];
        if (Three && shift >= 6 && b + 1 < p.bytes) word |= unsigned(data[b + 1]) << 8;
        word >>= shift;
        result += Three ? ((word & 7u) * 73u & 0x111u) : (word & 1u);
    }
    return result;
}

template <int V>
using Fragment = cutlass::AlignedArray<float, V>;

// Bound each part of the sum at compile time. Most sparse warps never enter
// the second group. Dense warps do not wait for a divergent per-lane loop,
// and even non-dyadic FP32 weights retain the previous repeated-add order.
template <int V, int Max = kMaxTerms>
__device__ __forceinline__ void add(Fragment<V>& sum, const Fragment<V>& w, unsigned count) {
    #pragma unroll
    for (int j = 0; j < V; ++j) {
        if (count) sum[j] += w[j];
        if (count > 1) sum[j] += w[j];
    }
    if (count > 2) {
        #pragma unroll
        for (unsigned i = 2; i < Max; ++i) {
            #pragma unroll
            for (int j = 0; j < V; ++j)
                if (count > i) sum[j] += w[j];
        }
    }
}

// On small feature maps a spatial tile leaves nearly all lanes idle.
// Instead, split the dot product over a warp and share every gate across
// two output channels. For 1x1 and 2x2 planes skip padded taps entirely.
template <typename Scalar, int Taps>
__global__ void channel_split(Terms p, const Scalar* __restrict__ w, float* __restrict__ out) {
    const int warp = blockIdx.x * (kThreads / 32) + threadIdx.x / 32;
    const int oc = (warp / p.out_plane) * 2;
    if (oc >= p.co) return;
    const int n = blockIdx.y, pos = warp % p.out_plane;
    const int y = (pos / p.ow) * p.stride, x = (pos % p.ow) * p.stride;
    const int lane = threadIdx.x % 32;
    Fragment<2> sum;
    sum.clear();
    for (unsigned i = lane; i < unsigned(p.ci) * Taps; i += 32) {
        const int c = i / Taps, tap = i % Taps;
        int bit = (n * p.ci + c) * p.plane;
        int f;
        if (Taps == 1) {
            bit += y * p.w + x;
            f = p.filter == p.ci ? c : c * 9 + 4;
        } else if (Taps == 4) {
            bit += tap;
            f = c * 9 + (1 - y + tap / 2) * 3 + (1 - x + tap % 2);
        } else {
            const int iy = y - 1 + tap / 3, ix = x - 1 + tap % 3;
            if (unsigned(iy) >= unsigned(p.h) || unsigned(ix) >= unsigned(p.w)) continue;
            bit += iy * p.w + ix;
            f = i;
        }
        const unsigned count = gates<false>(p, bit);
        if (!count) continue;
        Fragment<2> filter;
        filter[0] = float(w[oc * p.filter + f]);
        filter[1] = oc + 1 < p.co ? float(w[(oc + 1) * p.filter + f]) : 0.f;
        add<2>(sum, filter, count);
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) sum[j] += __shfl_down_sync(0xffffffffu, sum[j], d);
        if (lane == 0 && oc + j < p.co)
            out[(n * p.co + oc + j) * p.out_plane + pos] = sum[j];
    }
}

// The generic 8x8 output kernel splits C,R,S across a warp. Retain the
// exact same lane indices and shuffle tree, but decode a packed input row
// once for all eight output columns and reuse it across output channels.
template <int Max, int Outputs, typename Scalar>
__global__ void split_rows(Terms p, const Scalar* __restrict__ w, float* __restrict__ out) {
    constexpr int warps = kThreads / 32;
    const int warp = blockIdx.x * warps + threadIdx.x / 32;
    const int n = blockIdx.y, oc = (warp / 8) * Outputs, y = warp % 8;
    const int lane = threadIdx.x % 32;
    Fragment<Outputs> sum[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum[j].clear();
    #pragma unroll 1
    for (unsigned i = lane; i < unsigned(p.filter); i += 32) {
        const int c = i / 9, r = i % 9 / 3, s = i % 3;
        const int iy = y * 2 - 1 + r;
        if (unsigned(iy) >= 16) continue;
        const int offset = (n * p.ci + c) * 16 + iy;
        unsigned masks[Max];
        #pragma unroll
        for (int t = 0; t < Max; ++t) {
            const unsigned bits = t < p.count ?
                reinterpret_cast<const uint16_t*>(p.src[t])[offset] : 0u;
            masks[t] = (bits << 1) >> s;
        }
        Fragment<Outputs> f;
        #pragma unroll
        for (int o = 0; o < Outputs; ++o) f[o] = float(w[(oc + o) * p.filter + i]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int t = 0; t < Max; ++t) {
                #pragma unroll
                for (int o = 0; o < Outputs; ++o)
                    if (masks[t] & (1u << (2 * j))) sum[j][o] += f[o];
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < Outputs; ++o) {
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[j][o] += __shfl_down_sync(0xffffffffu, sum[j][o], d);
        }
        if (!lane) {
            Fragment<8> values;
            #pragma unroll
            for (int j = 0; j < 8; ++j) values[j] = sum[j][o];
            reinterpret_cast<Fragment<8>*>(out)[(n * p.co + oc + o) * 8 + y] = values;
        }
    }
}

// Larger maps reuse each four-channel filter fragment across 128 outputs.
// Only this tile of weights is staged, never patches of floating-point spikes.
template <typename Scalar, int K>
__global__ void spatial(Terms p, const Scalar* __restrict__ w, float* __restrict__ out,
                        int tiles) {
    constexpr int taps = K * K, step = 32 * taps;
    __shared__ Fragment<4> filter[step];
    const int oc = (blockIdx.x / tiles) * 4, n = blockIdx.y;
    const int pos = (blockIdx.x % tiles) * kThreads + threadIdx.x;
    const int y = (pos / p.ow) * p.stride, x = (pos % p.ow) * p.stride;
    Fragment<4> sum;
    sum.clear();
    for (int first = 0; first < p.filter; ) {
        const int size = min(step, p.filter - first);
        for (int i = threadIdx.x; i < size; i += kThreads) {
            Fragment<4> values;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                values[j] = oc + j < p.co ? float(w[(oc + j) * p.filter + first + i]) : 0.f;
            filter[i] = values;
        }
        __syncthreads();
        if (pos < p.out_plane) {
            int base = (n * p.ci + first / taps) * p.plane;
            for (int i = 0; i < size; i += taps, base += p.plane) {
                #pragma unroll
                for (int r = 0; r < K; ++r) {
                    const int iy = y - K / 2 + r;
                    if (unsigned(iy) >= unsigned(p.h)) continue;
                    const int bit = base + iy * p.w + max(x - K / 2, 0);
                    unsigned row = gates<K == 3>(p, bit);
                    // Exclude adjacent rows and tail bits at the two edges.
                    if (K == 3 && !x) row <<= 4;
                    if (K == 3 && x == p.w - 1) row &= 0xffu;
                    #pragma unroll
                    for (int s = 0; s < K; ++s)
                        add<4>(sum, filter[i + r * K + s], (row >> (4 * s)) & 15u);
                }
            }
        }
        __syncthreads();
        first += size;
    }
    if (pos < p.out_plane) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (oc + j < p.co) out[(n * p.co + oc + j) * p.out_plane + pos] = sum[j];
    }
}

// A pair is tied when its union equals its intersection. A triple is
// tied when its two binary count bits match (00 or 11 at every pixel).
// A warp owns four adjacent output rows. Include their halo in the
// comparison so neighbouring warps can dispatch independently.
template <int S, int Streams, int Size>
__device__ __forceinline__ unsigned classify_channels(
    const unsigned (&tile)[Streams][Size], unsigned& planes) {
    static_assert((S == 1 || S == 2) && Streams == 2);
    constexpr int chunk = S == 1 ? 32 : 16;
    constexpr int lines = S == 1 ? 34 : 33;
    static_assert(Size == chunk * lines);
    // For triples both half-warps test the same 16 channel equalities.
    // Lanes 0..15 vote on plane two, lanes 16..31 vote on plane three.
    // For pairs a single overlap ballot spans all 32 input channels.
    const int lane = threadIdx.x % 32;
    const int first = (lane % chunk) * lines + (threadIdx.x / 32) * 4 * S;
    unsigned differences = 0, active = 0, all_three = 0;
    #pragma unroll
    for (int r = 0; r < 3 * S + 3; ++r) {
        const unsigned low = tile[0][first + r], high = tile[1][first + r];
        differences |= low ^ high;
        active |= high;
        if constexpr (S == 2) all_three |= low & high;
    }
    if constexpr (S == 2) {
        if (lane >= 16) active = all_three;
    }
    planes = __ballot_sync(0xffffffffu, active != 0);
    return __ballot_sync(0xffffffffu, differences == 0);
}

// Planes stay contiguous for the native dWeight kernel. The trailer has
// eight (tied, overlap) ballots per 32-channel tile, one per four-row
// warp stripe. These include the same vertical halos as classify_channels.
__global__ void prepare_pair(const uint32_t* a, const uint32_t* b,
                             uint32_t* out, int words) {
    __shared__ unsigned tile[2][32 * 34];
    const unsigned tid = threadIdx.x;
    if (tid < 32) {
        tile[0][tid * 34] = tile[1][tid * 34] = 0;
        tile[0][tid * 34 + 33] = tile[1][tid * 34 + 33] = 0;
    }
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        const int src = blockIdx.x * 1024 + i;
        const unsigned x = a[src], y = b[src];
        const int dst = (i / 32) * 34 + 1 + i % 32;
        out[src] = tile[0][dst] = x | y;
        out[words + src] = tile[1][dst] = x & y;
    }
    __syncthreads();
    unsigned overlap;
    const unsigned tied = classify_channels<1>(tile, overlap);
    if (tid % 32 == 0) {
        auto* meta = reinterpret_cast<uint2*>(out + 2 * words);
        meta[blockIdx.x * 8 + tid / 32] = make_uint2(tied, overlap);
    }
}

// Keep the predicate and all eight FP32 accumulators in registers.
// False gates leave the accumulator bits untouched, even for signed
// zeros. Do not fold repeated terms into a single scaled weight.
__device__ __forceinline__ void add_gated8(
    float* sum, const Fragment<8>& f, unsigned mask, unsigned bit) {
    asm("{ .reg .pred p; .reg .b32 b; and.b32 b, %16, %17; setp.ne.u32 p, b, 0; "
        "@p add.rn.f32 %0, %0, %8;  @p add.rn.f32 %1, %1, %9; "
        "@p add.rn.f32 %2, %2, %10; @p add.rn.f32 %3, %3, %11; "
        "@p add.rn.f32 %4, %4, %12; @p add.rn.f32 %5, %5, %13; "
        "@p add.rn.f32 %6, %6, %14; @p add.rn.f32 %7, %7, %15; }"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]),
          "+f"(sum[4]), "+f"(sum[5]), "+f"(sum[6]), "+f"(sum[7])
        : "f"(f[0]), "f"(f[1]), "f"(f[2]), "f"(f[3]),
          "f"(f[4]), "f"(f[5]), "f"(f[6]), "f"(f[7]), "r"(mask), "r"(bit));
}

template <int Active>
__device__ __forceinline__ void add_pair_channel(
    Fragment<8> (&sum)[4], const Fragment<8>* filter,
    const unsigned (&tile)[2][32 * 34], int c, int y, int x) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        unsigned masks[Active];
        #pragma unroll
        for (int t = 0; t < Active; ++t) masks[t] = tile[t][c * 34 + y + r];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const auto f = filter[c * 9 + r * 3 + s];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned tap = 1u << (j + s);
                const unsigned bit = x ? tap << (x - 1) : tap >> 1;
                if constexpr (Active == 1) {
                    #pragma unroll
                    for (int o = 0; o < 8; ++o)
                        if (masks[0] & bit) sum[j][o] += f[o];
                } else {
                    #pragma unroll
                    for (int t = 0; t < Active; ++t) add_gated8(&sum[j][0], f, masks[t], bit);
                }
            }
        }
    }
}

// Sharing one predicate must preserve each FP32 rounding step.
template <int S, int Pixels, int Outputs, int Streams, int Size>
__device__ __forceinline__ void tied_channel(
    Fragment<Outputs> (&sum)[Pixels], const Fragment<8>* filter,
    const unsigned (&tile)[Streams][Size], int c, int y, int x) {
    constexpr int chunk = S == 1 ? 32 : 16;
    constexpr int lines = S == 1 ? 34 : 33;
    constexpr int K = 3, taps = 9, fragment = 8, packs = Outputs / fragment;
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        const unsigned bits = tile[0][c * lines + y * S + r];
        #pragma unroll
        for (int s = 0; s < K; ++s) {
            #pragma unroll
            for (int j = 0; j < Pixels; ++j) {
                const unsigned tap = 1u << (j * S + s);
                const unsigned bit = x ? tap << (x - 1) : tap >> 1;
                #pragma unroll
                for (int t = 0; t < (S == 2 ? 3 : 2); ++t) {
                    #pragma unroll
                    for (int q = 0; q < packs; ++q) {
                        const auto f = filter[(q * chunk + c) * taps + r * K + s];
                        #pragma unroll
                        for (int o = 0; o < fragment; ++o)
                            if (bits & bit) sum[j][q * fragment + o] += f[o];
                    }
                }
            }
        }
    }
}

// Each thread accumulates two pixels and sixteen filters. Keep each
// mask live across both eight-filter fragments. The innermost update
// still executes one rounded FP32 addition per active bit in tap order.
template <int Active>
__device__ __forceinline__ void add_triple_channel(
    Fragment<16> (&sum)[2], const Fragment<8>* filter,
    const unsigned (&tile)[2][16 * 33], int c, int y, int x) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        // Binary count = parity + 2 * majority. Gate two successive
        // additions with the same high bit. With no triples in the
        // stripe, parity | majority and majority suffice for two adds.
        const int i = c * 33 + 2 * y + r;
        const unsigned low = tile[0][i], high = tile[1][i];
        const unsigned first = Active == 2 ? low | high : low;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            #pragma unroll
            for (int t = 0; t < Active; ++t) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned tap = 1u << (2 * j + s);
                    const unsigned bit = x ? tap << (x - 1) : tap >> 1;
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const auto f = filter[(q * 16 + c) * 9 + r * 3 + s];
                        add_gated8(&sum[j][q * 8], f, t == 0 ? first : high, bit);
                    }
                }
            }
        }
    }
}

// Each base-3 byte holds five additive counts, low digit first. Produce
// two five-bit fields (any, both) separated by 16 bits so three entries
// can be shifted and merged in parallel into a pair of 15-bit fields.
__device__ __forceinline__ unsigned pair_entry(unsigned code) {
    unsigned fields = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        const unsigned count = code % 3;
        fields |= (unsigned(count != 0) | (unsigned(count == 2) << 16)) << k;
        code /= 3;
    }
    return fields;
}

// A 32-position input row spans seven or eight bytes of the continuous
// message. Neither image nor channel boundaries reset the digit offset.
__device__ __forceinline__ uint2 pair_row(
    const uint8_t* src, const unsigned* table, unsigned row) {
    const unsigned pos = row * 32, first = pos / 5, skip = pos % 5;
    unsigned v[8];
    #pragma unroll
    for (int i = 0; i < 7; ++i) v[i] = table[src[first + i]];
    // Only a four-digit offset reaches the eighth byte. In that case
    // the last position of this row proves the byte exists, even at EOF.
    v[7] = skip == 4 ? table[src[first + 7]] : 0;
    const unsigned a = v[0] | (v[1] << 5) | (v[2] << 10);
    const unsigned b = v[3] | (v[4] << 5) | (v[5] << 10);
    const unsigned c = v[6] | (v[7] << 5);
    const unsigned lo = (a & 0x7fffu) | ((b & 0x7fffu) << 15);
    const unsigned hi = (a >> 16) | ((b >> 16) << 15);
    return make_uint2((lo >> skip) | (c << (30 - skip)),
                      (hi >> skip) | ((c >> 16) << (30 - skip)));
}

// A CTA covers a strip of output rows and up to sixteen output channels. Load
// one packed word per source row, including the vertical halo, then
// broadcast each OIHW fragment to the output pixels in every warp.
template <typename Scalar, int Width, int Max, int S, int K, int Pixels, int Height, int Outputs,
          bool Encoded = false, bool Prepared = false>
__global__ void rows(Terms p, const Scalar* __restrict__ w, float* __restrict__ out) {
    constexpr bool wide = Width == 32 && K == 3 && Outputs >= 8;
    // The dual-stream ordered path shares one filter tile across the
    // entire plane. Four adjacent pixels per thread leave 256 threads
    // in a CTA. Each active bit contributes one FP32 addition.
    constexpr bool full = Width == 32 && Height == 32 && K == 3 && Pixels == 4;
    static_assert(!full || (S == 1 && Max == 2 && Outputs == 8));
    // At stride two, a pair of adjacent outputs can share selectors
    // across two eight-filter fragments. Keep the 16-filter variant
    // separate from the original single-pixel kernel.
    constexpr bool triple = Width == 32 && Height == 16 && Max == 3 &&
                            S == 2 && K == 3 && Pixels == 2 && Outputs == 16;
    // Long residual sums keep the bit planes separate. Smaller channel
    // chunks cap shared memory while two pixels reuse each filter fragment.
    constexpr bool many = Width >= 16 && K == 3 && (Max >= 4 || (Max == 3 && S == 1));
    constexpr int chunk = many ? (Width == 16 ? 8 : 16) : (Outputs == 16 ? 16 : 32);
    constexpr int taps = K * K, ow = Width / S;
    // Keep four dense channels together even when the sparse-tile
    // shortcut prevents automatic unrolling of the outer loop.
    constexpr int group = Outputs == 16 ? 4 : 1;
    constexpr int channel_unroll = many ? 2 : (Outputs == 16 ? 1 : (Outputs == 8 ? 4 : 2));
    // A 1x1 projection reads only the selected rows. Overlapping 3x3
    // windows consume one shared strip instead of one patch per output.
    constexpr int lines = K == 1 ? Height : (Height - 1) * S + K;
    constexpr int streams = Width == 8 ? 1 : (triple ? 2 : Max);
    constexpr int threads = Height * ow / Pixels;
    // Interleave the terms between two eight-output fragments. Sharing
    // selectors across both keeps each gated add group short enough for
    // predication, while preserving the order within every accumulator.
    constexpr int fragment = Outputs == 16 ? 8 : Outputs;
    constexpr int packs = Outputs / fragment;
    __shared__ Fragment<fragment> filter[packs * chunk * taps];
    __shared__ unsigned tile[streams][chunk * lines];
    // Only this CTA's halo-padded rows are decoded. No global intermediates.
    __shared__ unsigned pair_table[Encoded ? 256 : 1];
    if constexpr (Encoded) {
        static_assert(full && threads == 256);
        pair_table[threadIdx.x] = pair_entry(threadIdx.x);
        __syncthreads();
    }
    const int oc = blockIdx.y * Outputs, n = blockIdx.z;
    const int tid = threadIdx.x, row = blockIdx.x * Height;
    const int y = tid / (ow / Pixels), x = (tid * Pixels % ow) * S;
    Fragment<Outputs> sum[Pixels];
    #pragma unroll
    for (int j = 0; j < Pixels; ++j) sum[j].clear();
    if constexpr (full || triple) {
        // Keep a zero row at the top and, for stride one, at the bottom.
        // At stride two the final window ends on row 31.
        if (tid < chunk) {
            #pragma unroll
            for (int t = 0; t < streams; ++t) {
                tile[t][tid * lines] = 0;
                if constexpr (full) tile[t][tid * lines + lines - 1] = 0;
            }
        }
    }
    for (int base = 0; base < p.ci; base += chunk) {
        if (base) __syncthreads();
        for (int i = tid; i < chunk * taps; i += threads) {
            #pragma unroll
            for (int q = 0; q < packs; ++q) {
                Fragment<fragment> f;
                #pragma unroll
                for (int j = 0; j < fragment; ++j)
                    f[j] = float(w[(oc + q * fragment + j) * p.filter + base * taps + i]);
                filter[q * chunk * taps + i] = f;
            }
        }
        uint2 masks{};
        if constexpr (Prepared) {
            static_assert(full && !Encoded);
            const auto* meta = reinterpret_cast<const uint2*>(p.src[2]);
            masks = meta[((n * p.ci + base) / 32) * 8 + tid / 32];
        }
        bool occupied = false;
        constexpr int input_lines = (full || triple) ? Width : lines;
        for (int i = tid; i < chunk * input_lines; i += threads) {
            const int iy = K == 1 ? (row + i % lines) * S : row * S + i % lines - 1;
            const int offset = ((n * p.ci + base + i / lines) * p.h) + iy;
            if constexpr (Encoded) {
                const unsigned row_index = (n * p.ci + base) * Width + i;
                const auto masks = pair_row(p.src[0], pair_table, row_index);
                const int dst = (i / Width) * lines + 1 + i % Width;
                tile[0][dst] = masks.x;
                tile[1][dst] = masks.y;
            } else if constexpr (full || triple) {
                const int src = (n * p.ci + base) * Width + i;
                // Decode directly into shared memory for this filter tile.
                // Keep the two-plane union/intersection format for pairs.
                const unsigned left = reinterpret_cast<const uint32_t*>(p.src[0])[src];
                const unsigned right = reinterpret_cast<const uint32_t*>(p.src[1])[src];
                const unsigned either = Prepared ? left : left | right;
                const unsigned both = Prepared ? right : left & right;
                const int dst = (i / Width) * lines + 1 + i % Width;
                if constexpr (triple) {
                    const unsigned third = reinterpret_cast<const uint32_t*>(p.src[2])[src];
                    // A carry-save adder counts 32 independent triples.
                    tile[0][dst] = left ^ right ^ third;
                    tile[1][dst] = both | (either & third);
                } else {
                    tile[0][dst] = either;
                    tile[1][dst] = both;
                }
            } else if constexpr (Width != 8) {
                // Each stream remains an independent bit mask. All terms
                // reuse the same widened weights, including under autocast.
                #pragma unroll
                for (int t = 0; t < streams; ++t) {
                    unsigned bits = 0;
                    // Streams above the actual count are zero padded. Never
                    // dereference a missing input, including in graph replay.
                    if ((!many || t < p.count) && unsigned(iy) < unsigned(p.h)) {
                        if constexpr (Width == 32)
                            bits = reinterpret_cast<const uint32_t*>(p.src[t])[offset];
                        else
                            bits = reinterpret_cast<const uint16_t*>(p.src[t])[offset];
                    }
                    tile[t][i] = bits;
                    if constexpr (Outputs == 16)
                        if (i == tid && bits) occupied = true;
                }
            } else {
                // Expand a packed byte into eight 4-bit counters. Every term
                // increments its active counters, with no cross-pixel carry.
                unsigned counts = 0;
                if (unsigned(iy) < unsigned(p.h)) {
                    #pragma unroll
                    for (int t = 0; t < Max; ++t) {
                        if (t >= p.count) break;
                        unsigned v = p.src[t][offset];
                        v = (v | (v << 12)) & 0x000f000fu;
                        v = (v | (v << 6)) & 0x03030303u;
                        v = (v | (v << 3)) & 0x11111111u;
                        counts += v;
                    }
                }
                tile[0][i] = counts;
            }
        }
        if constexpr (Outputs == 16 && !triple) {
            static_assert(wide && chunk * lines >= threads);
            // Sample one group of rows per thread at the existing tile
            // barrier. The vote only controls scheduling, never the value
            // of a gate. Sparse tiles can skip both fragments at once.
            const int active = __syncthreads_count(occupied);
            if (active < 3 * threads / 4) {
                #pragma unroll 2
                for (int c = 0; c < chunk; ++c) {
                    #pragma unroll
                    for (int r = 0; r < K; ++r) {
                        const int i = c * lines + y * S + r;
                        #pragma unroll
                        for (int s = 0; s < K; ++s) {
                            #pragma unroll
                            for (int j = 0; j < Pixels; ++j) {
                                const unsigned tap = 1u << (j * S + s);
                                const unsigned bit = x ? tap << (x - 1) : tap >> 1;
                                #pragma unroll
                                for (int t = 0; t < streams; ++t) {
                                    if (!(tile[t][i] & bit)) continue;
                                    #pragma unroll
                                    for (int q = 0; q < packs; ++q) {
                                        const auto f = filter[(q * chunk + c) * taps + r * K + s];
                                        #pragma unroll
                                        for (int o = 0; o < fragment; ++o)
                                            sum[j][q * fragment + o] += f[o];
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
        } else {
            __syncthreads();
        }
        unsigned tied = 0, planes = 0;
        if constexpr (full || triple) {
            if constexpr (Prepared) {
                tied = masks.x;
                planes = masks.y;
            } else {
                tied = classify_channels<S>(tile, planes);
            }
            // All channels reach the maximum count and none are tied. Dispatch
            // once per warp, avoiding two or three tests per input channel.
            // The gates themselves remain exact for every output position.
            if (tied == 0 && planes == 0xffffffffu) {
                // Issue four independent channel loads per group for both
                // tiles. Each output still consumes taps and streams in
                // order. Keep the shorter loops for mixed or sparse tiles.
                #pragma unroll 4
                for (int c = 0; c < chunk; ++c) {
                    if constexpr (triple)
                        add_triple_channel<3>(sum, filter, tile, c, y, x);
                    else
                        add_pair_channel<2>(sum, filter, tile, c, y, x);
                }
                continue;
            }
            if constexpr (full) {
                // A tied channel without a second-plane bit is empty.
                // A differing bit proves that at least one input fired.
                const unsigned live = planes | ~tied;
                if (!live) continue;
                if (!planes) {
                    #pragma unroll 2
                    for (int c = 0; c < chunk; ++c)
                        if (live & (1u << c))
                            add_pair_channel<1>(sum, filter, tile, c, y, x);
                    continue;
                }
            }
            // Only take the all-tied loop when every channel
            // fires. Otherwise retain the empty-channel skips below.
            if (tied == 0xffffffffu && planes == 0xffffffffu) {
                // A shorter loop keeps both paths hot on mixed stripes.
                #pragma unroll 2
                for (int c = 0; c < chunk; ++c)
                    tied_channel<S>(sum, filter, tile, c, y, x);
                continue;
            }
        }
        if constexpr (triple) {
            static_assert(chunk == 16 && lines == 33 && threads == 128);
            // One ballot bit per input channel, shared by every lane.
            const unsigned live = (planes | ~tied) & 0xffffu;
            if (!(planes & 0xffffu)) {
                // All live inputs are singletons. Visit them in channel
                // order and omit the second count plane entirely.
                #pragma unroll 2
                for (int c = 0; c < chunk; ++c)
                    if (live & (1u << c))
                        add_triple_channel<1>(sum, filter, tile, c, y, x);
                continue;
            }
            #pragma unroll 2
            for (int c = 0; c < chunk; ++c) {
                if (planes & (1u << (c + 16)))
                    add_triple_channel<3>(sum, filter, tile, c, y, x);
                else if (planes & (1u << c))
                    add_triple_channel<2>(sum, filter, tile, c, y, x);
                else if (live & (1u << c))
                    add_triple_channel<1>(sum, filter, tile, c, y, x);
            }
        } else if constexpr (full) {
            #pragma unroll 2
            for (int c = 0; c < chunk; ++c) {
                if ((tied & ~planes) & (1u << c)) continue;
                if (tied & (1u << c))
                    tied_channel<S>(sum, filter, tile, c, y, x);
                else if (planes & (1u << c))
                    add_pair_channel<2>(sum, filter, tile, c, y, x);
                else
                    add_pair_channel<1>(sum, filter, tile, c, y, x);
            }
        } else {
            #pragma unroll channel_unroll
            for (int first = 0; first < chunk; first += group) {
                #pragma unroll
                for (int channel = 0; channel < group; ++channel) {
                    const int c = first + channel;
                    #pragma unroll
                    for (int r = 0; r < K; ++r) {
                        const int i = c * lines + (K == 1 ? y : y * S + r);
                        if constexpr (Width != 8) {
                            unsigned masks[streams];
                            #pragma unroll
                            for (int t = 0; t < streams; ++t) {
                                const unsigned bits = tile[t][i];
                                if constexpr (wide)
                                    masks[t] = bits;
                                else
                                    masks[t] = K == 1 ? bits >> x : (x ? bits >> (x - 1) : bits << 1);
                            }
                            #pragma unroll
                            for (int s = 0; s < K; ++s) {
                                #pragma unroll
                                for (int q = 0; q < packs; ++q) {
                                    const auto f = filter[(q * chunk + c) * taps + r * K + s];
                                    #pragma unroll
                                    for (int j = 0; j < Pixels; ++j) {
                                        // Reuse lane-local selectors across all
                                        // channels, rows and streams. Padding at
                                        // either edge gives a zero selector.
                                        const unsigned tap = 1u << (j * S + s);
                                        const unsigned bit = wide ? (x ? tap << (x - 1) : tap >> 1) : tap;
                                        #pragma unroll
                                        for (int t = 0; t < streams; ++t) {
                                            #pragma unroll
                                            for (int o = 0; o < fragment; ++o)
                                                if (masks[t] & bit) sum[j][q * fragment + o] += f[o];
                                        }
                                    }
                                }
                            }
                        } else {
                            const unsigned counts = x ? tile[0][i] >> (4 * (x - 1)) : tile[0][i] << 4;
                            #pragma unroll
                            for (int s = 0; s < 3; ++s)
                                add<4, Max>(sum[0], filter[c * 9 + r * 3 + s], (counts >> (4 * s)) & 15u);
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < Outputs; ++o) {
        Fragment<Pixels> f;
        #pragma unroll
        for (int j = 0; j < Pixels; ++j) f[j] = sum[j][o];
        const int offset = ((n * p.co + oc + o) * ow + row + y) * ow + x / S;
        reinterpret_cast<Fragment<Pixels>*>(out)[offset / Pixels] = f;
    }
}

// Small planes share a tile of OIHW filters across multiple batch/time
// samples. Keep all terms packed, including two 4x4 channels per word.
template <int W, int S, int K, int Outputs, typename Scalar>
__global__ void small_images(Terms p, const Scalar* __restrict__ w, float* __restrict__ out, int n) {
    constexpr int ow = W / S, streams = S == 1 ? 2 : 3;
    constexpr int pixels = ow == 8 ? 4 : 2;
    constexpr int vectors = ow * ow / pixels, images = kThreads / vectors;
    constexpr int chunk = 32, words = chunk * W * W / 32, taps = K * K;
    // A one-word skew avoids same-bank reads of distinct images in a warp.
    __shared__ uint32_t tile[streams][images][words + 1];
    __shared__ Fragment<Outputs> filter[chunk * taps];
    const int tid = threadIdx.x, oc = blockIdx.x * Outputs, batch = blockIdx.y * images;
    const int sample = tid / vectors, v = tid % vectors;
    const int y = v * pixels / ow * S, x = v * pixels % ow * S;
    Fragment<Outputs> sum[pixels];
    #pragma unroll
    for (int j = 0; j < pixels; ++j) sum[j].clear();
    for (int base = 0; base < p.ci; base += chunk) {
        if (base) __syncthreads();
        #pragma unroll
        for (int i = tid; i < chunk * taps; i += kThreads) {
            Fragment<Outputs> values;
            #pragma unroll
            for (int o = 0; o < Outputs; ++o)
                values[o] = float(w[(oc + o) * p.filter + base * taps + i]);
            filter[i] = values;
        }
        #pragma unroll
        for (int i = tid; i < images * words; i += kThreads) {
            const int b = i / words, index = i % words;
            #pragma unroll
            for (int t = 0; t < streams; ++t) {
                const auto* src = reinterpret_cast<const uint32_t*>(p.src[t]);
                tile[t][b][index] = batch + b < n
                    ? src[((batch + b) * p.ci + base) / chunk * words + index] : 0u;
            }
        }
        __syncthreads();
        #pragma unroll 2
        for (int c = 0; c < chunk; ++c) {
            #pragma unroll
            for (int r = 0; r < K; ++r) {
                const int iy = y - K / 2 + r;
                unsigned masks[streams];
                #pragma unroll
                for (int t = 0; t < streams; ++t) {
                    const auto* image = tile[t][sample];
                    unsigned line = 0;
                    if (unsigned(iy) < W) {
                        if constexpr (W == 16) {
                            // Two rows per packed word. Eight samples share the
                            // same 3x3 weight tile when downsampling to 8x8.
                            const unsigned pair = image[c * 8 + iy / 2];
                            line = (pair >> ((iy & 1) * 16)) & 0xffffu;
                        } else if constexpr (W == 8)
                            line = reinterpret_cast<const uint8_t*>(image)[c * 8 + iy];
                        else
                            line = (image[c / 2] >> ((c % 2) * 16 + iy * 4)) & 15u;
                    }
                    masks[t] = (line << (K / 2)) >> x;
                }
                #pragma unroll
                for (int s = 0; s < K; ++s) {
                    const auto f = filter[c * taps + r * K + s];
                    #pragma unroll
                    for (int j = 0; j < pixels; ++j) {
                        const unsigned bit = 1u << (j * S + s);
                        #pragma unroll
                        for (int t = 0; t < streams; ++t) {
                            #pragma unroll
                            for (int o = 0; o < Outputs; ++o)
                                if (masks[t] & bit) sum[j][o] += f[o];
                        }
                    }
                }
            }
        }
    }
    if (batch + sample >= n) return;
    #pragma unroll
    for (int o = 0; o < Outputs; ++o) {
        Fragment<pixels> f;
        #pragma unroll
        for (int j = 0; j < pixels; ++j) f[j] = sum[j][o];
        const int index = ((batch + sample) * p.co + oc + o) * vectors + v;
        reinterpret_cast<Fragment<pixels>*>(out)[index] = f;
    }
}

template <int W, int S, int K, int Outputs = 4, typename Scalar>
void launch_small(Terms p, const Scalar* w, float* out, int n, cudaStream_t stream) {
    constexpr int images = W / S == 8 ? 8 : 16;
    const dim3 grid(p.co / Outputs, (n - 1) / images + 1);
    small_images<W, S, K, Outputs><<<grid, kThreads, 0, stream>>>(p, w, out, n);
}

template <int Width, int Max, int S, int K, int Pixels, int Height, int Outputs = 4, typename Scalar>
void launch_rows(Terms p, const Scalar* w, float* out, int n, cudaStream_t stream) {
    constexpr int ow = Width / S;
    static_assert(ow % Height == 0 && ow % Pixels == 0, "incomplete packed tile");
    const dim3 grid(ow / Height, p.co / Outputs, n);
    rows<Scalar, Width, Max, S, K, Pixels, Height, Outputs>
        <<<grid, Height * ow / Pixels, 0, stream>>>(p, w, out);
}

template <int Width, int S, typename Scalar>
void launch_many(Terms p, const Scalar* w, float* out, int n, cudaStream_t stream) {
    constexpr int height = 16;
    static_assert(Width / S >= height);
    // Each specialization executes ordered, predicated FP32 additions.
    // Only the last two bucket sizes may have one inactive bit plane.
    if constexpr (S == 1) {
        if (p.count == 3) {
            launch_rows<Width, 3, S, 3, 2, height, 8>(p, w, out, n, stream);
            return;
        }
    }
    if (p.count == 4)
        launch_rows<Width, 4, S, 3, 2, height, 8>(p, w, out, n, stream);
    else if (p.count <= 6)
        launch_rows<Width, 6, S, 3, 2, height, 8>(p, w, out, n, stream);
    else
        launch_rows<Width, 8, S, 3, 2, height, 8>(p, w, out, n, stream);
}

template <typename Scalar>
void launch(const at::Tensor& weight, at::Tensor& result, Terms p, bool alternate) {
    const auto* w = weight.data_ptr<Scalar>();
    auto* out = result.data_ptr<float>();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int n = result.size(0);
    const bool full_tiles = p.h == p.w && p.ci % 32 == 0 && p.co % 4 == 0 && p.co / 4 <= 65535;
    uintptr_t addresses = 0;
    for (int t = 0; t < p.count; ++t) addresses |= reinterpret_cast<uintptr_t>(p.src[t]);
    const bool wide = full_tiles && (p.w == 16 || p.w == 32) && addresses % (p.w / 8) == 0;
    const bool small = full_tiles && n >= 32 && addresses % alignof(uint32_t) == 0;
    // With enough samples and filters, each gate serves eight independent
    // accumulators. The tap and term order for every output is unchanged.
    const bool eight = n >= 64 && p.co >= 128 && p.co % 8 == 0;
    // Only change tile dimensions for the original ordered kernels.
    // Each output visits C,R,S,stream in exactly the same sequence with
    // one FP32 addition per active bit. Never cross the split-K boundary.
    if (alternate && wide && n < 32 && p.w == 32 && p.co % 8 == 0 &&
        p.count == 2 && p.stride == 1 && p.filter != p.ci && (n * p.co) % 512 == 0) {
        // Two half-plane CTAs per eight filters. Use complete groups of
        // 128 CTAs here, since a partial wave can cost more than the
        // original quarter-plane tile on short batches.
        launch_rows<32, 2, 1, 3, 4, 16, 8>(p, w, out, n, stream);
    } else if (alternate && wide && n >= 32 && p.co % 8 == 0 && p.count == 2 &&
               p.stride == 1 && p.filter != p.ci) {
        if (p.w == 32) {
            // For reduced precision keep the old half-plane CTA on short
            // batches where doubling the available blocks hides latency.
            if (std::is_same_v<Scalar, float> || n * p.co >= 2048)
                launch_rows<32, 2, 1, 3, 4, 32, 8>(p, w, out, n, stream);
            else
                launch_rows<32, 2, 1, 3, 4, 16, 8>(p, w, out, n, stream);
        } else
            launch_rows<16, 2, 1, 3, 4, 16, 8>(p, w, out, n, stream);
    } else if (alternate && wide && n < 32 && p.w == 32 && p.co % 8 == 0 &&
               p.count == 3 && p.stride == 2 && p.filter != p.ci) {
        // Small stride-two batches previously decoded counters per tap.
        // Split the plane between two CTAs below 256 full-plane blocks.
        if (n * p.co < 2048)
            launch_rows<32, 3, 2, 3, 1, 8, 8>(p, w, out, n, stream);
        else
            launch_rows<32, 3, 2, 3, 2, 16, 8>(p, w, out, n, stream);
    } else if (alternate && wide && n >= 32 && p.co % 8 == 0 && p.count == 3 &&
               p.stride == 2) {
        if (p.w == 32 && p.filter == p.ci)
            launch_rows<32, 3, 2, 1, 2, 16, 8>(p, w, out, n, stream);
        else if (p.w == 16 && p.filter == p.ci)
            launch_rows<16, 3, 2, 1, 1, 8, 8>(p, w, out, n, stream);
        // A larger filter tile halves the CTA count. Keep the old
        // tile for small grids and for incomplete filter groups.
        else if (p.w == 32 && p.co % 16 == 0 && n * p.co >= 8192)
            launch_rows<32, 3, 2, 3, 2, 16, 16>(p, w, out, n, stream);
        else if (p.w == 32)
            launch_rows<32, 3, 2, 3, 2, 16, 8>(p, w, out, n, stream);
        // A CTA handles eight samples and eight filters. Keep the smaller
        // tile below 128 CTAs or without four-byte aligned input rows.
        else if (small && n * p.co >= 8192)
            launch_small<16, 2, 3, 8>(p, w, out, n, stream);
        else
            launch_rows<16, 3, 2, 3, 2, 8, 8>(p, w, out, n, stream);
    } else if (alternate && wide && n >= 32 && p.co % 8 == 0 &&
               p.count >= 3 && p.filter != p.ci) {
        if (p.w == 32 && p.stride == 1)
            launch_many<32, 1>(p, w, out, n, stream);
        else if (p.w == 32)
            launch_many<32, 2>(p, w, out, n, stream);
        else if (p.stride == 1)
            launch_many<16, 1>(p, w, out, n, stream);
        else {
            const dim3 grid((p.co / 8) * 2, n);
            if (p.count == 4)
                split_rows<4, 8><<<grid, kThreads, 0, stream>>>(p, w, out);
            else if (p.count <= 6)
                split_rows<6, 8><<<grid, kThreads, 0, stream>>>(p, w, out);
            else
                split_rows<8, 8><<<grid, kThreads, 0, stream>>>(p, w, out);
        }
    } else if (alternate && small && p.co % 8 == 0 && p.count == 2 && p.stride == 1 &&
               p.filter != p.ci && (p.w == 8 || p.w == 4)) {
        if (p.w == 8)
            launch_small<8, 1, 3, 8>(p, w, out, n, stream);
        else
            launch_small<4, 1, 3, 8>(p, w, out, n, stream);
    } else if (alternate && small && p.co % 8 == 0 && p.w == 8 && p.count == 3 &&
               p.stride == 2 && p.filter == p.ci) {
        launch_small<8, 2, 1, 8>(p, w, out, n, stream);
    } else if (wide && p.count == 2 && p.stride == 1 && p.filter != p.ci && (p.w == 32 || n >= 32)) {
        if (p.w == 16 && eight)
            launch_rows<16, 2, 1, 3, 2, 16, 8>(p, w, out, n, stream);
        else if (p.w == 16)
            launch_rows<16, 2, 1, 3, 2, 16>(p, w, out, n, stream);
        else if (n >= 64 && n <= 128 && p.co >= 64 && p.co % 16 == 0)
            launch_rows<32, 2, 1, 3, 2, 8, 16>(p, w, out, n, stream);
        else if (n >= 64 && p.co >= 64 && p.co % 8 == 0)
            launch_rows<32, 2, 1, 3, 4, 16, 8>(p, w, out, n, stream);
        else if (n >= 32)
            launch_rows<32, 2, 1, 3, 4, 16>(p, w, out, n, stream);
        else
            launch_rows<32, 2, 1, 3, 2, 8>(p, w, out, n, stream);
    } else if (wide && p.count == 3 && p.stride == 2 && n >= 32) {
        if (p.w == 32 && p.filter == p.ci)
            launch_rows<32, 3, 2, 1, 2, 16>(p, w, out, n, stream);
        else if (p.w == 32 && eight && n <= 128 && p.co % 16 == 0)
            launch_rows<32, 3, 2, 3, 1, 16, 16>(p, w, out, n, stream);
        else if (p.w == 32 && eight)
            launch_rows<32, 3, 2, 3, 2, 16, 8>(p, w, out, n, stream);
        else if (p.w == 32)
            launch_rows<32, 3, 2, 3, 2, 16>(p, w, out, n, stream);
        else if (p.filter == p.ci)
            launch_rows<16, 3, 2, 1, 1, 8>(p, w, out, n, stream);
        else if (eight)
            launch_rows<16, 3, 2, 3, 1, 8, 8>(p, w, out, n, stream);
        else
            launch_rows<16, 3, 2, 3, 1, 8>(p, w, out, n, stream);
    } else if (small && p.count == 2 && p.stride == 1 && p.filter != p.ci &&
               (p.w == 8 || p.w == 4)) {
        if (p.w == 8)
            launch_small<8, 1, 3>(p, w, out, n, stream);
        else
            launch_small<4, 1, 3>(p, w, out, n, stream);
    } else if (small && p.count == 3 && p.stride == 2 && p.w == 8) {
        if (p.filter == p.ci)
            launch_small<8, 2, 1>(p, w, out, n, stream);
        else if (eight && p.co >= 512)
            launch_small<8, 2, 3, 8>(p, w, out, n, stream);
        else
            launch_small<8, 2, 3>(p, w, out, n, stream);
    } else if (full_tiles && p.stride == 1 && p.filter != p.ci && p.w == 8 && p.count >= 4 &&
               p.ci >= 128 && n * p.co >= 1024) {
        if (p.count <= 6)
            launch_rows<8, 6, 1, 3, 1, 8>(p, w, out, n, stream);
        else
            launch_rows<8, 8, 1, 3, 1, 8>(p, w, out, n, stream);
    } else if (p.out_plane <= 64) {
        constexpr int warps = kThreads / 32;
        const int count = ((p.co - 1) / 2 + 1) * p.out_plane;
        const dim3 grid((count - 1) / warps + 1, result.size(0));
        if (p.filter == p.ci || p.plane == 1)
            channel_split<Scalar, 1><<<grid, kThreads, 0, stream>>>(p, w, out);
        else if (p.h == 2 && p.w == 2)
            channel_split<Scalar, 4><<<grid, kThreads, 0, stream>>>(p, w, out);
        else
            channel_split<Scalar, 9><<<grid, kThreads, 0, stream>>>(p, w, out);
    } else {
        const int tiles = (p.out_plane - 1) / kThreads + 1;
        const dim3 grid(tiles * ((p.co - 1) / 4 + 1), result.size(0));
        if (p.filter == p.ci)
            spatial<Scalar, 1><<<grid, kThreads, 0, stream>>>(p, w, out, tiles);
        else
            spatial<Scalar, 3><<<grid, kThreads, 0, stream>>>(p, w, out, tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

static at::Tensor ordered_impl(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    const std::vector<int64_t>& shape, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, int64_t groups, bool alternate) {
    TORCH_CHECK(data.size() >= 2 && data.size() <= kMaxTerms, "expected 2-8 packed ADD terms");
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 4 && weight.layout() == at::kStrided &&
                (weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kHalf ||
                 weight.scalar_type() == at::kBFloat16), "expected FP32, FP16 or BF16 CUDA OIHW");
    TORCH_CHECK(shape.size() == 4 && shape[0] >= 0 && shape[0] <= 65535 &&
                shape[1] == weight.size(1) && weight.size(0) > 0 && shape[1] > 0 &&
                shape[2] > 0 && shape[3] > 0 && groups == 1, "invalid packed ADD NCHW or groups");
    const auto k = weight.size(2);
    TORCH_CHECK((k == 1 || k == 3) && weight.size(3) == k &&
                stride.size() == 2 && (stride[0] == 1 || stride[0] == 2) && stride[0] == stride[1] &&
                padding.size() == 2 && padding[0] == k / 2 && padding[1] == k / 2 &&
                dilation.size() == 2 && dilation[0] == 1 && dilation[1] == 1,
                "packed ADD requires 1x1 or 3x3, same padding, stride 1/2, dilation 1");
    TORCH_CHECK(weight.numel() <= INT_MAX && shape[2] <= INT_MAX / shape[3],
                "packed ADD filter or plane too large");
    Terms p{};
    p.count = data.size();
    p.ci = shape[1]; p.co = weight.size(0);
    p.h = shape[2]; p.w = shape[3]; p.stride = stride[0];
    const int n = shape[0], oh = (p.h - 1) / p.stride + 1;
    p.ow = (p.w - 1) / p.stride + 1;
    p.plane = p.h * p.w;
    p.out_plane = oh * p.ow;
    p.filter = p.ci * k * k;
    TORCH_CHECK(int64_t(n) * p.ci <= INT_MAX / p.plane &&
                int64_t(n) * p.co <= INT_MAX / p.out_plane, "packed ADD requires 32-bit indexing");
    const int bits = n * p.ci * p.plane;
    p.bytes = bits / 8 + (bits % 8 != 0);
    for (int t = 0; t < p.count; ++t) {
        const auto& x = data[t];
        TORCH_CHECK(x.device() == weight.device() && x.layout() == at::kStrided &&
                    x.dim() == 1 && x.scalar_type() == at::kByte && x.is_contiguous() &&
                    !x.is_neg() && x.numel() == p.bytes, "expected matching flat contiguous CUDA bytes");
        p.src[t] = x.data_ptr<uint8_t>();
    }
    const c10::cuda::CUDAGuard guard(weight.device());
    auto out = at::empty({n, p.co, oh, p.ow}, weight.options().dtype(at::kFloat));
    if (!n) return out;
    const auto w = weight.resolve_neg().contiguous();
    if (w.scalar_type() == at::kFloat) launch<float>(w, out, p, alternate);
    else if (w.scalar_type() == at::kHalf) launch<at::Half>(w, out, p, alternate);
    else launch<at::BFloat16>(w, out, p, alternate);
    return out;
}

at::Tensor packed_terms_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups) {
    return ordered_impl(data, weight, shape, stride, padding, dilation, groups, false);
}

at::Tensor packed_ordered_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups) {
    return ordered_impl(data, weight, shape, stride, padding, dilation, groups, true);
}

at::Tensor prepare_add_pair_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.dim() == 1 && b.dim() == 1 &&
                a.layout() == at::kStrided && b.layout() == at::kStrided &&
                a.scalar_type() == at::kByte && b.scalar_type() == at::kByte &&
                a.numel() == b.numel() && a.numel() % 4096 == 0 && a.numel() <= INT_MAX / 8,
                "expected matching CUDA byte vectors containing whole 32x32x32 tiles");
    const c10::cuda::CUDAGuard guard(a.device());
    const int bytes = a.numel();
    auto data = at::empty({2 * bytes + bytes / 64}, a.options());
    if (!bytes) return data;
    auto aligned = [](const at::Tensor& x) {
        auto y = x.resolve_neg().contiguous();
        return reinterpret_cast<uintptr_t>(y.data_ptr<uint8_t>()) % 4 ? y.clone() : y;
    };
    const auto left = aligned(a), right = aligned(b);
    prepare_pair<<<bytes / 4096, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint32_t*>(left.data_ptr<uint8_t>()),
        reinterpret_cast<const uint32_t*>(right.data_ptr<uint8_t>()),
        reinterpret_cast<uint32_t*>(data.data_ptr<uint8_t>()), bytes / 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return data;
}

template <bool Prepared>
static at::Tensor pair_forward(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape) {
    TORCH_CHECK(weight.is_cuda() && weight.layout() == at::kStrided && weight.dim() == 4 &&
                (weight.scalar_type() == at::kFloat || weight.scalar_type() == at::kHalf ||
                 weight.scalar_type() == at::kBFloat16),
                "packed pair convolution expects FP32, FP16 or BF16 CUDA OIHW weights");
    TORCH_CHECK(shape.size() == 4 && shape[0] >= 0 && shape[0] <= 65535 &&
                shape[1] > 0 && shape[1] % 32 == 0 && shape[1] == weight.size(1) &&
                shape[2] == 32 && shape[3] == 32 && weight.size(0) > 0 &&
                weight.size(0) % 8 == 0 && weight.size(0) / 8 <= 65535 &&
                weight.size(2) == 3 && weight.size(3) == 3,
                "packed pair convolution requires NCHW 32x32, 3x3 filters, "
                "Cin divisible by 32 and Cout divisible by 8");
    TORCH_CHECK(weight.numel() <= INT_MAX && shape[0] * shape[1] <= INT_MAX / 1024 &&
                shape[0] * weight.size(0) <= INT_MAX / 1024,
                "packed pair convolution requires 32-bit indexing");
    const int n = shape[0], ci = shape[1], co = weight.size(0);
    const int positions = n * ci * 1024;
    const int plane_bytes = positions / 8;
    const int bytes = Prepared ? 2 * plane_bytes + plane_bytes / 64
                               : positions / 5 + (positions % 5 != 0);
    // PackedAddPair validates base-3 codes and tail digits on receipt.
    // Do not read device data on the host when capturing the forward pass.
    TORCH_CHECK(data.device() == weight.device() && data.layout() == at::kStrided &&
                data.dim() == 1 && data.scalar_type() == at::kByte && !data.is_neg() &&
                data.is_contiguous() && data.numel() == bytes,
                "expected a matching contiguous CUDA uint8 PackedAddPair payload");
    const c10::cuda::CUDAGuard guard(weight.device());
    auto out = at::empty({n, co, 32, 32}, weight.options().dtype(at::kFloat));
    if (!n) return out;
    const auto w = weight.resolve_neg().contiguous();
    Terms p{};
    p.src[0] = data.data_ptr<uint8_t>();
    if constexpr (Prepared) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(p.src[0]) % alignof(uint2) == 0,
                    "prepared pair needs an 8-byte aligned payload");
        p.src[1] = p.src[0] + plane_bytes;
        p.src[2] = p.src[1] + plane_bytes;
    }
    p.count = 2;
    p.bytes = bytes;
    p.ci = ci;
    p.co = co;
    p.h = p.w = p.ow = 32;
    p.stride = 1;
    p.plane = p.out_plane = 1024;
    p.filter = ci * 9;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(1, co / 8, n);
    auto run = [&](auto* ptr) {
        using Scalar = std::remove_pointer_t<decltype(ptr)>;
        rows<Scalar, 32, 2, 1, 3, 4, 32, 8, !Prepared, Prepared>
            <<<grid, 256, 0, stream>>>(p, ptr, out.data_ptr<float>());
    };
    if (w.scalar_type() == at::kFloat) run(w.data_ptr<float>());
    else if (w.scalar_type() == at::kHalf) run(w.data_ptr<at::Half>());
    else run(w.data_ptr<at::BFloat16>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


at::Tensor packed_pair_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape) {
    return pair_forward<false>(data, weight, shape);
}

at::Tensor prepared_pair_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape) {
    return pair_forward<true>(data, weight, shape);
}
