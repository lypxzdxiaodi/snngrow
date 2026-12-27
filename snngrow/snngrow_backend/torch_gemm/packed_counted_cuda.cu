// SPDX-License-Identifier: Apache-2.0
#include "packed_counted_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <cutlass/arch/memory.h>
#include <cuda_runtime.h>
#include <climits>

namespace {

struct Params {
    const uint8_t* data[8];
    const float* fp32;
    const at::Half* fp16;
    const at::BFloat16* bf16;
    int terms, n, ci, co, h, w, oh, ow, kernel, stride, filter;

    __device__ __forceinline__ float weight(int index) const {
        if (fp32) return fp32[index];
        if (fp16) return float(fp16[index]);
        return float(bf16[index]);
    }
};

template <int N>
using Fragment = cutlass::AlignedArray<float, N>;

// One packed input plane per channel. Keep neighboring 4x4 channels in
// the same word. A window fits in the low bits after shifting in padding.
template <int W, int K>
__device__ __forceinline__ unsigned window(
    const uint32_t* image, int c, int y, int x) {
    if (unsigned(y) >= W) return 0;
    unsigned row;
    if constexpr (W == 32) row = image[c * W + y];
    else if constexpr (W == 16)
        row = reinterpret_cast<const uint16_t*>(image)[c * W + y];
    else if constexpr (W == 8)
        row = reinterpret_cast<const uint8_t*>(image)[c * W + y];
    else row = (image[c / 2] >> (16 * (c % 2) + 4 * y)) & 15u;
    if constexpr (K == 1) return row >> x;
    if constexpr (W == 32) return __funnelshift_r(row << 1, row >> 31, x);
    return (row << 1) >> x;
}

// Each thread owns adjacent pixels and eight output channels. For small
// planes, share the weight tile across independent batch/time samples.
template <int W, int K, int S, bool Wide = false>
struct Shape {
    // In the wide FP32 tile each thread contracts one eight-column input
    // strip. This doubles reuse of shared filter reads and overlapping
    // window counts without changing the C,R,S reduction order.
    static_assert(!Wide || (W == 32 && K == 3));
    static constexpr int width = W / S;
    static constexpr int pixels = Wide ? 8 / S : (width == 32 ? 4 : (width == 2 ? 1 : 2));
    static constexpr int vectors = width * width / pixels;
    // On stride 2, two groups share each input tile and its counters. A group
    // contracts eight output filters over all the spatial positions.
    static constexpr int panels = Wide ? S : 1;
    static constexpr int threads = Wide ? panels * vectors : (width == 32 ? 256 : 128);
    static constexpr int images = threads / (panels * vectors);
    static constexpr bool pipelined = Wide && S == 2;
    static constexpr int chunk = pipelined ? 8 : (K == 1 || Wide ? 32 : 16);
    static constexpr int words = chunk * W * W / 32;
    static_assert(threads % vectors == 0);
};

// Stage OIHW rows and packed words as contiguous 128-bit copies. While the
// current tile consumes transposed weights and two-bit counters, CUTLASS
// can fetch the next raw tile without keeping those values in registers.
template <bool Wide, int Panels>
struct Staging {};

template <int Panels>
struct alignas(16) Staging<true, Panels> {
    float weight[8 * Panels][72];
    uint32_t words[3][256];

    template <int Threads>
    __device__ __forceinline__ void fetch(const Params& p, int base) {
        using Copy = cutlass::arch::cp_async<16>;
        #pragma unroll
        for (int i = threadIdx.x; i < 8 * Panels * 18; i += Threads) {
            const int o = i / 18, k = (i % 18) * 4;
            const int row = blockIdx.x * 8 * Panels + o;
            Copy(&weight[o][k], p.fp32 + row * p.filter + base * 9 + k);
        }
        if (threadIdx.x < 64) {
            const int i = threadIdx.x * 4;
            const int offset = (blockIdx.y * p.ci + base) * 32 + i;
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (t < p.terms)
                    Copy(&words[t][i], reinterpret_cast<const uint32_t*>(p.data[t]) + offset);
            }
        }
        cutlass::arch::cp_async_fence();
    }
};

// Each four-column output strip consumes six adjacent two-bit fields.
// Holding adjacent strips in registers lets the next kernel row reuse the
// lower strip without reloading or converting it.
template <int Pitch>
__device__ __forceinline__ cutlass::Array<float, 6> decode_strip(
        const uint32_t (&bits)[2][1][Pitch], int row, int x) {
    const unsigned left = bits[1][0][row];
    const unsigned even = __funnelshift_r(left << 2, left >> 30, x);
    const unsigned odd = bits[0][0][row] >> x;
    cutlass::Array<float, 6> counts;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        counts[j] = float(((j & 1 ? odd : even) >> (j & ~1)) & 3u);
    }
    return counts;
}

template <int W, int K, int S, bool Wide = false, int StripTerms = 0>
__global__ void __launch_bounds__(Shape<W, K, S, Wide>::threads, StripTerms ? 4 : 1)
counted(Params p, float* __restrict__ out) {
    using T = Shape<W, K, S, Wide>;
    constexpr int pixels = T::pixels, chunk = T::chunk, words = T::words;
    constexpr int taps = K * K, tile = chunk * taps;
    constexpr int channel_unroll = Wide ? 1 : (K == 1 ? 4 : 2);
    constexpr bool paired = K == 3, halo = paired && W == 32 && (S == 1 || Wide);
    static_assert(!paired || (pixels * S) % 2 == 0);
    static_assert(!halo || T::images == 1);
    // A one-word skew separates different images in a shared-memory bank.
    constexpr int pitch = halo ? chunk * (W + 2) : words + 1;
    __shared__ uint32_t bits[paired ? 2 : 3][T::images][pitch];
    __shared__ Fragment<4> filter[2 * T::panels][tile];
    __shared__ Staging<T::pipelined, T::panels> stage;
    if constexpr (T::pipelined) {
        static_assert(tile == 72 && words == 256);
        stage.template fetch<T::threads>(p, 0);
    }
    const int tid = threadIdx.x, panel = tid / T::vectors % T::panels;
    const int oc = (blockIdx.x * T::panels + panel) * 8, batch = blockIdx.y * T::images;
    const int sample = tid / (T::vectors * T::panels), v = tid % T::vectors;
    static_assert(!StripTerms || (Wide && S == 1 && pixels == 8 && (StripTerms == 2 || StripTerms == 3)));
    constexpr int rows = StripTerms ? 2 : 1, cols = pixels / rows;
    const int y = v * cols / T::width * rows * S, x = v * cols % T::width * S;
    Fragment<8> sum[pixels];
    #pragma unroll
    for (int j = 0; j < pixels; ++j) sum[j].clear();

    // Wide rows leave two zero words around each channel. Set these
    // once, before the first tile barrier, and only reload the interior.
    if constexpr (halo) {
        if (tid < chunk) {
            const int top = tid * (W + 2), bottom = top + W + 1;
            bits[0][0][top] = bits[1][0][top] = 0;
            bits[0][0][bottom] = bits[1][0][bottom] = 0;
        }
    }
    for (int base = 0; base < p.ci; base += chunk) {
        if constexpr (T::pipelined) {
            cutlass::arch::cp_async_wait<0>();
            __syncthreads();
        } else if (base) __syncthreads();
        // Direct loads stay within their own output panel. For raw
        // staging, all threads cooperate on the contiguous 2-panel tile.
        constexpr int cooperative = T::pipelined ? T::panels : 1;
        const int lane = T::pipelined || T::panels == 1 ? tid : v;
        for (int j = lane; j < tile * cooperative; j += T::threads * cooperative / T::panels) {
            const int i = T::pipelined ? j % tile : j;
            const int dst = T::pipelined ? j / tile : panel;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                Fragment<4> f;
                #pragma unroll
                for (int o = 0; o < 4; ++o) {
                    const int index = (oc + 4 * q + o) * p.filter + base * taps + i;
                    if constexpr (T::pipelined) f[o] = stage.weight[8 * dst + 4 * q + o][i];
                    else if constexpr (Wide) f[o] = p.fp32[index];
                    else f[o] = p.weight(index);
                }
                filter[2 * dst + q][i] = f;
            }
        }
        for (int i = tid; i < T::images * words; i += T::threads) {
            const int b = i / words, index = i % words;
            unsigned even = 0, odd = 0;
            #pragma unroll
            for (int t = 0; t < (StripTerms ? StripTerms : 3); ++t) {
                unsigned word = 0;
                if ((T::images == 1 || batch + b < p.n) && (t < 2 || t < p.terms)) {
                    if constexpr (T::pipelined) {
                        word = stage.words[t][index];
                    } else {
                        const auto* src = reinterpret_cast<const uint32_t*>(p.data[t]);
                        word = src[((batch + b) * p.ci + base) / chunk * words + index];
                    }
                }
                if constexpr (paired) {
                    // Shift the odd columns down before adding to retain
                    // the carry out of column 31. Each two-bit field holds
                    // an exact count shared across overlapping windows.
                    even += word & 0x55555555u;
                    odd += (word >> 1) & 0x55555555u;
                } else {
                    bits[t][b][index] = word;
                }
            }
            if constexpr (paired) {
                const int dst = halo ? index / W * (W + 2) + index % W + 1 : index;
                bits[0][b][dst] = even;
                bits[1][b][dst] = odd;
            }
        }
        // All consumers have now finished reading the raw tile.
        __syncthreads();
        if constexpr (T::pipelined) {
            if (base + chunk < p.ci) stage.template fetch<T::threads>(p, base + chunk);
        }

        if constexpr (StripTerms) {
            // Preserve C,R,S order for every accumulator. Two rows of
            // four pixels need 24 decoded values instead of 30 for 1x8.
            #pragma unroll 1
            for (int c = 0; c < chunk; ++c) {
                const int row = c * (W + 2) + y;
                auto top = decode_strip(bits, row, x);
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const auto bottom = decode_strip(bits, row + r + 1, x);
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const auto f = filter[q][c * taps + r * 3 + s];
                            #pragma unroll
                            for (int o = 0; o < 4; ++o) {
                                #pragma unroll
                                for (int j = 0; j < cols; ++j) {
                                    float& a = sum[j][q * 4 + o];
                                    float& b = sum[j + cols][q * 4 + o];
                                    a = __fmaf_rn(top[j + s], f[o], a);
                                    b = __fmaf_rn(bottom[j + s], f[o], b);
                                }
                            }
                        }
                    }
                    top = bottom;
                }
            }
            continue;
        }
        #pragma unroll channel_unroll
        for (int c = 0; c < chunk; ++c) {
            #pragma unroll
            for (int r = 0; r < K; ++r) {
                unsigned even = 0, odd = 0;
                if constexpr (halo) {
                    const int row = c * (W + 2) + y + r;
                    const unsigned left = bits[1][0][row];
                    even = __funnelshift_r(left << 2, left >> 30, x);
                    odd = bits[0][0][row] >> x;
                } else if constexpr (paired) {
                    // The x-1 tap uses the preceding pair of bits in
                    // the odd-column plane. The x tap uses even columns.
                    const int row = y + r - 1;
                    const unsigned left = window<W, 1>(bits[1][sample], c, row, 0);
                    // Retain the last odd column through the left shift.
                    even = __funnelshift_r(left << 2, left >> 30, x);
                    odd = window<W, 1>(bits[0][sample], c, row, x);
                } else {
                    // The requested window is short enough that the
                    // highest odd bit's carry is never needed.
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        const unsigned line = window<W, K>(bits[t][sample], c, y + r - K / 2, x);
                        even += line & 0x55555555u;
                        odd += line & 0xaaaaaaaau;
                    }
                }
                #pragma unroll
                for (int s = 0; s < K; ++s) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const auto f = filter[2 * panel + q][c * taps + r * K + s];
                        #pragma unroll
                        for (int j = 0; j < pixels; ++j) {
                            const int bit = j * S + s;
                            const int shift = paired ? bit & ~1 : bit;
                            const float count = float((((bit & 1) ? odd : even) >> shift) & 3u);
                            #pragma unroll
                            for (int o = 0; o < 4; ++o) {
                                float& a = sum[j][q * 4 + o];
                                a = __fmaf_rn(count, f[o], a);
                            }
                        }
                    }
                }
            }
        }
    }
    if (batch + sample >= p.n) return;
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            Fragment<cols> result;
            #pragma unroll
            for (int j = 0; j < cols; ++j) result[j] = sum[r * cols + j][o];
            const int offset = StripTerms ? (y + r) * (W / cols) + x / cols : v;
            const int i = ((batch + sample) * p.co + oc + o) * (T::vectors * rows) + offset;
            reinterpret_cast<Fragment<cols>*>(out)[i] = result;
        }
    }
}

// Four through eight packed terms need four bits per local counter. Each
// plane contains columns 4*j+i, with no carry between neighboring fields.
// Keep the bitstreams in global memory; only this thread block's current
// input tile lives in shared memory as counts.
template <int W, int S>
struct ManyTile {
    static constexpr int rows = S == 1 ? 2 : 1;
    static constexpr int width = W / S;
    static constexpr int vectors = width * width / (4 * rows);
    static constexpr int threads = W == 16 && S == 1 ? 64 : 128;
    static constexpr int panels = S == 2 ? 2 : 1;
    static constexpr int images = threads / (vectors * panels);
    static constexpr int chunk = W == 16 && S == 1 ? 8 : 16;
    static constexpr int pitch = chunk * (W + 2) + 1;
    static_assert(threads % (vectors * panels) == 0);
    static_assert(threads >= images * chunk);
};

template <int S, int Pitch>
__device__ __forceinline__ cutlass::Array<float, 3 * S + 3> decode_many(
        const unsigned (&bits)[4][Pitch], int line, int x) {
    const unsigned prev = bits[3][line];
    const unsigned col[4] = {bits[0][line], bits[1][line], bits[2][line], prev};
    cutlass::Array<float, 3 * S + 3> result;
    // x is a multiple of four. A shift by 32 at the right edge
    // must yield zero, not the first column of this row.
    result[0] = float(__funnelshift_r(prev << 4, prev >> 28, x) & 15u);
    #pragma unroll
    for (int i = 0; i < 3 * S + 2; ++i) {
        const unsigned shifted = col[i % 4] >> x;
        result[i + 1] = float((shifted >> (i & ~3)) & 15u);
    }
    return result;
}

template <int W, int S>
__global__ void __launch_bounds__(ManyTile<W, S>::threads)
many_counted(Params p, float* __restrict__ out) {
    using T = ManyTile<W, S>;
    constexpr int chunk = T::chunk, rows = T::rows, lines = chunk * W;
    __shared__ unsigned bits[T::images][4][T::pitch];
    __shared__ Fragment<4> filter[2 * T::panels][chunk * 9];
    const int tid = threadIdx.x, panel = tid / T::vectors % T::panels;
    const int oc = (blockIdx.x * T::panels + panel) * 8;
    const int first = blockIdx.y * T::images, image = tid / (T::panels * T::vectors);
    const int v = tid % T::vectors;
    const int y = v * 4 / T::width * rows, x = v * 4 % T::width;

    Fragment<8> sum[rows][4];
    #pragma unroll
    for (int j = 0; j < rows; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum[j][i].clear();
    }
    if (tid < T::images * chunk) {
        const int top = (tid % chunk) * (W + 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bits[tid / chunk][i][top] = bits[tid / chunk][i][top + W + 1] = 0;
        }
    }
    for (int base = 0; base < p.ci; base += chunk) {
        if (base) __syncthreads();
        // Stride two shares the counters across two eight-filter panels.
        // A partial panel still participates in the tile barriers.
        const int lane = tid % T::vectors + image * T::vectors;
        for (int i = lane; i < chunk * 9; i += T::threads / T::panels) {
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                Fragment<4> w;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    w[k] = oc < p.co ? p.weight((oc + q * 4 + k) * p.filter + base * 9 + i) : 0.f;
                filter[2 * panel + q][i] = w;
            }
        }
        for (int i = tid; i < T::images * lines; i += T::threads) {
            const int sample = i / lines, row = i % lines;
            unsigned fields[4] = {};
            if (first + sample < p.n) {
                const int offset = ((first + sample) * p.ci + base) * W + row;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < p.terms) {
                        const unsigned word = W == 32 ?
                            reinterpret_cast<const uint32_t*>(p.data[t])[offset] :
                            reinterpret_cast<const uint16_t*>(p.data[t])[offset];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            fields[j] += (word >> j) & 0x11111111u;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                bits[sample][j][row / W * (W + 2) + row % W + 1] = fields[j];
        }
        __syncthreads();

        #pragma unroll 1
        for (int c = 0; c < chunk; ++c) {
            const int line = c * (W + 2) + y * S;
            auto top = decode_many<S>(bits[image], line, x * S);
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const auto next = decode_many<S>(bits[image], line + r + 1, x * S);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const auto f = filter[2 * panel + q][c * 9 + r * 3 + s];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float& a = sum[0][j][4 * q + k];
                                a = __fmaf_rn(top[j * S + s], f[k], a);
                                if constexpr (rows == 2) {
                                    float& b = sum[1][j][4 * q + k];
                                    b = __fmaf_rn(next[j * S + s], f[k], b);
                                }
                            }
                        }
                    }
                }
                top = next;
            }
        }
    }
    if (first + image >= p.n || oc >= p.co) return;
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
        #pragma unroll
        for (int j = 0; j < rows; ++j) {
            Fragment<4> vout;
            #pragma unroll
            for (int i = 0; i < 4; ++i) vout[i] = sum[j][i][o];
            const int group = ((first + image) * p.co + oc + o) * T::width;
            const int index = (group + y + j) * (T::width / 4) + x / 4;
            reinterpret_cast<Fragment<4>*>(out)[index] = vout;
        }
    }
}

template <int W, int S>
void launch_many(Params p, float* out, cudaStream_t stream) {
    using T = ManyTile<W, S>;
    const dim3 grid((p.co - 1) / (8 * T::panels) + 1, (p.n - 1) / T::images + 1);
    many_counted<W, S><<<grid, T::threads, 0, stream>>>(p, out);
}

// Partial channels, byte offsets and longer residual sums retain exactly
// the same C, R, S contraction order as the tiled path.
__global__ void direct(Params p, float* __restrict__ out, int total) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int plane = p.oh * p.ow, pos = index % plane;
    const int n = index / plane / p.co, oc = index / plane % p.co;
    const int y = pos / p.ow * p.stride - p.kernel / 2;
    const int x = pos % p.ow * p.stride - p.kernel / 2;
    float sum = 0.f;
    for (int i = 0; i < p.filter; ++i) {
        const int c = i / (p.kernel * p.kernel);
        const int iy = y + i / p.kernel % p.kernel, ix = x + i % p.kernel;
        unsigned count = 0;
        if (unsigned(iy) < unsigned(p.h) && unsigned(ix) < unsigned(p.w)) {
            const int bit = ((n * p.ci + c) * p.h + iy) * p.w + ix;
            for (int t = 0; t < p.terms; ++t)
                count += (p.data[t][bit / 8] >> (bit % 8)) & 1u;
        }
        sum = __fmaf_rn(float(count), p.weight(oc * p.filter + i), sum);
    }
    out[index] = sum;
}

template <int W, int K, int S>
void launch(Params p, float* out, cudaStream_t stream) {
    if constexpr (W == 32 && K == 3) {
        uintptr_t addresses = reinterpret_cast<uintptr_t>(p.fp32);
        for (int t = 0; t < p.terms; ++t) addresses |= reinterpret_cast<uintptr_t>(p.data[t]);
        using Wide = Shape<W, K, S, true>;
        if (p.fp32 && (!Wide::pipelined || addresses % 16 == 0) && p.co % (8 * Wide::panels) == 0) {
            if constexpr (S == 1) {
                const dim3 grid(p.co / 8, p.n);
                if (p.terms == 2)
                    counted<W, K, S, true, 2><<<grid, Wide::threads, 0, stream>>>(p, out);
                else
                    counted<W, K, S, true, 3><<<grid, Wide::threads, 0, stream>>>(p, out);
                return;
            }
            counted<W, K, S, true><<<dim3(p.co / (8 * Wide::panels), p.n), Wide::threads, 0, stream>>>(p, out);
            return;
        }
    }
    using T = Shape<W, K, S>;
    const dim3 grid(p.co / 8, (p.n - 1) / T::images + 1);
    counted<W, K, S><<<grid, T::threads, 0, stream>>>(p, out);
}

template <int W>
void select_kernel(Params p, float* out, cudaStream_t stream) {
    if (p.kernel == 3) {
        if (p.stride == 1) launch<W, 3, 1>(p, out, stream);
        else launch<W, 3, 2>(p, out, stream);
    } else {
        if (p.stride == 1) launch<W, 1, 1>(p, out, stream);
        else launch<W, 1, 2>(p, out, stream);
    }
}

}  // namespace

at::Tensor packed_counted_cuda(
    std::vector<at::Tensor> data, const at::Tensor& weight,
    std::vector<int64_t> shape, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups) {
    TORCH_CHECK(data.size() >= 2 && data.size() <= 8, "expected 2-8 packed ADD terms");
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
    Params p{};
    p.terms = data.size();
    p.ci = shape[1]; p.co = weight.size(0);
    p.h = shape[2]; p.w = shape[3]; p.stride = stride[0];
    const int n = shape[0], oh = (p.h - 1) / p.stride + 1;
    p.ow = (p.w - 1) / p.stride + 1;
    const int plane = p.h * p.w, out_plane = oh * p.ow;
    p.filter = p.ci * k * k;
    TORCH_CHECK(int64_t(n) * p.ci <= INT_MAX / plane &&
                int64_t(n) * p.co <= INT_MAX / out_plane, "packed ADD requires 32-bit indexing");
    const int bits = n * p.ci * plane;
    const int bytes = bits / 8 + (bits % 8 != 0);
    bool aligned = true;
    for (int t = 0; t < p.terms; ++t) {
        const auto& x = data[t];
        TORCH_CHECK(x.device() == weight.device() && x.layout() == at::kStrided &&
                    x.dim() == 1 && x.scalar_type() == at::kByte && x.is_contiguous() &&
                    !x.is_neg() && x.numel() == bytes, "expected matching flat contiguous CUDA bytes");
        p.data[t] = x.data_ptr<uint8_t>();
        aligned &= reinterpret_cast<uintptr_t>(p.data[t]) % alignof(uint32_t) == 0;
    }
    const c10::cuda::CUDAGuard guard(weight.device());
    auto out = at::empty({n, p.co, oh, p.ow}, weight.options().dtype(at::kFloat));
    if (!n) return out;
    const auto w = weight.resolve_neg().contiguous();
    if (w.scalar_type() == at::kFloat) p.fp32 = w.data_ptr<float>();
    else if (w.scalar_type() == at::kHalf) p.fp16 = w.data_ptr<at::Half>();
    else p.bf16 = w.data_ptr<at::BFloat16>();
    p.n = n;
    p.oh = oh;
    p.kernel = k;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    float* result = out.data_ptr<float>();
    if (p.terms >= 4 && p.h == p.w && (p.w == 16 || p.w == 32) && p.kernel == 3 &&
        p.ci % 16 == 0 && p.co % 8 == 0 && aligned) {
        if (p.w == 32) {
            if (p.stride == 1) launch_many<32, 1>(p, result, stream);
            else launch_many<32, 2>(p, result, stream);
        } else {
            if (p.stride == 1) launch_many<16, 1>(p, result, stream);
            else launch_many<16, 2>(p, result, stream);
        }
    } else if (p.terms <= 3 && p.h == p.w && (p.w == 4 || p.w == 8 || p.w == 16 || p.w == 32) &&
        p.ci % 32 == 0 && p.co % 8 == 0 && aligned) {
        if (p.w == 4) select_kernel<4>(p, result, stream);
        if (p.w == 8) select_kernel<8>(p, result, stream);
        if (p.w == 16) select_kernel<16>(p, result, stream);
        if (p.w == 32) select_kernel<32>(p, result, stream);
    } else {
        const int total = out.numel();
        direct<<<(total - 1) / 128 + 1, 128, 0, stream>>>(p, result, total);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
