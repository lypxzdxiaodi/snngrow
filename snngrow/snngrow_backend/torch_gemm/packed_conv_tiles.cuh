// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in packed_conv_cuda.cu after the common geometry and warp helpers.
// Each packed image row fits in one aligned word. The gradient path loads
// two or four consecutive float values per lane, even on 64-bit rows.
#include "packed_conv_channels.cuh"

// Four adjacent output pixels need six horizontal gates per input row.
// The low bit represents x-1. Supply zeros at the image edges while
// preserving the high bit of the row for the last output vector.
__device__ __forceinline__ uint32_t row_window(uint32_t line, int x) {
    return __funnelshift_r(line << 1, line >> 31, x);
}

__device__ __forceinline__ uint32_t row_window(uint64_t line, int x) {
    return uint32_t(x ? line >> (x - 1) : line << 1);
}

__device__ __forceinline__ uint32_t row_window(uint16_t line, int x) {
    return (uint32_t(line) << 1) >> x;
}

// Forward reuses a weight across V pixels. Backward reuses each gradient
// across K*K filter taps. Left and right shifts insert horizontal padding,
// with no spills into adjacent packed rows or shifts by the word size.
template <int K, bool DW, typename Row, int V = sizeof(Row)>
__device__ __forceinline__ void gate_patch(
    const Row* row, int y, int x, int height, const float* src, float* acc) {
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        const int dy = r - K / 2;
        const Row line = unsigned(y + dy) < unsigned(height) ? row[dy] : 0;
        const uint32_t gates = row_window(line, x);
        #pragma unroll
        for (int s = 0; s < K; ++s) {
            const int tap = r * K + s;
            #pragma unroll
            for (int j = 0; j < V; ++j) {
                // A single predicated add per gate. All lanes load the same
                // weights or their own contiguous gradient vector beforehand.
                const float addend = src[DW ? j : tap];
                if (gates & (1u << (j + s + 1 - K / 2))) acc[DW ? tap : j] += addend;
            }
        }
    }
}

constexpr int kMaxTileChannels = 128;
constexpr int kTileHeight = kThreads / 8;

template <int K, typename Row>
__global__ void tiled_forward(const Row* __restrict__ bits,
                              const float* __restrict__ weight,
                              Pixels<sizeof(Row)>* __restrict__ out, Conv p) {
    constexpr int V = sizeof(Row);
    const int tid = threadIdx.x;
    const int n = blockIdx.z, oc = blockIdx.y;
    const int y = blockIdx.x * kTileHeight + tid / 8;
    const int x = (tid % 8) * V;
    __shared__ float filter[kMaxTileChannels * K * K];
    for (int i = tid; i < p.filter; i += kThreads)
        filter[i] = weight[oc * p.filter + i];
    __syncthreads();

    Pixels<V> sum{};
    const Row* image = bits + n * p.ci * p.h + y;
    #pragma unroll 2
    for (int c = 0; c < p.ci; ++c) {
        gate_patch<K, false>(image + c * p.h, y, x, p.h,
                             filter + c * K * K, sum.value);
    }
    out[((n * p.co + oc) * p.h + y) * 8 + tid % 8] = sum;
}

// Each block owns one OI pair. Reading a gradient once for all nine taps
// avoids separate spatial scans and needs no atomic updates or workspace.
template <int K, typename Row, int V>
__global__ void tiled_dw(const Row* __restrict__ bits,
                         const Pixels<V>* __restrict__ grad,
                         float* __restrict__ dw, Conv p) {
    constexpr int vectors = sizeof(Row) * 8 / V;
    const int tid = threadIdx.x;
    const int ic = blockIdx.x, oc = blockIdx.y;
    const int x = (tid % vectors) * V;
    float sum[K * K] = {};
    for (int y = tid / vectors; y < p.h; y += kThreads / vectors) {
        const Row* image = bits + ic * p.h + y;
        const Pixels<V>* plane = grad + (oc * p.h + y) * vectors + tid % vectors;
        #pragma unroll 2
        for (int n = 0; n < p.n; ++n) {
            const Pixels<V> g = plane[n * p.co * p.h * vectors];
            gate_patch<K, true, Row, V>(image + n * p.ci * p.h, y, x, p.h, g.value, sum);
        }
    }

    __shared__ float partial[kWarps][K * K];
    #pragma unroll
    for (int tap = 0; tap < K * K; ++tap) {
        const float reduced = warp_sum(sum[tap]);
        if (tid % 32 == 0) partial[tid / 32][tap] = reduced;
    }
    __syncthreads();
    if (tid < K * K) {
        float result = 0.f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) result += partial[w][tid];
        dw[(oc * p.ci + ic) * K * K + tid] = result;
    }
}

#include "packed_conv_large.cuh"

template <int K, typename Row>
void launch_tiled_dw(const uint8_t* data, const float* grad, float* result, Conv p) {
    constexpr int V = sizeof(Row) == 2 ? 2 : 4;
    const dim3 grid(p.ci, p.co);
    tiled_dw<K, Row, V><<<grid, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Row*>(data), reinterpret_cast<const Pixels<V>*>(grad), result, p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K, typename Row>
void launch_tiles(const uint8_t* data, const float* operand, float* result,
                  Conv p, bool backward) {
    if (backward) return launch_tiled_dw<K, Row>(data, operand, result, p);
    const auto* rows = reinterpret_cast<const Row*>(data);
    using Vector = Pixels<sizeof(Row)>;
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    constexpr int V = sizeof(Row) == 2 ? 1 : 4;
    const int spatial_blocks = p.plane / (kThreads * V);
    if (K == 3 && p.ci <= kMaxChannelInputs && p.co % kChannelBlock == 0 &&
        p.n * (p.co / kChannelBlock) * spatial_blocks >= 32) {
        // Keep at least 32 independent blocks when tiling output channels.
        const dim3 grid(spatial_blocks, p.co / kChannelBlock, p.n);
        channel_forward<Row, V><<<grid, kThreads, 0, stream>>>(
            rows, operand, reinterpret_cast<Pixels<V>*>(result), p);
    } else {
        const dim3 grid(p.h / kTileHeight, p.co, p.n);
        tiled_forward<K, Row><<<grid, kThreads, 0, stream>>>(
            rows, operand, reinterpret_cast<Vector*>(result), p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool try_tiles(const uint8_t* data, const float* operand, float* result, Conv p, bool backward) {
    // Sliced contiguous tensors can start at an unaligned storage offset.
    // Unusual geometries and large address ranges use the general kernel.
    const int grad_alignment = p.w == 16 ? alignof(Pixels<2>) : alignof(Pixels<4>);
    if ((p.w != 16 && p.w != 32 && p.w != 64) || p.ci_group != p.ci ||
        p.kh != p.kw || (p.kh != 1 && p.kh != 3) ||
        p.sy != 1 || p.sx != 1 || p.dy != 1 || p.dx != 1 ||
        p.py != p.kh / 2 || p.px != p.kw / 2 ||
        p.n > 65535 || p.co > 65535 ||
        int64_t(p.n) * p.co * p.plane > INT_MAX ||
        int64_t(p.n) * p.ci * p.h > INT_MAX ||
        int64_t(p.co) * p.filter > INT_MAX ||
        reinterpret_cast<uintptr_t>(data) % (p.w / 8) ||
        (backward && reinterpret_cast<uintptr_t>(operand) % grad_alignment))
        return false;
    if (backward && p.w == 64 && p.kh == 3 && p.h % 8 == 0) {
        launch_tiled_dw<3, uint64_t>(data, operand, result, p);
        return true;
    }
    if (!backward && p.kh == 3 && (p.w == 64 || (p.w == 32 && p.ci >= 32)) &&
        p.plane % (4 * kThreads) == 0 && p.co % kChannelBlock == 0 &&
        p.n * (p.co / kChannelBlock) * (p.plane / (4 * kThreads)) >= 32) {
        auto large = p.w == 32 ? launch_large<uint32_t> : launch_large<uint64_t>;
        large(data, operand, result, p);
        return true;
    }
    if (p.w == 64 || p.h % kTileHeight || (!backward && p.ci > kMaxTileChannels)) return false;
    auto kernel = p.w == 16
        ? (p.kh == 3 ? launch_tiles<3, uint16_t> : launch_tiles<1, uint16_t>)
        : (p.kh == 3 ? launch_tiles<3, uint32_t> : launch_tiles<1, uint32_t>);
    kernel(data, operand, result, p, backward);
    return true;
}
