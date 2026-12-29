// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cutlass/array.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/layout/matrix.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>

namespace snngrow {
namespace active_linear {

// CUTLASS tile coordinates in logical GEMM space [M,N,K]. Each warp
// consumes one row's bit mask. All lanes in that warp visit the same
// active K in increasing order, loading adjacent output channels.
template <int Elements>
struct Tile {
    using Fragment = cutlass::AlignedArray<float, Elements>;
    using Warp = cutlass::gemm::GemmShape<1, 32 * Elements, 32>;
    using Block = cutlass::gemm::GemmShape<4, Warp::kN, Warp::kK>;
    using Layout = cutlass::layout::RowMajor;
};

template <typename Policy>
__global__ void active_rows(const uint32_t* __restrict__ masks,
                            const float* __restrict__ weights,
                            float* __restrict__ output, int m, int n, int k) {
    using Frag = typename Policy::Fragment;
    using Block = typename Policy::Block;
    const int row = blockIdx.y * Block::kM + threadIdx.x / 32;
    if (row >= m) return;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x * Block::kN + lane * Frag::kElements;
    const typename Policy::Layout layout(n);
    const int words = k / Block::kK;
    masks += int64_t(row) * words;
    Frag sum;
    sum.clear();
    // One cooperative read for up to 1024 logical spikes. Empty words cost
    // only a shuffle and a predicate. No compacted indices or weight cache.
    for (int i = 0; i < words; i += 32) {
        const uint32_t local = i + lane < words ? masks[i + lane] : 0u;
        for (int j = 0; j < min(32, words - i); ++j) {
            uint32_t bits = __shfl_sync(0xffffffffu, local, j);
            while (bits) {
                const int feature = (i + j) * Block::kK + __ffs(bits) - 1;
                const auto offset = layout({feature, first});
                const Frag v = *reinterpret_cast<const Frag*>(weights + offset);
                #pragma unroll
                for (int a = 0; a < Frag::kElements; ++a) sum[a] += v[a];
                bits &= bits - 1;
            }
        }
    }
    *reinterpret_cast<Frag*>(output + layout({row, first})) = sum;
}

template <int Elements>
void launch(const uint8_t* bits, const float* w, float* out, int m, int n, int k) {
    using Policy = Tile<Elements>;
    using Block = typename Policy::Block;
    const dim3 grid(n / Block::kN, (m + Block::kM - 1) / Block::kM);
    active_rows<Policy><<<grid, 32 * Block::kM, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint32_t*>(bits), w, out, m, n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Pick the sparse path on-device, per output tile. Each warp counts one
// input row, then either enumerates its active features or shares weights
// across rows, splitting K four ways. Both paths read [K,N] in place.
template <int Elements, bool Tail = false>
__global__ void adaptive_rows(const uint32_t* __restrict__ bits,
                              const float* __restrict__ weights,
                              float* __restrict__ output, int m, int n, int k) {
    using Shape = cutlass::gemm::GemmShape<4 * Elements, 32 * Elements, 32>;
    using Frag = typename Tile<Elements>::Fragment;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = blockIdx.y * Shape::kM;
    const int start = blockIdx.x * Shape::kN;
    const int pitch = k / Shape::kK;
    const auto* rows = bits + row * pitch;
    const int count = Tail ? min(Shape::kM, m - row) : Shape::kM;
    // Every warp must reach both barriers even on a partial tile.
    const auto* mine = rows + (warp < count ? warp * pitch : 0);
    __shared__ int totals[Shape::kM];
    int pop = 0;
    if (warp < count)
        for (int i = lane; i < pitch; i += 32) pop += __popc(mine[i]);
#if __CUDA_ARCH__ >= 800
    pop = __reduce_add_sync(0xffffffffu, pop);
#else
    #pragma unroll
    for (int d = 16; d; d >>= 1) pop += __shfl_down_sync(0xffffffffu, pop, d);
#endif
    if (!lane) totals[warp] = pop;
    __syncthreads();
    int spikes = 0, peak = 0;
    #pragma unroll
    for (int r = 0; r < Shape::kM; ++r) {
        spikes += totals[r];
        peak = max(peak, totals[r]);
    }
    // The longest running warp can dominate a mostly silent tile. Route
    // such bursts through split K even if the mean rate looks sparse.
    const int cutoff = (count * k) / (Elements == 2 ? 8 : 16);
    if (spikes <= cutoff && peak <= k / (Elements == 2 ? 4 : 8)) {
        if (warp >= count) return;
        const int col = start + lane * Elements;
        // Match the dense path's summation order so a neighbour crossing
        // the threshold cannot perturb this row's membrane voltage.
        float split[4][Elements] = {};
        for (int i = 0; i < pitch; i += 32) {
            const uint32_t local = i + lane < pitch ? mine[i + lane] : 0u;
            const unsigned occupied = __ballot_sync(0xffffffffu, local != 0);
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                unsigned remaining = occupied & (0x11111111u << part);
                while (remaining) {
                    const int j = __ffs(remaining) - 1;
                    uint32_t word = __shfl_sync(0xffffffffu, local, j);
                    while (word) {
                        const int feature = (i + j) * Shape::kK + __ffs(word) - 1;
                        const Frag v = *reinterpret_cast<const Frag*>(weights + feature * n + col);
                        #pragma unroll
                        for (int e = 0; e < Elements; ++e) split[part][e] += v[e];
                        word &= word - 1;
                    }
                    remaining &= remaining - 1;
                }
            }
        }
        Frag sum;
        #pragma unroll
        for (int e = 0; e < Elements; ++e)
            sum[e] = (split[0][e] + split[1][e]) + (split[2][e] + split[3][e]);
        *reinterpret_cast<Frag*>(output + (row + warp) * n + col) = sum;
        return;
    }
    const int x = (warp / 4) * 32 + lane;
    float sums[Shape::kM] = {};
    for (int word = warp % 4; word < pitch; word += 4) {
        uint32_t gates[Shape::kM];
        #pragma unroll
        for (int r = 0; r < Shape::kM; ++r)
            gates[r] = r < count ? rows[r * pitch + word] : 0;
        #pragma unroll 16
        for (int bit = 0; bit < 32; ++bit) {
            const float v = weights[(word * 32 + bit) * n + start + x];
            #pragma unroll
            for (int r = 0; r < Shape::kM; ++r) {
                if (gates[r] & (1u << bit)) sums[r] += v;
            }
        }
    }
    __shared__ float partial[Shape::kM][4][Shape::kN];
    #pragma unroll
    for (int r = 0; r < Shape::kM; ++r) partial[r][warp % 4][x] = sums[r];
    __syncthreads();
    #pragma unroll
    for (int r = warp % 4; r < Shape::kM; r += 4)
        if (r < count) output[(row + r) * n + start + x] =
            (partial[r][0][x] + partial[r][1][x]) + (partial[r][2][x] + partial[r][3][x]);
}

// Called only after checking tensor geometry, non-empty sizes and device.
inline bool try_launch(const at::Tensor& bytes, const at::Tensor& weight, at::Tensor& out) {
    const auto m = out.size(0), n = out.size(1), k = weight.size(1);
    if (weight.stride(0) != 1 || weight.stride(1) != n || weight.is_neg() ||
        n % 32 || k % 32 || m > 65535 * Tile<1>::Block::kM ||
        n > std::numeric_limits<int>::max() || k > std::numeric_limits<int>::max() ||
        reinterpret_cast<uintptr_t>(bytes.data_ptr<uint8_t>()) % alignof(uint32_t))
        return false;
    const auto* w = weight.data_ptr<float>();
    constexpr int64_t limit = std::numeric_limits<int>::max();
    const bool vec = n % 64 == 0 && m * n >= 131072 &&
                     reinterpret_cast<uintptr_t>(w) % alignof(Tile<2>::Fragment) == 0;
    if (k >= 256 && m * n <= limit && n * k <= limit && m * k <= limit) {
        const auto* data = reinterpret_cast<const uint32_t*>(bytes.data_ptr<uint8_t>());
        const auto stream = c10::cuda::getCurrentCUDAStream();
        if (vec) {
            auto kernel = m % 8 ? adaptive_rows<2, true> : adaptive_rows<2>;
            kernel<<<dim3(n / 64, (m + 7) / 8), 256, 0, stream>>>(
                data, w, out.data_ptr<float>(), m, n, k);
        } else {
            auto kernel = m % 4 ? adaptive_rows<1, true> : adaptive_rows<1>;
            kernel<<<dim3(n / 32, (m + 3) / 4), 128, 0, stream>>>(
                data, w, out.data_ptr<float>(), m, n, k);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return true;
    }
    auto kernel = vec ? launch<2> : launch<1>;
    kernel(bytes.data_ptr<uint8_t>(), w, out.data_ptr<float>(), m, n, k);
    return true;
}

}  // namespace active_linear
}  // namespace snngrow
