// SPDX-License-Identifier: Apache-2.0
// Included inside packed_tc_cuda.cu. A = dY[O, N*P*Q], B = a three-tap
// packed window [N*P*Q, I]. Only four values of B per lane enter MMA.
template <int W>
__device__ __forceinline__ unsigned dw_row(const uint8_t* p, int row, int x) {
    using Row = std::conditional_t<W == 8, uint8_t,
                std::conditional_t<W == 16, uint16_t, uint32_t>>;
    const unsigned v = reinterpret_cast<const Row*>(p)[row];
    // Left padding without losing bit 31 on 32-wide maps.
    return __funnelshift_r(v << 1, v >> 31, x);
}

template <int W, bool Single>
__device__ __forceinline__ uint2 dw_window(
        const PackedSources& src, int base, int y, int x) {
    if (unsigned(y) >= W) return make_uint2(0, 0);
    const int row = base + y;
    const unsigned a = dw_row<W>(src.ptr[0], row, x);
    if constexpr (Single) return make_uint2(a, 0);
    const unsigned b = dw_row<W>(src.ptr[1], row, x);
    const unsigned c = src.terms == 3 ? dw_row<W>(src.ptr[2], row, x) : 0;
    return make_uint2(a ^ b ^ c, (a & b) | ((a ^ b) & c));
}

// Use low 5 bits to cover all three taps for strides 1 and 2.
// Replicate once so positions t and t+S share one shift and mask.
template <class T, int S, bool Single>
__device__ __forceinline__ void dw_decode(uint2 v, unsigned (&pairs)[3]) {
    constexpr bool half = std::is_same<T, cutlass::half_t>::value;
    constexpr unsigned copy = 1u + (1u << ((Single ? 16 : 8) - S));
    const unsigned lo = (v.x & 31u) * copy, hi = (v.y & 31u) * copy;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        if constexpr (Single) {
            pairs[t] = ((lo >> t) & 0x10001u) * (half ? 0x3c00u : 0x3f80u);
        } else {
            const unsigned count = ((lo >> t) & 0x101u) | (((hi >> t) & 0x101u) << 1);
            pairs[t] = __byte_perm(half ? 0x3c000000u : 0x3f800000u,
                                   half ? 0x42004000u : 0x40404000u,
                                   0x1010u + 0x22u * count);
        }
    }
}

// Two pixels per aligned word, one bit per channel. Adjacent pairs
// overlap in the center tap, including on the padded left and right.
template <class T>
__device__ __forceinline__ void dw_channel_pair(
        const unsigned* p, int bit, unsigned (&pairs)[3]) {
    constexpr unsigned one = std::is_same<T, cutlass::half_t>::value ? 0x3c00u : 0x3f80u;
    const unsigned a = (p[0] >> bit) & 0x10001u;
    const unsigned b = (p[1] >> bit) & 0x10001u;
    pairs[0] = a * one;
    pairs[1] = ((a >> 16) | (b << 16)) * one;
    pairs[2] = b * one;
}

// A pair of bitplanes encodes the count in each physical pixel.
template <class T>
__device__ __forceinline__ void dw_count_pair(
        const unsigned* p, int bit, unsigned (&pairs)[3]) {
    constexpr bool half = std::is_same<T, cutlass::half_t>::value;
    unsigned selectors[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = p[i] >> bit;
        const unsigned count = (word & 1u) | ((word >> 15) & 2u);
        selectors[i] = 0x10u + 0x22u * count;
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        pairs[i] = __byte_perm(half ? 0x3c000000u : 0x3f800000u,
                               half ? 0x42004000u : 0x40404000u,
                               selectors[i] | (selectors[i + 1] << 8));
}

// Both layouts preserve the original split-K partition and the order
// of the four-warp FP32 reduction.
template <class T, int W, int S, int G, bool Single, bool Channel>
__global__ void packed_dw_mma(PackedSources src, const T* __restrict__ dy,
                              float* __restrict__ dst, int batch, int ci, int co) {
    using Op = SpikeMma<T>;
    constexpr int side = W / S, plane = side * side;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Spatial streams amortize decoding over two output fragments.
    // In channel order one word covers two 8-channel input fragments:
    // reuse one dY fragment and the same four loads for both.
    constexpr int m = Channel ? 1 : G, ntiles = Channel ? G : 1;
    const int ic = blockIdx.x * (8 * ntiles), oc = blockIdx.y * (16 * m);
    const int row = blockIdx.z % 3, split = blockIdx.z / 3;
    const int splits = gridDim.z / 3;
    typename Op::FragmentC sum[G][3];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (int t = 0; t < 3; ++t) sum[g][t].clear();
    }

    // All supported spatial sizes are multiples of 16 pixels, so each
    // warp's K slice stays inside one image.
    for (int k = split * 4 + warp; k < batch * (plane / 16); k += 4 * splits) {
        const int n = k / (plane / 16);
        const int pos = (k * 16) % plane + (lane & 3) * 2;
        const int out = ((n * co + oc + lane / 4) * plane + pos) / 2;
        const auto* words = reinterpret_cast<const uint32_t*>(dy);
        typename Op::FragmentA a[m];
        #pragma unroll
        for (int g = 0; g < m; ++g) {
            auto* av = reinterpret_cast<uint32_t*>(&a[g]);
            const int p = out + g * 8 * plane;
            av[0] = words[p];
            av[1] = words[p + 4 * plane];
            av[2] = words[p + 4];
            av[3] = words[p + 4 * plane + 4];
        }

        unsigned first[ntiles][3], next[ntiles][3];
        if constexpr (Channel) {
            static_assert(S == 1, "native channels require unit stride");
            constexpr int pitch = W + 2;
            const int offset = ((n * (ci / 16) + ic / 16) * pitch + pos / W + row)
                               * pitch + pos % W;
            const auto* p = reinterpret_cast<const unsigned*>(src.ptr[0]) + offset / (Single ? 2 : 1);
            #pragma unroll
            for (int j = 0; j < ntiles; ++j) {
                const int bit = j * 8 + lane / 4;
                if constexpr (Single) {
                    dw_channel_pair<T>(p, bit, first[j]);
                    dw_channel_pair<T>(p + (W == 8 ? pitch / 2 : 4), bit, next[j]);
                } else {
                    dw_count_pair<T>(p, bit, first[j]);
                    dw_count_pair<T>(p + (W == 8 ? pitch : 8), bit, next[j]);
                }
            }
        } else {
            const int base = (n * ci + ic + lane / 4) * W;
            const int y = (pos / side) * S + row - 1;
            const int x = (pos % side) * S;
            const uint2 v = dw_window<W, Single>(src, base, y, x);
            uint2 u;
            if constexpr (side >= 16)
                u = make_uint2(v.x >> (8 * S), v.y >> (8 * S));
            else
                u = dw_window<W, Single>(src, base, y + 8 / side * S, x);
            dw_decode<T, S, Single>(v, first[0]);
            dw_decode<T, S, Single>(u, next[0]);
        }

        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                typename Op::FragmentB b;
                auto* bv = reinterpret_cast<uint32_t*>(&b);
                bv[0] = first[Channel ? g : 0][t];
                bv[1] = next[Channel ? g : 0][t];
                Op{}(sum[g][t], a[Channel ? 0 : g], b, sum[g][t]);
            }
        }
    }

    // All warps finish reading the first tile before any warp writes again.
    __shared__ float partial[4][3][128];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g) __syncthreads();
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                partial[warp][t][j * 32 + lane] = sum[g][t][j];
        }
        __syncthreads();
        const int o = oc + (Channel ? 0 : g * 16) + lane / 4 + (warp / 2) * 8;
        const int i = ic + (Channel ? g * 8 : 0) + (lane & 3) * 2 + (warp & 1);
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            float total = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) total += partial[w][t][tid];
            dst[((split * co + o) * ci + i) * 9 + row * 3 + t] = total;
        }
    }
}

__global__ void dw_merge_splits(const float* __restrict__ src,
                                float* __restrict__ dst, int size, int splits) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= size) return;
    float x = src[i];
    for (int s = 1; s < splits; ++s) x += src[s * size + i];
    dst[i] = x;
}

template <class T, int W, int S, bool Channel = false>
void launch_dw(PackedSources src, const T* dy, float* dw,
               int batch, int ci, int co, cudaStream_t stream) {
    // Small channel counts leave too few CTAs. Partition only K, then
    // fold FP32 weight tiles in a fixed order without atomic updates.
    const int size = co * ci * 9;
    const int blocks = (co / 16) * (ci / 8) * 3;
    int splits = 1;
    while (splits < 16 && blocks * splits < 1024 &&
           batch * ((W / S) * (W / S)) >= 256 * splits)
        splits *= 2;
    at::Tensor scratch;
    if (splits > 1)
        scratch = at::empty({splits, size}, at::device(at::kCUDA).dtype(at::kFloat));
    constexpr int groups = 2;
    const dim3 grid(ci / (Channel ? 16 : 8), co / (Channel ? 16 : 32), splits * 3);
    auto* dst = splits == 1 ? dw : scratch.data_ptr<float>();
    if constexpr (Channel) {
        if (src.terms == 1)
            packed_dw_mma<T, W, S, groups, true, true><<<grid, 128, 0, stream>>>(
                src, dy, dst, batch, ci, co);
        else
            packed_dw_mma<T, W, S, groups, false, true><<<grid, 128, 0, stream>>>(
                src, dy, dst, batch, ci, co);
    } else if (src.terms == 1) {
        packed_dw_mma<T, W, S, groups, true, false><<<grid, 128, 0, stream>>>(
            src, dy, dst, batch, ci, co);
    } else {
        packed_dw_mma<T, W, S, groups, false, false><<<grid, 128, 0, stream>>>(
            src, dy, dst, batch, ci, co);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        dw_merge_splits<<<(size + 255) / 256, 256, 0, stream>>>(
            scratch.data_ptr<float>(), dw, size, splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
