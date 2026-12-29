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

template <int W>
__device__ __forceinline__ uint2 dw_window(
        const PackedSources& src, int base, int y, int x) {
    if (unsigned(y) >= W) return make_uint2(0, 0);
    const int row = base + y;
    const unsigned a = dw_row<W>(src.ptr[0], row, x);
    if (src.terms == 1) return make_uint2(a, 0);
    const unsigned b = dw_row<W>(src.ptr[1], row, x);
    const unsigned c = src.terms == 3 ? dw_row<W>(src.ptr[2], row, x) : 0;
    return make_uint2(a ^ b ^ c, (a & b) | ((a ^ b) & c));
}

// Select two exact 16-bit values from the bit patterns of {0,1,2,3}.
// Multiplication by 0x22 puts each count into two byte selectors.
template <class T, int S>
__device__ __forceinline__ unsigned dw_pair(uint2 v, int tap) {
    constexpr bool half = std::is_same<T, cutlass::half_t>::value;
    const unsigned lo = v.x >> tap, hi = v.y >> tap;
    const unsigned first = (lo & 1u) | ((hi & 1u) << 1);
    const unsigned next = ((lo >> S) & 1u) | (((hi >> S) & 1u) << 1);
    const unsigned sel = 0x1010u + 0x22u * (first | (next << 8));
    return __byte_perm(half ? 0x3c000000u : 0x3f800000u,
                       half ? 0x42004000u : 0x40404000u, sel);
}

// Amortize row loads and count decoding over two output fragments.
// The K partition and the four-warp reduction stay identical to the
// 16-output kernel, including the order of FP32 additions.
template <class T, int W, int S, int G>
__global__ void packed_dw_mma(PackedSources src, const T* __restrict__ dy,
                              float* __restrict__ dst, int batch, int ci, int co) {
    using Op = SpikeMma<T>;
    constexpr int side = W / S, plane = side * side;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ic = blockIdx.x * 8, oc = blockIdx.y * (16 * G);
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
        typename Op::FragmentA a[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            auto* av = reinterpret_cast<uint32_t*>(&a[g]);
            const int p = out + g * 8 * plane;
            av[0] = words[p];
            av[1] = words[p + 4 * plane];
            av[2] = words[p + 4];
            av[3] = words[p + 4 * plane + 4];
        }

        const int base = (n * ci + ic + lane / 4) * W;
        const int y = (pos / side) * S + row - 1;
        const int x = (pos % side) * S;
        const uint2 v = dw_window<W>(src, base, y, x);
        uint2 u;
        if constexpr (side >= 16)
            u = make_uint2(v.x >> (8 * S), v.y >> (8 * S));
        else
            u = dw_window<W>(src, base, y + 8 / side * S, x);

        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            typename Op::FragmentB b;
            auto* bv = reinterpret_cast<uint32_t*>(&b);
            bv[0] = dw_pair<T, S>(v, t);
            bv[1] = dw_pair<T, S>(u, t);
            #pragma unroll
            for (int g = 0; g < G; ++g)
                Op{}(sum[g][t], a[g], b, sum[g][t]);
        }
    }

    __shared__ float partial[G][4][3][128];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                partial[g][warp][t][j * 32 + lane] = sum[g][t][j];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int o = oc + g * 16 + lane / 4 + (warp / 2) * 8;
        const int i = ic + (lane & 3) * 2 + (warp & 1);
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            float total = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) total += partial[g][w][t][tid];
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

template <class T, int W, int S>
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
    const dim3 grid(ci / 8, co / (16 * groups), splits * 3);
    packed_dw_mma<T, W, S, groups><<<grid, 128, 0, stream>>>(
        src, dy, splits == 1 ? dw : scratch.data_ptr<float>(), batch, ci, co);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        dw_merge_splits<<<(size + 255) / 256, 256, 0, stream>>>(
            scratch.data_ptr<float>(), dw, size, splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
