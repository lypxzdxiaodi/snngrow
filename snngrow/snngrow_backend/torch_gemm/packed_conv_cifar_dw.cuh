// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included after packed_conv_tiles.cuh. Keep the accumulation order of
// tiled_dw (16/32), strip_dw (8) and conv_dw (stride two or width 4).
// The only real-valued operand read by these kernels is the output gradient.
namespace cifar_dw {

template <int W>
using Row = std::conditional_t<W == 32, uint32_t,
            std::conditional_t<W == 16, uint16_t, uint8_t>>;

// In a warp reduction the upper partner lanes normally become idle. Give
// them the second half of the taps instead. A pair of lanes exchanges one
// value per tap pair, and each keeps the sum for its own tap. The sequence
// of additions for a given tap still pairs lanes 16, 8, 4, 2, 1 apart.
template <int Span, int Delta = Span>
__device__ __forceinline__ float fold(float* acc, int lane) {
    const bool upper = (lane & Delta) != 0;
    #pragma unroll
    for (int j = 0; j < Span; ++j) {
        const float a = acc[j], b = acc[j + Span];
        const float send = upper ? a : b;
        const float peer = __shfl_xor_sync(0xffffffffu, send, Delta);
        acc[j] = (upper ? b : a) + peer;
    }
    if constexpr (Span > 1) return fold<Span / 2, Delta / 2>(acc, lane);
    else return acc[0];
}

// Distribute the 36 coefficients among 32 lanes. Only the last four
// need a second reduction within each eight-lane partition.
__device__ __forceinline__ void fold36(float* acc, float* partial, int lane) {
    partial[lane] = fold<16>(acc, lane);
    float last = fold<2, 16>(acc + 32, lane);
    #pragma unroll
    for (int d = 4; d; d >>= 1) last += __shfl_down_sync(0xffffffffu, last, d, 8);
    if (lane % 8 == 0) partial[32 + lane / 8] = last;
}

// Each bit gates up to three neighboring horizontal taps on two filters.
// Group the additions under a single predicate. Visit bits from left to
// right so each individual tap still consumes dY in increasing x order.
// A closed gate must skip the add itself, including for non-finite dY.
template <int Bit, int V>
__device__ __forceinline__ void add_window(float* a, float* b, const Pixels<V> (&g)[2],
                                           unsigned gates) {
    constexpr int first = Bit < V ? 0 : Bit - V + 1;
    constexpr int last = Bit < 2 ? Bit : 2;
    constexpr int j = Bit - first;
    constexpr unsigned mask = 1u << Bit;
    a += first;
    b += first;
    if constexpr (last == first) {
        asm("{ .reg .pred p; .reg .b32 bits; and.b32 bits, %4, %5; setp.ne.u32 p, bits, 0; "
            "@p add.rn.f32 %0, %0, %2; @p add.rn.f32 %1, %1, %3; }"
            : "+f"(a[0]), "+f"(b[0])
            : "f"(g[0].value[j]), "f"(g[1].value[j]), "r"(gates), "r"(mask));
    } else if constexpr (last == first + 1) {
        asm("{ .reg .pred p; .reg .b32 bits; and.b32 bits, %8, %9; setp.ne.u32 p, bits, 0; "
            "@p add.rn.f32 %0, %0, %4; @p add.rn.f32 %1, %1, %5; "
            "@p add.rn.f32 %2, %2, %6; @p add.rn.f32 %3, %3, %7; }"
            : "+f"(a[0]), "+f"(a[1]), "+f"(b[0]), "+f"(b[1])
            : "f"(g[0].value[j]), "f"(g[0].value[j-1]),
              "f"(g[1].value[j]), "f"(g[1].value[j-1]), "r"(gates), "r"(mask));
    } else {
        asm("{ .reg .pred p; .reg .b32 bits; and.b32 bits, %12, %13; setp.ne.u32 p, bits, 0; "
            "@p add.rn.f32 %0, %0, %6;  @p add.rn.f32 %1, %1, %7; "
            "@p add.rn.f32 %2, %2, %8;  @p add.rn.f32 %3, %3, %9; "
            "@p add.rn.f32 %4, %4, %10; @p add.rn.f32 %5, %5, %11; }"
            : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(b[0]), "+f"(b[1]), "+f"(b[2])
            : "f"(g[0].value[j]), "f"(g[0].value[j-1]), "f"(g[0].value[j-2]),
              "f"(g[1].value[j]), "f"(g[1].value[j-1]), "f"(g[1].value[j-2]),
              "r"(gates), "r"(mask));
    }
}

// All images in a lane have the same spatial offset. Keep two adjacent
// input and two output channels live so each filter bit and its dY vector
// are consumed twice. Use the original spatial partition and warp order.
template <int W>
__global__ void same(const Row<W>* __restrict__ data,
                     const Pixels<W / 8>* __restrict__ grad, float* __restrict__ dw, Conv p) {
    constexpr int V = W / 8;
    const int tid = threadIdx.x;
    const int ic = 2 * blockIdx.x, oc = 2 * blockIdx.y;
    const int x = tid % 8 * V;
    float sums[36] = {};
    for (int y = tid / 8; y < W; y += kThreads / 8) {
        #pragma unroll 1
        for (int n = 0; n < p.n; ++n) {
            const int v = ((n * p.co + oc) * W + y) * 8 + tid % 8;
            const Pixels<V> g[2] = {grad[v], grad[v + W * 8]};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Row<W>* row = data + (n * p.ci + ic + i) * W + y;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const Row<W> line = unsigned(y + r - 1) < W ? row[r - 1] : 0;
                    const unsigned gates = row_window(line, x);
                    float* a = sums + 9 * i + 3 * r;
                    float* b = a + 18;
                    add_window<0, V>(a, b, g, gates);
                    add_window<1, V>(a, b, g, gates);
                    add_window<2, V>(a, b, g, gates);
                    add_window<3, V>(a, b, g, gates);
                    if constexpr (V == 4) {
                        add_window<4, V>(a, b, g, gates);
                        add_window<5, V>(a, b, g, gates);
                    }
                }
            }
        }
    }
    __shared__ float partial[kWarps][36];
    fold36(sums, partial[tid / 32], tid % 32);
    __syncthreads();
    if (tid < 36) {
        float total = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) total += partial[w][tid];
        dw[((oc + tid / 18) * p.ci + ic) * 9 + tid % 18] = total;
    }
}

template <int W>
void launch_same(const uint8_t* data, const float* grad, float* dw, Conv p, cudaStream_t stream) {
    same<W><<<dim3(p.ci / 2, p.co / 2), kThreads, 0, stream>>>(
        reinterpret_cast<const Row<W>*>(data),
        reinterpret_cast<const Pixels<W / 8>*>(grad), dw, p);
}

// One half warp visits the 16 four-pixel fragments of a full plane.
// Each warp shares the same output channel across two four-input tiles.
__global__ void plane8(const uint64_t* __restrict__ bits,
                       const Pixels<4>* __restrict__ grad, float* __restrict__ dw, Conv p) {
    using Tile = cutlass::gemm::GemmShape<1, 4, 16>;
    constexpr int inputs = Tile::kN;
    static_assert(kThreads == 8 * Tile::kK);
    const int tid = threadIdx.x;
    const int ic = blockIdx.x * 8 + (tid / Tile::kK % 2) * inputs;
    const int oc = blockIdx.y * 4 + tid / (2 * Tile::kK);
    const int y = (tid % 16) / 2;
    float acc[36] = {};
    #pragma unroll 4
    for (int n = 0; n < p.n; ++n) {
        const auto g = grad[(n * p.co + oc) * 16 + (tid % 16)];
        #pragma unroll
        for (int i = 0; i < inputs; ++i) {
            const uint64_t plane = bits[n * p.ci + ic + i];
            // Keep three rows in separate bytes. The top and bottom
            // halos are zero-filled by the shifts. Drop horizontal spill.
            const unsigned rows = y ? unsigned(plane >> ((y - 1) * 8)) : unsigned(plane) << 8;
            const unsigned gates = (tid & 1) ? (rows >> 3) & 0x1f1f1fu
                                             : (rows << 1) & 0x3e3e3eu;
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (gates & (1u << (8 * (t / 3) + t % 3 + j)))
                        acc[i * 9 + t] += g.value[j];
                }
            }
        }
    }
    // The two half-warps own disjoint filter tiles. Preserve the 8,4,2,1
    // reduction tree independently in each, writing adjacent coefficients.
    const int lane = tid % 16;
    float* dst = dw + (oc * p.ci + ic) * 9;
    dst[lane] = fold<8>(acc, lane);
    dst[16 + lane] = fold<8>(acc + 16, lane);
    float last = fold<2, 8>(acc + 32, lane);
    #pragma unroll
    for (int d = 2; d; d >>= 1) last += __shfl_down_sync(0xffffffffu, last, d, 4);
    if (lane % 4 == 0) dst[32 + lane / 4] = last;
}

// Fuse the nine independent spatial scans in the generic backward path.
// For K=1 share each dY across four inputs and each bit across four outputs.
template <int W, int S, int K>
__global__ void spatial(const uint8_t* __restrict__ bits, const float* __restrict__ grad,
                        float* __restrict__ dw, Conv p) {
    constexpr int side = W / S;
    constexpr int pixels = side * side;
    constexpr int step = pixels >= kThreads ? 1 : kThreads / pixels;
    constexpr int inputs = K == 1 ? 4 : 1;
    constexpr int outputs = 4;
    constexpr int taps = inputs * K * K * outputs;
    const int tid = threadIdx.x;
    const int ic = blockIdx.x * inputs, oc = blockIdx.y * outputs;
    float acc[taps] = {};
    #pragma unroll
    for (int pos = tid % pixels; pos < pixels; pos += kThreads) {
        const int y = pos / side * S, x = pos % side * S;
        #pragma unroll 2
        for (int n = tid / pixels; n < p.n; n += step) {
            float dy[outputs];
            #pragma unroll
            for (int o = 0; o < outputs; ++o)
                dy[o] = grad[(n * p.co + oc + o) * pixels + pos];
            #pragma unroll
            for (int i = 0; i < inputs; ++i) {
                const int plane = n * p.ci + ic + i;
                #pragma unroll
                for (int r = 0; r < K; ++r) {
                    const int yy = y + r - K / 2;
                    unsigned line = 0;
                    if (unsigned(yy) < W) {
                        if constexpr (W == 4)
                            line = (reinterpret_cast<const uint16_t*>(bits)[plane] >> (4 * yy)) & 15u;
                        else
                            line = reinterpret_cast<const Row<W>*>(bits)[plane * W + yy];
                    }
                    // Keep column 31 in the high half of the shifted window.
                    const unsigned gates = K == 3 ? row_window(line, x) : line >> x;
                    #pragma unroll
                    for (int s = 0; s < K; ++s)
                        if (gates & (1u << s)) {
                            #pragma unroll
                            for (int o = 0; o < outputs; ++o)
                                acc[(o * inputs + i) * K * K + r * K + s] += dy[o];
                        }
                }
            }
        }
    }
    __shared__ float partial[kWarps][taps];
    if constexpr (taps == 36) {
        fold36(acc, partial[tid / 32], tid % 32);
    } else {
        // Each even lane owns one projection coefficient. Exchange
        // partials at distances 16, 8, 4 and 2, then sum neighboring lanes.
        static_assert(taps == 16);
        const int lane = tid % 32;
        float value = fold<8, 16>(acc, lane);
        value += __shfl_xor_sync(0xffffffffu, value, 1);
        if (!(lane & 1)) partial[tid / 32][lane / 2] = value;
    }
    __syncthreads();
    if (tid < taps) {
        static_assert(kWarps == 4, "match the generic warp tree");
        const float sum = (partial[0][tid] + partial[2][tid]) +
                          (partial[1][tid] + partial[3][tid]);
        constexpr int block = inputs * K * K;
        dw[((oc + tid / block) * p.ci + ic) * K * K + tid % block] = sum;
    }
}

template <int W>
void downsample(const uint8_t* data, const float* grad, float* dw, Conv p, cudaStream_t stream) {
    if (p.kh == 3)
        spatial<W, 2, 3><<<dim3(p.ci, p.co / 4), kThreads, 0, stream>>>(data, grad, dw, p);
    else
        spatial<W, 2, 1><<<dim3(p.ci / 4, p.co / 4), kThreads, 0, stream>>>(data, grad, dw, p);
}

// Each lane uses one 4x4 output position throughout the batch. Read one
// complete packed input plane and align its top-left tap to bit zero. For
// W=4 a zero-extended halfword supplies vertical padding. At W=8 stride 2
// only the top and left boundaries can intersect padding.
template <int W>
__device__ __forceinline__ unsigned window(const uint8_t* bits, int plane, int pos) {
    if constexpr (W == 4) {
        const unsigned v = reinterpret_cast<const uint16_t*>(bits)[plane];
        const unsigned mask = pos % 4 == 0 ? 0x666u : pos % 4 == 3 ? 0x333u : 0x777u;
        return ((v << 5) >> pos) & mask;
    } else {
        const auto v = reinterpret_cast<const uint64_t*>(bits)[plane];
        const int center = (pos / 4) * 16 + (pos % 4) * 2;
        const unsigned mask = pos % 4 == 0 ? 0x060606u : 0x070707u;
        return unsigned(center < 9 ? v << (9 - center) : v >> (center - 9)) & mask;
    }
}

template <int W, int Unroll, int Inputs = 1>
__global__ void small(const uint8_t* __restrict__ bits, const float* __restrict__ grad,
                      float* __restrict__ dw, Conv p) {
    using Tile = cutlass::gemm::GemmShape<4, 16, 8>;
    static_assert(kThreads == Tile::kN * Tile::kK && kWarps == 4);
    const int tid = threadIdx.x, lane = tid % 32, pos = tid % Tile::kN;
    const int ic = blockIdx.x * Inputs, oc = blockIdx.y * Tile::kM;
    float acc[Inputs][36] = {};
    #pragma unroll Unroll
    for (int n = tid / Tile::kN; n < p.n; n += Tile::kK) {
        float g[Tile::kM];
        #pragma unroll
        for (int o = 0; o < Tile::kM; ++o) g[o] = grad[(n * p.co + oc + o) * Tile::kN + pos];
        #pragma unroll
        for (int j = 0; j < Inputs; ++j) {
            const unsigned mask = window<W>(bits, n * p.ci + ic + j, pos);
            #pragma unroll
            for (int t = 0; t < 9; ++t) {
                if (mask & (1u << (t / 3 * W + t % 3))) {
                    #pragma unroll
                    for (int o = 0; o < Tile::kM; ++o) acc[j][o * 9 + t] += g[o];
                }
            }
        }
    }
    // 32 main taps use 31 shuffles. The four remaining taps use three
    // exchanges plus a regular eight-lane reduction for each partition.
    __shared__ float partial[Inputs][kWarps][36];
    #pragma unroll
    for (int j = 0; j < Inputs; ++j) fold36(acc[j], partial[j][tid / 32], lane);
    __syncthreads();
    if (tid < Inputs * 36) {
        const int i = tid / 36, t = tid % 36;
        const float sum = (partial[i][0][t] + partial[i][2][t]) +
                          (partial[i][1][t] + partial[i][3][t]);
        dw[((oc + t / 9) * p.ci + ic + i) * 9 + t % 9] = sum;
    }
}

bool launch(const uint8_t* data, const float* grad, float* dw, Conv p) {
    if (p.n < 16 || p.n > 65535 || p.ci_group != p.ci || p.ci < 32 || p.ci % 8 ||
        p.co < 32 || p.co % 4 || p.co > 65535 || p.h != p.w || p.kh != p.kw ||
        (p.kh != 1 && p.kh != 3) || p.py != p.kh / 2 || p.px != p.py ||
        p.sy != p.sx || p.dy != 1 || p.dx != 1 ||
        int64_t(p.n) * p.ci * p.plane > INT_MAX ||
        int64_t(p.n) * p.co * p.out_plane > INT_MAX ||
        int64_t(p.co) * p.filter > INT_MAX || reinterpret_cast<uintptr_t>(data) % 8)
        return false;
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if (p.kh == 3 && ((p.w == 4 && p.sy == 1) || (p.w == 8 && p.sy == 2))) {
        const dim3 grid(p.ci, p.co / 4);
        // A lane sees only one in eight images. Limit unrolling on
        // short reductions, especially on the larger 4x4 filter grid.
        if (p.w == 4) {
            if (p.n <= 64) small<4, 1><<<grid, kThreads, 0, stream>>>(data, grad, dw, p);
            else small<4, 2, 2><<<dim3(p.ci / 2, p.co / 4), kThreads, 0, stream>>>(data, grad, dw, p);
        } else {
            if (p.n < 64) small<8, 1><<<grid, kThreads, 0, stream>>>(data, grad, dw, p);
            else small<8, 4><<<grid, kThreads, 0, stream>>>(data, grad, dw, p);
        }
    } else if (p.sy == 1 && p.kh == 3 && (p.w == 32 || p.w == 16) &&
        reinterpret_cast<uintptr_t>(grad) % alignof(Pixels<4>) == 0) {
        auto fn = p.w == 32 ? launch_same<32> : launch_same<16>;
        fn(data, grad, dw, p, stream);
    } else if (p.sy == 2 && (p.w == 32 || p.w == 16 || p.w == 8)) {
        auto fn = p.w == 32 ? downsample<32> : p.w == 16 ? downsample<16> : downsample<8>;
        fn(data, grad, dw, p, stream);
    } else if (p.sy == 1 && p.kh == 3 && p.w == 8 &&
               reinterpret_cast<uintptr_t>(grad) % alignof(Pixels<4>) == 0) {
        plane8<<<dim3(p.ci / 8, p.co / 4), kThreads, 0, stream>>>(
            reinterpret_cast<const uint64_t*>(data), reinterpret_cast<const Pixels<4>*>(grad),
            dw, p);
    } else {
        return false;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

}  // namespace cifar_dw
