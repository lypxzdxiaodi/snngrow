// SPDX-License-Identifier: Apache-2.0
#pragma once

// The four outputs at x..x+3 depend on six input bits at x-1..x+4.
// At most two bytes are needed, including rows starting inside a byte.
// Clamp the second byte to the allocation, then mask both row boundaries.
struct BitWindow {
    int y, x, offset, left, mask;

    __device__ BitWindow(int index, int columns, Conv p) {
        y = index / columns;
        x = (index % columns) * 4;
        left = x == 0;
        offset = y < p.h ? y * p.w + x : 0;
        mask = (1 << min(6, p.w - x + 1)) - 1;
    }

    __device__ __forceinline__ unsigned read(const uint8_t* data, int plane,
                                              int dy, int last, Conv p) const {
        if (unsigned(y + dy) >= unsigned(p.h)) return 0;
        const int bit = plane + offset + dy * p.w - (1 - left);
        const int byte = bit >> 3;
        const unsigned pair = data[byte] | (unsigned(data[min(byte + 1, last)]) << 8);
        return ((pair >> (bit & 7)) << left) & mask;
    }
};

template <bool Aligned>
__device__ __forceinline__ void write_pixels(float* dst, Pixels<4> values, int remaining) {
    if (Aligned) {
        *reinterpret_cast<Pixels<4>*>(dst) = values;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (j < remaining) dst[j] = values.value[j];
    }
}

// Each depthwise output has exactly one input channel, even when the channel
// multiplier exceeds one. A warp can broadcast all nine weights directly.
template <bool Aligned>
__global__ void depthwise_forward(const uint8_t* __restrict__ data,
                                  const float* __restrict__ weight,
                                  float* __restrict__ out, Conv p, int columns, int last) {
    const int id = blockIdx.x * kThreads + threadIdx.x;
    if (id >= p.h * columns) return;
    const BitWindow window(id, columns, p);
    const int oc = blockIdx.y, n = blockIdx.z;
    const int plane = (n * p.ci + oc / p.co_group) * p.plane;
    Pixels<4> sum{};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const unsigned gates = window.read(data, plane, r - 1, last, p);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float w = weight[oc * 9 + r * 3 + s];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (gates & (1u << (s + j))) sum.value[j] += w;
        }
    }
    write_pixels<Aligned>(out + (n * p.co + oc) * p.plane + window.offset, sum, p.w - window.x);
}

// For W=128 a warp writes one row and a block writes four. Stage the six
// source rows with a zero word on each side of the four image words. The
// pair that straddles x-1 then covers all six gates, even at x=0 and x=124.
struct Strip128 {
    static constexpr int stride = 6;
    static constexpr int words = (kWarps + 2) * stride;

    __device__ static void load(uint32_t* tile, const uint8_t* data, int first,
                                int count, Conv p) {
        const auto* src = reinterpret_cast<const uint32_t*>(data);
        for (int i = threadIdx.x; i < count * words; i += kThreads) {
            const int row = int(blockIdx.x) * kWarps + (i % words) / stride - 1;
            const int col = i % stride - 1;
            const int channel = first + i / words;
            tile[i] = unsigned(row) < unsigned(p.h) && unsigned(col) < 4
                ? src[(channel * p.h + row) * 4 + col] : 0;
        }
    }

    __device__ static uint32_t read(const uint32_t* tile, int channel, int r) {
        const int bit = (threadIdx.x % 32) * 4 + 31;
        const int index = channel * words + (threadIdx.x / 32 + r) * stride + bit / 32;
        return __funnelshift_r(tile[index], tile[index + 1], bit % 32);
    }
};

// A tile never straddles two groups. Stage one chunk of tap-major weights
// at a time. The image stays packed, including the spatial halo.
template <bool Aligned, bool WholeRows = false>
__global__ void strip_forward(const uint8_t* __restrict__ data,
                              const float* __restrict__ weight,
                              float* __restrict__ out, Conv p, int columns, int last,
                              int tiles_per_group) {
    constexpr int chunk = 32;
    constexpr int unroll_channels = WholeRows ? 4 : 2;
    __shared__ Pixels<4> filter[chunk * 9];
    __shared__ uint32_t tile[WholeRows ? chunk * Strip128::words : 1];
    const int tid = threadIdx.x;
    const int group = blockIdx.y / tiles_per_group;
    const int local = (blockIdx.y % tiles_per_group) * 4;
    const int oc = group * p.co_group + local;
    const int n = blockIdx.z;
    const int ic = n * p.ci + group * p.ci_group;
    const BitWindow window(blockIdx.x * kThreads + tid, WholeRows ? 32 : columns, p);
    Pixels<4> sum[4] = {};
    for (int base = 0; base < p.ci_group; base += chunk) {
        const int count = min(chunk, p.ci_group - base);
        if (base) __syncthreads();
        for (int i = tid; i < count * 9; i += kThreads) {
            Pixels<4> f{};
            #pragma unroll
            for (int o = 0; o < 4; ++o)
                if (local + o < p.co_group)
                    f.value[o] = weight[(oc + o) * p.filter + base * 9 + i];
            filter[i] = f;
        }
        if (WholeRows) Strip128::load(tile, data, ic + base, count, p);
        __syncthreads();
        if (!WholeRows && window.y >= p.h) continue;
        #pragma unroll unroll_channels
        for (int c = 0; c < count; ++c) {
            const int plane = (ic + base + c) * p.plane;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const unsigned gates = WholeRows ? Strip128::read(tile, c, r)
                    : window.read(data, plane, r - 1, last, p);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const auto f = filter[c * 9 + r * 3 + s];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const bool active = (gates & (1u << (s + j))) != 0;
                        #pragma unroll
                        for (int o = 0; o < 4; ++o)
                            if (active) sum[o].value[j] += f.value[o];
                    }
                }
            }
        }
    }
    if (!WholeRows && window.y >= p.h) return;
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        if (local + o < p.co_group)
            write_pixels<Aligned>(out + (n * p.co + oc + o) * p.plane + window.offset,
                                  sum[o], p.w - window.x);
    }
}

// One block owns all nine gradients for an OI pair. Give depthwise and
// small-group layers extra warps when there are few independent filters.
template <bool Aligned, int Threads>
__global__ void strip_dw(const uint8_t* __restrict__ data, const float* __restrict__ grad,
                         float* __restrict__ dw, Conv p, int columns, int last) {
    constexpr int warps = Threads / 32;
    const int tid = threadIdx.x;
    const int oc = blockIdx.y;
    const int ic = (oc / p.co_group) * p.ci_group + blockIdx.x;
    float sum[9] = {};
    for (int i = tid; i < p.h * columns; i += Threads) {
        const BitWindow window(i, columns, p);
        #pragma unroll 2
        for (int n = 0; n < p.n; ++n) {
            const float* src = grad + (n * p.co + oc) * p.plane + window.offset;
            Pixels<4> g{};
            if (Aligned) {
                g = *reinterpret_cast<const Pixels<4>*>(src);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (window.x + j < p.w) g.value[j] = src[j];
            }
            const int plane = (n * p.ci + ic) * p.plane;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const unsigned gates = window.read(data, plane, r - 1, last, p);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (gates & (1u << (s + j))) sum[r * 3 + s] += g.value[j];
                }
            }
        }
    }
    __shared__ float partial[warps][9];
    #pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
        const float total = warp_sum(sum[tap]);
        if (tid % 32 == 0) partial[tid / 32][tap] = total;
    }
    __syncthreads();
    if (tid < 9) {
        float result = 0.f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) result += partial[w][tid];
        dw[oc * p.filter + blockIdx.x * 9 + tid] = result;
    }
}

template <bool Aligned>
void launch_strips(const uint8_t* data, const float* operand, float* result,
                   Conv p, bool backward) {
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int columns = 1 + (p.w - 1) / 4;
    const int last = (p.n * p.ci * p.plane - 1) / 8;
    if (backward) {
        const dim3 grid(p.ci_group, p.co);
        if (p.co * p.ci_group < 512 && p.h * columns >= 512)
            strip_dw<Aligned, 512><<<grid, 512, 0, stream>>>(data, operand, result, p, columns, last);
        else
            strip_dw<Aligned, kThreads><<<grid, kThreads, 0, stream>>>(data, operand, result, p, columns, last);
    } else {
        const int blocks = 1 + (p.h * columns - 1) / kThreads;
        if (p.ci_group == 1) {
            const dim3 grid(blocks, p.co, p.n);
            depthwise_forward<Aligned><<<grid, kThreads, 0, stream>>>(
                data, operand, result, p, columns, last);
        } else {
            const int tiles = 1 + (p.co_group - 1) / 4;
            const dim3 grid(blocks, (p.co / p.co_group) * tiles, p.n);
            if (Aligned && p.w == 128 && p.h % kWarps == 0 &&
                reinterpret_cast<uintptr_t>(data) % alignof(uint32_t) == 0) {
                strip_forward<true, true><<<grid, kThreads, 0, stream>>>(
                    data, operand, result, p, columns, last, tiles);
            } else {
                strip_forward<Aligned><<<grid, kThreads, 0, stream>>>(
                    data, operand, result, p, columns, last, tiles);
            }
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool try_strips(const uint8_t* data, const float* operand, float* result, Conv p, bool backward) {
    // The generic kernels retain 64-bit indexing for very large tensors.
    if (p.kh != 3 || p.kw != 3 || p.sy != 1 || p.sx != 1 || p.dy != 1 || p.dx != 1 ||
        p.py != 1 || p.px != 1 || p.w < 8 || p.h < 4 || p.co > 65535 || p.n > 65535 ||
        int64_t(p.n) * p.ci * p.plane > INT_MAX ||
        int64_t(p.n) * p.co * p.plane > INT_MAX ||
        int64_t(p.co) * p.filter > INT_MAX)
        return false;
    const bool aligned = p.w % 4 == 0 &&
        (!backward || reinterpret_cast<uintptr_t>(operand) % alignof(Pixels<4>) == 0);
    auto launch_strip = aligned ? launch_strips<true> : launch_strips<false>;
    launch_strip(data, operand, result, p, backward);
    return true;
}
