// SPDX-License-Identifier: Apache-2.0
#pragma once

// Stage a strip of packed image rows, including the vertical halo, together
// with four output filters. The working set stays bounded as Ci increases.
template <typename Row>
__global__ void large_forward(const Row* __restrict__ bits,
                              const float* __restrict__ weight,
                              Pixels<4>* __restrict__ out, Conv p) {
    constexpr int chunk = 32;
    constexpr int vectors = sizeof(Row) * 8 / 4;
    constexpr int height = kThreads / vectors;
    constexpr int rows = height + 2;
    __shared__ Row strip[chunk * rows];
    __shared__ Pixels<kChannelBlock> filter[chunk * 9];

    const int tid = threadIdx.x;
    const int n = blockIdx.z;
    const int oc = blockIdx.y * kChannelBlock;
    const int y = tid / vectors;
    const int x = (tid % vectors) * 4;
    Pixels<4> sum[kChannelBlock] = {};
    for (int base = 0; base < p.ci; base += chunk) {
        const int count = min(chunk, p.ci - base);
        if (base) __syncthreads();
        for (int i = tid; i < count * 9; i += kThreads) {
            Pixels<kChannelBlock> f;
            #pragma unroll
            for (int o = 0; o < kChannelBlock; ++o)
                f.value[o] = weight[(oc + o) * p.filter + base * 9 + i];
            filter[i] = f;
        }
        for (int i = tid; i < count * rows; i += kThreads) {
            const int channel = base + i / rows;
            const int row = int(blockIdx.x) * height + i % rows - 1;
            strip[i] = unsigned(row) < unsigned(p.h)
                ? bits[(n * p.ci + channel) * p.h + row] : 0;
        }
        __syncthreads();

        #pragma unroll 4
        for (int c = 0; c < count; ++c) {
            const Row* patch = strip + c * rows + y;
            // Uniform skip: all three source rows must be empty for every
            // output position of this warp. No density scan or host sync.
            if (!__any_sync(0xffffffffu, (patch[0] | patch[1] | patch[2]) != 0)) continue;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const uint32_t gates = row_window(patch[r], x);
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const auto f = filter[c * 9 + r * 3 + s];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const bool active = (gates & (1u << (j + s))) != 0;
                        #pragma unroll
                        for (int o = 0; o < kChannelBlock; ++o)
                            if (active) sum[o].value[j] += f.value[o];
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < kChannelBlock; ++o)
        out[(n * p.co + oc + o) * p.h * vectors + blockIdx.x * kThreads + tid] = sum[o];
}

template <typename Row>
void launch_large(const uint8_t* data, const float* weight, float* result, Conv p) {
    const dim3 grid(p.plane / (4 * kThreads), p.co / kChannelBlock, p.n);
    large_forward<Row><<<grid, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Row*>(data), weight, reinterpret_cast<Pixels<4>*>(result), p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
