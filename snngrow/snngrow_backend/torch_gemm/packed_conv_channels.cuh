// SPDX-License-Identifier: Apache-2.0
#pragma once

// FP32 and autocast kernels share the same vectorized current format.
template <int V>
struct alignas(V * sizeof(float)) Pixels {
    float value[V];
};

// Four output channels share a gate. Each thread owns V consecutive pixels.
// On smaller planes use one pixel per lane to keep more blocks available.
constexpr int kChannelBlock = 4;
constexpr int kMaxChannelInputs = 64;

template <typename Row, int V, typename Scalar, typename Params>
__global__ void channel_forward(const Row* __restrict__ bits,
                                const Scalar* __restrict__ weight,
                                Pixels<V>* __restrict__ out, Params p) {
    constexpr int vectors_per_row = sizeof(Row) * 8 / V;
    const int oc = blockIdx.y * kChannelBlock;
    const int tid = threadIdx.x;
    const int n = blockIdx.z;
    const int pos = blockIdx.x * kThreads + tid;
    const int y = pos / vectors_per_row;
    const int x = (pos % vectors_per_row) * V;

    // Cooperatively transpose four OIHW filters into tap-major vectors.
    // Each warp then broadcasts one aligned vector per tap from shared memory.
    __shared__ Pixels<kChannelBlock> filter[kMaxChannelInputs * 9];
    for (int i = tid; i < p.filter; i += kThreads) {
        Pixels<kChannelBlock> f;
        #pragma unroll
        for (int o = 0; o < kChannelBlock; ++o)
            f.value[o] = float(weight[(oc + o) * p.filter + i]);
        filter[i] = f;
    }
    __syncthreads();

    Pixels<V> sum[kChannelBlock] = {};
    const Row* image = bits + n * p.ci * p.h + y;
    #pragma unroll 2
    for (int c = 0; c < p.ci; ++c) {
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const uint32_t line = unsigned(y + r - 1) < unsigned(p.h)
                ? image[c * p.h + r - 1] : 0u;
            const uint32_t shifted[] = {line << 1, line, line >> 1};
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const uint32_t gates = shifted[s] >> x;
                const auto f = filter[c * 9 + r * 3 + s];
                #pragma unroll
                for (int j = 0; j < V; ++j) {
                    const bool active = (gates & (1u << j)) != 0;
                    #pragma unroll
                    for (int o = 0; o < kChannelBlock; ++o)
                        if (active) sum[o].value[j] += f.value[o];
                }
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < kChannelBlock; ++o)
        out[(n * p.co + oc + o) * p.h * vectors_per_row + pos] = sum[o];
}
