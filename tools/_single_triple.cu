// SPDX-License-Identifier: Apache-2.0
// Inference experiment for the 64 -> 128 SEW-ADD projection, NCHW.
// One CTA owns one sample and eight filters over every time step.
#include <cuda_runtime.h>

namespace {
constexpr unsigned all = 0xffffffffu;

struct Params {
    const unsigned *a, *b, *c;
    const float *weight, *mean, *inv, *scale, *bias;
    unsigned *output;
    int batch, steps;
    float threshold, rest;
    bool hard;
};

// A warp broadcasts one tap across eight filters with two
// aligned vector loads. Transpose the OIHW tile once per CTA.
struct alignas(16) Weights {
    float v[8];
};

template<int Active>
__device__ __forceinline__ void consume(
    float (&sum)[2][8], const unsigned (&planes)[2][16 * 33],
    const Weights (&w)[144], int ch, int y, int x) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        // The two row pairs are two output rows apart within this warp.
        unsigned lo[2], hi[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pos = ch * 33 + y * 2 + j * 4 + r;
            lo[j] = planes[0][pos];
            hi[j] = planes[1][pos];
        }
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const Weights weights = w[ch * 9 + r * 3 + s];
            const unsigned bit = x ? (1u << s) << (x - 1) : (1u << s) >> 1;
            #pragma unroll
            for (int t = 0; t < Active; ++t) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned mask = t == 0
                        ? (Active == 2 ? lo[j] | hi[j] : lo[j]) : hi[j];
                    // Count k means k successive rounded additions.
                    #pragma unroll
                    for (int o = 0; o < 8; ++o)
                        if (mask & bit)
                            sum[j][o] = __fadd_rn(sum[j][o], weights.v[o]);
                }
            }
        }
    }
}

__global__ void triple_conv_bn_if(Params p) {
    __shared__ unsigned planes[2][16 * 33];
    __shared__ Weights filters[4][16 * 9];
    const int sample = blockIdx.x, first = blockIdx.y * 8;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int y = warp * 4 + lane / 16, x = (lane % 16) * 2;
    float v[2][8];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int o = 0; o < 8; ++o) v[j][o] = p.rest;

    // Padding is invariant across tiles.
    if (tid < 16) planes[0][tid * 33] = planes[1][tid * 33] = 0;
    // Preload the projection once and reuse it across the sequence.
    // The first barrier in the channel loop also fences these writes.
    for (int tap = tid; tap < 64 * 9; tap += 128) {
        Weights f;
        #pragma unroll
        for (int o = 0; o < 8; ++o)
            f.v[o] = p.weight[(first + o) * 64 * 9 + tap];
        filters[tap / 144][tap % 144] = f;
    }
    for (int t = 0; t < p.steps; ++t) {
        const int frame = t * p.batch + sample;
        float sum[2][8] = {};
        #pragma unroll 1
        for (int k = 0; k < 64; k += 16) {
            __syncthreads();
            #pragma unroll
            for (int i = tid; i < 512; i += 128) {
                const int pos = (frame * 64 + k) * 32 + i;
                const unsigned a = p.a[pos], b = p.b[pos], c = p.c[pos];
                const int dst = i + i / 32 + 1;
                planes[0][dst] = a ^ b ^ c;
                planes[1][dst] = (a & b) | ((a | b) & c);
            }
            __syncthreads();

            // Classify the full nine-row receptive field, including halos.
            // Ballots select one uniform loop bound per warp and channel.
            unsigned any = 0, second = 0, third = 0;
            #pragma unroll
            for (int r = 0; r < 9; ++r) {
                const int pos = (lane % 16) * 33 + warp * 8 + r;
                const unsigned lo = planes[0][pos], hi = planes[1][pos];
                any |= lo | hi;
                second |= hi;
                third |= lo & hi;
            }
            const unsigned nonzero = __ballot_sync(all, any);
            const unsigned overlapping = __ballot_sync(all, lane < 16 ? second : third);
            if (!overlapping) {
                // Visit only active channels. Clear the least significant
                // bit first to retain the ordered arithmetic.
                for (unsigned left = nonzero & 0xffff; left; left &= left - 1) {
                    const int ch = __ffs(left) - 1;
                    consume<1>(sum, planes, filters[k / 16], ch, y, x);
                }
                continue;
            }
            #pragma unroll 2
            for (int ch = 0; ch < 16; ++ch) {
                if (!(nonzero & (1u << ch))) continue;
                if (overlapping & (1u << (ch + 16)))
                    consume<3>(sum, planes, filters[k / 16], ch, y, x);
                else if (overlapping & (1u << ch))
                    consume<2>(sum, planes, filters[k / 16], ch, y, x);
                else
                    consume<1>(sum, planes, filters[k / 16], ch, y, x);
            }
        }
        #pragma unroll
        for (int o = 0; o < 8; ++o) {
            const int f = first + o;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                // Match packed_eval_cuda. Retain only the membrane in registers.
                const float z = __fmaf_rn(__fmul_rn(sum[j][o] - p.mean[f], p.scale[f]),
                                          p.inv[f], p.bias[f]);
                const float charge = __fadd_rn(v[j][o], z);
                const bool hit = charge >= p.threshold;
                v[j][o] = hit ? (p.hard ? p.rest : charge - p.threshold) : charge;
                const unsigned mask = __ballot_sync(all, hit);
                if (!lane) p.output[(frame * 128 + f) * 8 + warp * 2 + j] = mask;
            }
        }
    }
}
}  // namespace

extern "C" int launch(const unsigned* a, const unsigned* b, const unsigned* c,
                      const float* w, const float* mean, const float* inv,
                      const float* scale, const float* bias, unsigned* output,
                      int batch, int steps, float threshold, float rest, int hard,
                      cudaStream_t stream) {
    Params p{a, b, c, w, mean, inv, scale, bias, output, batch, steps,
             threshold, rest, hard != 0};
    triple_conv_bn_if<<<dim3(batch, 16), 128, 0, stream>>>(p);
    return int(cudaGetLastError());
}
