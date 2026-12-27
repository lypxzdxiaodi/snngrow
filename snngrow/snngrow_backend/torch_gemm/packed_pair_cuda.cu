// SPDX-License-Identifier: Apache-2.0
// Wire representation for additive pairs only. The native spike layout
// stays LSB-first with one bit per lane before and after transfer.
#include "packed_pair_cuda.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace {
constexpr int threads = 256;

inline int64_t bytes(int64_t n, int per_byte) {
    return n / per_byte + (n % per_byte != 0);
}

inline void check(const at::Tensor& t, int64_t n) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kByte &&
                t.layout() == at::kStrided && t.dim() == 1 && t.is_contiguous() && t.numel() == n,
                "expected a contiguous CUDA byte vector of the requested length");
}

// A group of five positions intersects at most two source bytes.
__device__ __forceinline__ unsigned code(const uint8_t* data, int64_t i, int shift, int64_t size) {
    unsigned x = data[i];
    if (shift > 3 && i + 1 < size) x |= unsigned(data[i + 1]) << 8;
    x >>= shift;
    return (x & 1) + 3 * ((x >> 1) & 1) + 9 * ((x >> 2) & 1)
           + 27 * ((x >> 3) & 1) + 81 * ((x >> 4) & 1);
}

__global__ void encode(const uint8_t* a, const uint8_t* b, uint8_t* out, int64_t n,
                       int64_t size, int64_t length) {
    for (int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x; i < length;
         i += int64_t(gridDim.x) * threads) {
        const int64_t pos = i * 5;
        unsigned v = code(a, pos / 8, pos % 8, size) + code(b, pos / 8, pos % 8, size);
        if (n - pos < 5) {
            constexpr unsigned power[] = {1, 3, 9, 27, 81};
            v %= power[n - pos];
        }
        out[i] = v;
    }
}

__global__ void decode(const uint8_t* src, uint8_t* any, uint8_t* both, int64_t n,
                       int64_t size, int64_t length) {
    for (int64_t i = int64_t(blockIdx.x) * threads + threadIdx.x; i < length;
         i += int64_t(gridDim.x) * threads) {
        const int64_t pos = i * 8;
        const int64_t j = pos / 5;
        // Three code bytes fit in 24 bits. Align the first base-3 digit
        // to the start of the output byte, without expanding a tensor.
        unsigned v = src[j];
        if (j + 1 < size) v += 243u * src[j + 1];
        if (j + 2 < size) v += 59049u * src[j + 2];
        switch (pos % 5) {
            case 1: v /= 3; break;
            case 2: v /= 9; break;
            case 3: v /= 27; break;
            case 4: v /= 81; break;
        }
        unsigned a = 0, b = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned count = v % 3;
            a |= unsigned(count != 0) << k;
            b |= unsigned(count == 2) << k;
            v /= 3;
        }
        const unsigned mask = n - pos < 8 ? (1u << (n - pos)) - 1 : 255u;
        any[i] = a & mask;
        both[i] = b & mask;
    }
}

int blocks(int64_t n) {
    return static_cast<int>(std::min<int64_t>(65535, bytes(n, threads)));
}
}  // namespace

at::Tensor encode_add_pair_cuda(const at::Tensor& a, const at::Tensor& b, int64_t n) {
    TORCH_CHECK(n >= 0 && a.device() == b.device(), "invalid size or mismatched devices");
    check(a, bytes(n, 8));
    check(b, bytes(n, 8));
    const c10::cuda::CUDAGuard guard(a.device());
    auto dst = at::empty({bytes(n, 5)}, a.options());
    if (n) {
        encode<<<blocks(dst.numel()), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), dst.data_ptr<uint8_t>(), n,
            a.numel(), dst.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return dst;
}

std::tuple<at::Tensor, at::Tensor> decode_add_pair_cuda(const at::Tensor& src, int64_t n) {
    TORCH_CHECK(n >= 0, "invalid size");
    check(src, bytes(n, 5));
    const c10::cuda::CUDAGuard guard(src.device());
    auto a = at::empty({bytes(n, 8)}, src.options());
    auto b = at::empty_like(a);
    if (n) {
        decode<<<blocks(a.numel()), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            src.data_ptr<uint8_t>(), a.data_ptr<uint8_t>(), b.data_ptr<uint8_t>(), n,
            src.numel(), a.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {a, b};
}
