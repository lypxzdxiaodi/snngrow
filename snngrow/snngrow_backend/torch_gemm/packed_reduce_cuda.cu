// SPDX-License-Identifier: Apache-2.0
#include "packed_reduce_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace {

constexpr int threads = 256;

__device__ __forceinline__ uint32_t load_word(const uint8_t* ptr, int64_t remaining) {
    if (remaining >= 4 && reinterpret_cast<uintptr_t>(ptr) % 4 == 0)
        return *reinterpret_cast<const uint32_t*>(ptr);
    // Last partial word, or input slice with an unaligned storage offset.
    uint32_t word = ptr[0];
    if (remaining > 1) word |= uint32_t(ptr[1]) << 8;
    if (remaining > 2) word |= uint32_t(ptr[2]) << 16;
    if (remaining > 3) word |= uint32_t(ptr[3]) << 24;
    return word;
}

// One thread per small plane, or a whole warp for larger spatial maps.
template <int Lanes>
__global__ void count_planes(const uint8_t* data, int64_t* out, int64_t planes,
                             int64_t pixels, int64_t bytes) {
    const int lane = threadIdx.x % Lanes;
    const int64_t first = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / Lanes;
    for (int64_t p = first; p < planes; p += int64_t(gridDim.x) * blockDim.x / Lanes) {
        const int64_t begin = p * pixels;
        const int64_t last = begin + pixels - 1;
        unsigned long long count = 0;
        for (int64_t w = begin / 32 + lane; w <= last / 32; w += Lanes) {
            uint32_t bits = load_word(data + w * 4, bytes - w * 4);
            if (w == begin / 32) bits &= 0xffffffffu << (begin % 32);
            if (w == last / 32) bits &= 0xffffffffu >> (31 - last % 32);
            count += __popc(bits);
        }
        #pragma unroll
        for (int d = Lanes / 2; d > 0; d /= 2)
            count += __shfl_down_sync(0xffffffffu, count, d);
        if (lane == 0) out[p] = count;
    }
}

template <int Lanes>
void launch(const at::Tensor& bits, at::Tensor& out, int64_t planes, int64_t pixels) {
    const int blocks = std::min<int64_t>((planes - 1) / (threads / Lanes) + 1, 65535);
    count_planes<Lanes><<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>(), out.data_ptr<int64_t>(), planes, pixels, bits.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

at::Tensor packed_spatial_count_cuda(const at::Tensor& data, int64_t planes, int64_t pixels) {
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.scalar_type() == at::kByte && data.dim() == 1,
                "expected flat CUDA uint8 payload");
    TORCH_CHECK(planes >= 0 && pixels > 0 && planes <= INT64_MAX / pixels,
                "invalid or overflowing spatial count dimensions");
    const int64_t n = planes * pixels;
    TORCH_CHECK(data.numel() == n / 8 + (n % 8 != 0), "incorrect packed byte count");
    const c10::cuda::CUDAGuard guard(data.device());
    auto out = at::empty({planes}, data.options().dtype(at::kLong));
    if (!planes) return out;
    const auto bits = data.contiguous();
    if (pixels <= 128)
        launch<1>(bits, out, planes, pixels);
    else
        launch<32>(bits, out, planes, pixels);
    return out;
}
