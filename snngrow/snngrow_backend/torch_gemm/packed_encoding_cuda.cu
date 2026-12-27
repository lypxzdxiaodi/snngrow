// SPDX-License-Identifier: Apache-2.0
#include "packed_encoding_cuda.h"
#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int threads = 256;

int blocks(int64_t n) {
    return static_cast<int>(std::min<int64_t>((n - 1) / threads + 1, 65535));
}

int64_t bytes(int64_t n) { return n / 8 + (n % 8 != 0); }

int64_t checked_size(int64_t count, int64_t steps) {
    TORCH_CHECK(count > 0 && steps > 0 && steps <= std::numeric_limits<int>::max() &&
                count <= (std::numeric_limits<int64_t>::max() - threads * 65535) / steps,
                "expected nonempty input and positive int32 steps without overflow");
    return count * steps;
}

void check_images(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.scalar_type() == at::kFloat &&
                x.numel() > 0, "expected a nonempty strided float32 CUDA tensor");
}

void check_data(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided && x.scalar_type() == at::kByte &&
                x.dim() == 1, "expected flat uint8 CUDA data");
}

// Each warp owns up to four complete output bytes. No neighboring warp
// writes the same byte even when consecutive frames share that byte.
__device__ __forceinline__ void emit(uint8_t* data, int64_t base, int64_t n,
                                     bool fire, int lead = 0) {
    const unsigned word = __ballot_sync(0xffffffffu, fire);
    const int lane = threadIdx.x & 31;
    if (lane < 4 && base + 8 * lane < n) {
        unsigned value = word >> (8 * lane);
        if (lead && base == 0 && lane == 0)
            value |= data[0] & ((1u << lead) - 1u);
        data[base / 8 + lane] = static_cast<uint8_t>(value);
    }
}

__global__ void append_frame(const float* images, const float* random, uint8_t* data,
                             int64_t count, int lead) {
    const int64_t start = int64_t(blockIdx.x) * threads + (threadIdx.x & ~31u);
    for (int64_t base = start; base < count + lead; base += int64_t(gridDim.x) * threads) {
        const int64_t i = base + (threadIdx.x & 31) - lead;
        emit(data, base, count + lead, i >= 0 && i < count && random[i] < images[i], lead);
    }
}

__device__ __forceinline__ int fire_time(float p, int steps) {
    if (!(p > 0.f)) return steps;  // nonpositive or NaN
    if (p >= 1.f) return 0;
    // Keep the bucket boundary consistent with the double-precision reference.
    return steps - static_cast<int>(ceil(static_cast<double>(p) * steps));
}

// Byte-aligned input allows one read and one bucket computation per pixel.
// Keep the firing time in a register for the entire output sequence.
__global__ void aligned_latency(const float* images, uint8_t* data, int64_t count, int steps) {
    const int64_t start = int64_t(blockIdx.x) * threads + (threadIdx.x & ~31u);
    for (int64_t base = start; base < count; base += int64_t(gridDim.x) * threads) {
        const int64_t i = base + (threadIdx.x & 31);
        const int at = i < count ? fire_time(images[i], steps) : steps;
        for (int t = 0; t < steps; ++t)
            emit(data + t * (count / 8), base, count, t == at);
    }
}

__global__ void aligned_repeat(const uint8_t* input, uint8_t* output, int64_t stride, int steps) {
    const int64_t start = int64_t(blockIdx.x) * threads + threadIdx.x;
    for (int64_t i = start; i < stride; i += int64_t(gridDim.x) * threads) {
        const uint8_t value = input[i];
        for (int t = 0; t < steps; ++t)
            output[t * stride + i] = value;
    }
}

// Irregular sizes use output-aligned warps, including boundary-crossing
// words. This avoids both per-frame padding and atomic read-modify-write.
template <bool Latency>
__global__ void irregular(const float* images, const uint8_t* input, uint8_t* data,
                          int64_t count, int64_t n, int steps) {
    const int64_t start = int64_t(blockIdx.x) * threads + (threadIdx.x & ~31u);
    for (int64_t base = start; base < n; base += int64_t(gridDim.x) * threads) {
        const int64_t i = base + (threadIdx.x & 31);
        bool bit = false;
        if (i < n) {
            const int64_t pos = i % count;
            if (Latency) bit = i / count == fire_time(images[pos], steps);
            else bit = (input[pos / 8] >> (pos % 8)) & 1;
        }
        emit(data, base, n, bit);
    }
}
} // namespace

void rate_frame_cuda(const at::Tensor& images, const at::Tensor& random,
                     at::Tensor data, int64_t bit_offset) {
    check_images(images);
    check_images(random);
    check_data(data);
    TORCH_CHECK(data.is_contiguous() && !data.is_neg() && data.device() == images.device() &&
                random.device() == images.device() && random.sizes() == images.sizes(),
                "expected contiguous data, matching input shapes and a common CUDA device");
    const int64_t count = images.numel();
    TORCH_CHECK(bit_offset >= 0 && bit_offset <= std::numeric_limits<int64_t>::max() - count &&
                bytes(bit_offset + count) <= data.numel(), "frame exceeds output capacity");
    const c10::cuda::CUDAGuard guard(images.device());
    at::assert_no_overlap(data, images);
    at::assert_no_overlap(data, random);
    const auto x = images.resolve_neg().contiguous();
    const auto r = random.resolve_neg().contiguous();
    const int lead = bit_offset % 8;
    append_frame<<<blocks(count + lead), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), r.data_ptr<float>(), data.data_ptr<uint8_t>() + bit_offset / 8,
        count, lead);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor latency_pack_cuda(const at::Tensor& images, int64_t steps) {
    check_images(images);
    const auto count = images.numel();
    const auto n = checked_size(count, steps);
    const c10::cuda::CUDAGuard guard(images.device());
    const auto x = images.resolve_neg().contiguous();
    auto data = at::empty({bytes(n)}, x.options().dtype(at::kByte));
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (count % 8 == 0) {
        aligned_latency<<<blocks(count), threads, 0, stream>>>(
            x.data_ptr<float>(), data.data_ptr<uint8_t>(), count, steps);
    } else {
        irregular<true><<<blocks(n), threads, 0, stream>>>(
            x.data_ptr<float>(), nullptr, data.data_ptr<uint8_t>(), count, n, steps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return data;
}

at::Tensor repeat_pack_cuda(const at::Tensor& data, int64_t count, int64_t steps) {
    check_data(data);
    const auto n = checked_size(count, steps);
    TORCH_CHECK(data.numel() == bytes(count), "incorrect byte count for one frame");
    const c10::cuda::CUDAGuard guard(data.device());
    const auto x = data.resolve_neg().contiguous();
    auto output = at::empty({bytes(n)}, x.options());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (count % 8 == 0) {
        aligned_repeat<<<blocks(count / 8), threads, 0, stream>>>(
            x.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(), count / 8, steps);
    } else {
        irregular<false><<<blocks(n), threads, 0, stream>>>(
            nullptr, x.data_ptr<uint8_t>(), output.data_ptr<uint8_t>(), count, n, steps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
