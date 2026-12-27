// SPDX-License-Identifier: Apache-2.0
#include "packed_mul_cuda.h"

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cutlass/array.h>

#include <algorithm>

namespace {

constexpr int threads = 256;
constexpr int max_dims = 64;

int64_t check_input(const at::Tensor& data, const std::vector<int64_t>& shape) {
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.dim() == 1 && data.scalar_type() == at::kByte,
                "expected flat uint8 CUDA spike payload");
    TORCH_CHECK(shape.size() <= max_dims, "packed_mul supports at most 64 dimensions");
    int64_t count = 1;
    for (int64_t d : shape) {
        TORCH_CHECK(d >= 0 && (!d || count <= INT64_MAX / d), "invalid spike shape");
        count *= d;
    }
    TORCH_CHECK(data.numel() == count / 8 + (count % 8 != 0), "invalid spike byte count");
    return count;
}

int blocks(int64_t n) {
    return std::min<int64_t>((n - 1) / threads + 1, 65535);
}

__device__ __forceinline__ bool fired(const uint8_t* data, int64_t i) {
    return (data[i >> 3] >> (i & 7)) & 1;
}

// A host scalar is a kernel argument, never a synchronized CUDA allocation.
// A device scalar uses step=0 and equal contiguous shapes use step=1.
template <typename T>
__global__ void gate(const uint8_t* data, const T* value, T scalar, int step,
                     T* out, int64_t count) {
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t i = first; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        out[i] = fired(data, i) ? (value ? value[step * i] : scalar) : T(0);
    }
}

// A nibble selects four consecutive outputs. For row/channel scales a
// vector shares one factor. Scalar factors need no device allocation.
using Four = cutlass::AlignedArray<float, 4>;

template <bool Elementwise>
__global__ void gate4(const uint8_t* data, const float* value, float scalar,
                      Four* out, int64_t vectors, int shift, int mask) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vectors; i += int64_t(gridDim.x) * blockDim.x) {
        const unsigned bits = data[i / 2] >> (4 * (i % 2));
        Four v;
        if (Elementwise) v = reinterpret_cast<const Four*>(value)[i];
        else v.fill(value ? value[(i >> shift) & mask] : scalar);
        #pragma unroll
        for (int e = 0; e < 4; ++e) if (!(bits & (1u << e))) v[e] = 0.f;
        out[i] = v;
    }
}

bool vector_gate(const uint8_t* data, const float* value, float scalar,
                 const at::Tensor& out, bool elementwise, int shift = 0, int mask = 0) {
    if (out.numel() % 4 || (elementwise &&
        reinterpret_cast<uintptr_t>(value) % alignof(Four))) return false;
    const auto vectors = out.numel() / 4;
    auto kernel = elementwise ? gate4<true> : gate4<false>;
    kernel<<<blocks(vectors), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        data, value, scalar, reinterpret_cast<Four*>(out.data_ptr<float>()),
        vectors, shift, mask);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

// The common channel/row scale layout has a single contiguous span of
// values surrounded by broadcast dimensions. One tile of factors repeats
// across examples, with each factor reused over the inner spatial span.
template <typename T, bool PowerOfTwo>
__global__ void gate_span(const uint8_t* data, const T* values, int inner,
                          int width, T* out, int count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int pos = PowerOfTwo ? (int(i) >> inner) & (width - 1)
                                   : (int(i) / inner) % width;
        out[i] = fired(data, i) ? values[pos] : T(0);
    }
}

// Return the spatial repeat for a single compact span, 0 for general
// broadcasting. Ignore size-one dimensions that do not expand.
int compact_span(const at::Tensor& value, const at::Tensor& out) {
    if (!value.is_contiguous() || out.numel() > INT32_MAX) return 0;
    int inner = 1;
    bool started = false, done = false;
    for (int i = value.dim() - 1; i >= 0; --i) {
        const int extent = out.size(out.dim() - value.dim() + i);
        if (extent == 1) continue;
        if (value.size(i) == 1) {
            if (started) done = true;
            else inner *= extent;
        } else {
            if (done) return 0;
            started = true;
        }
    }
    return inner;
}

struct Broadcast {
    int dims;
    int64_t sizes[max_dims], bits[max_dims], values[max_dims];
};

// Both operands may broadcast; neither is copied to the expanded shape.
template <typename T>
__global__ void gate_strided(const uint8_t* data, const T* value, Broadcast b,
                             T* out, int64_t count) {
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t i = first; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        int64_t idx = i, bit = 0, offset = 0;
        for (int d = b.dims - 1; d >= 0; --d) {
            const int64_t coord = idx % b.sizes[d];
            idx /= b.sizes[d];
            bit += coord * b.bits[d];
            offset += coord * b.values[d];
        }
        out[i] = fired(data, bit) ? value[offset] : T(0);
    }
}

// Compute d(scale) without an output-sized gated temporary. Every block
// owns one subtotal and ATen reduces those on the same current stream.
template <typename T>
__global__ void gate_sum(const uint8_t* data, const T* grad, int step,
                         T* partial, int64_t count) {
    __shared__ T sums[threads / 32];
    const int tid = threadIdx.x;
    T acc = 0;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + tid; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        if (fired(data, i)) acc += grad[i * step];
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (tid % 32 == 0) sums[tid / 32] = acc;
    __syncthreads();
    if (tid < 32) {
        acc = tid < threads / 32 ? sums[tid] : T(0);
        #pragma unroll
        for (int d = 16; d; d /= 2) acc += __shfl_down_sync(0xffffffffu, acc, d);
        if (tid == 0) partial[blockIdx.x] = acc;
    }
}

template <typename T>
at::Tensor multiply(const at::Tensor& bits, const at::Tensor& value,
                    const std::vector<int64_t>& shape, int64_t count, bool reduce) {
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto data = bits.data_ptr<uint8_t>();
    if (reduce) {
        TORCH_CHECK(value.numel() == count, "scalar gradient must match spike count");
        if (!count) return at::zeros({}, value.options());
        const bool constant = std::all_of(value.strides().begin(), value.strides().end(),
                                          [](int64_t s) { return s == 0; });
        const auto grad = constant ? value : value.contiguous();
        const int grid = std::min(blocks(count), 1024);
        auto partial = at::empty({grid}, value.options());
        gate_sum<T><<<grid, threads, 0, stream>>>(
            data, grad.data_ptr<T>(), !constant, partial.data_ptr<T>(), count);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return grid == 1 ? partial.reshape({}) : partial.sum();
    }
    const auto output_shape = at::infer_size(shape, value.sizes());
    auto out = at::empty(output_shape, value.options());
    const auto n = out.numel();
    if (!n) return out;
    const bool constant = value.numel() == 1 ||
        std::all_of(value.strides().begin(), value.strides().end(), [](int64_t s) { return s == 0; });
    if (n == count && (constant || (value.numel() == n && value.is_contiguous()))) {
        if (value.scalar_type() == at::kFloat &&
            vector_gate(data, value.data_ptr<float>(), 0.f, out, !constant)) return out;
        gate<T><<<blocks(n), threads, 0, stream>>>(
            data, value.data_ptr<T>(), T(0), !constant, out.data_ptr<T>(), n);
    } else if (const int inner = n == count ? compact_span(value, out) : 0) {
        const int width = value.numel();
        if (!(inner & (inner - 1)) && !(width & (width - 1))) {
            int shift = 0;
            while ((1 << shift) < inner) ++shift;
            if (shift >= 2 && value.scalar_type() == at::kFloat &&
                vector_gate(data, value.data_ptr<float>(), 0.f, out, false, shift - 2, width - 1))
                return out;
            gate_span<T, true><<<blocks(n), threads, 0, stream>>>(
                data, value.data_ptr<T>(), shift, width, out.data_ptr<T>(), n);
        } else {
            gate_span<T, false><<<blocks(n), threads, 0, stream>>>(
                data, value.data_ptr<T>(), inner, width, out.data_ptr<T>(), n);
        }
    } else {
        Broadcast b{};
        b.dims = out.dim();
        const auto expanded = value.expand(output_shape);
        int64_t stride = 1;
        for (int d = b.dims - 1; d >= 0; --d) {
            const int axis = d - (b.dims - int(shape.size()));
            const int64_t size = axis < 0 ? 1 : shape[axis];
            b.sizes[d] = out.size(d);
            b.bits[d] = size == 1 ? 0 : stride;
            b.values[d] = expanded.stride(d);
            stride *= size;
        }
        gate_strided<T><<<blocks(n), threads, 0, stream>>>(
            data, value.data_ptr<T>(), b, out.data_ptr<T>(), n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

at::Tensor packed_scale_cuda(const at::Tensor& data, double value,
                             std::vector<int64_t> shape, bool use_double) {
    const auto count = check_input(data, shape);
    const c10::cuda::CUDAGuard guard(data.device());
    auto out = at::empty(shape, data.options().dtype(use_double ? at::kDouble : at::kFloat));
    if (!count) return out;
    const auto bits = data.contiguous();
    if (!use_double && vector_gate(bits.data_ptr<uint8_t>(), nullptr, float(value), out, false))
        return out;
    AT_DISPATCH_FLOATING_TYPES(out.scalar_type(), "packed_scale", [&] {
        gate<scalar_t><<<blocks(count), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            bits.data_ptr<uint8_t>(), nullptr, scalar_t(value), 0, out.data_ptr<scalar_t>(), count);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor packed_mul_cuda(const at::Tensor& data, const at::Tensor& value,
                           std::vector<int64_t> shape, bool reduce_scalar) {
    const auto count = check_input(data, shape);
    TORCH_CHECK(value.device() == data.device() && value.layout() == at::kStrided &&
                value.dim() <= max_dims, "expected a strided tensor on the same CUDA device");
    TORCH_CHECK(value.scalar_type() == at::kFloat || value.scalar_type() == at::kDouble,
                "expected float32 or float64 multiplier");
    const c10::cuda::CUDAGuard guard(data.device());
    const auto bits = data.contiguous();
    const auto values = value.resolve_neg();
    return AT_DISPATCH_FLOATING_TYPES(value.scalar_type(), "packed_mul", [&] {
        return multiply<scalar_t>(bits, values, shape, count, reduce_scalar);
    });
}
