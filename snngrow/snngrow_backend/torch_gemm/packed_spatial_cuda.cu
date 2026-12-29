// SPDX-License-Identifier: Apache-2.0
#include "packed_spatial_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <algorithm>
#include <climits>

namespace {

constexpr int threads = 256;
int blocks(int64_t n) {
    return std::min<int64_t>(65535, (n - 1) / threads + 1);
}

int64_t bytes(int64_t n) {
    return n / 8 + (n % 8 != 0);
}

void check_data(const at::Tensor& data, int64_t n) {
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.scalar_type() == at::kByte && data.dim() == 1 && n >= 0 &&
                data.numel() == bytes(n), "expected a matching flat CUDA uint8 payload");
}

void check_grad(const at::Tensor& grad) {
    TORCH_CHECK(grad.is_cuda() && grad.layout() == at::kStrided &&
                (grad.scalar_type() == at::kFloat || grad.scalar_type() == at::kDouble),
                "expected a CUDA float32 or float64 gradient");
}

struct Pool {
    int h, w, oh, ow, in_plane, out_plane;
    int64_t inputs, outputs, bytes;
};

Pool geometry(const std::vector<int64_t>& shape, const std::vector<int64_t>& size) {
    TORCH_CHECK(shape.size() == 3 && size.size() == 2, "expected [planes,H,W] and [OH,OW]");
    const auto n = shape[0], h = shape[1], w = shape[2], oh = size[0], ow = size[1];
    TORCH_CHECK(h > 0 && w > 0 && h <= INT_MAX / w &&
                oh > 0 && ow > 0 && oh <= INT_MAX / ow && n >= 0 &&
                n <= INT64_MAX / std::max(h*w, oh*ow), "invalid adaptive pooling shape");
    return {int(h), int(w), int(oh), int(ow), int(h*w), int(oh*ow),
            n*h*w, n*oh*ow, bytes(n*h*w)};
}

// Floor/ceil endpoints apply in both directions. Exchanging the two
// grids identifies exactly the output windows containing one input.
struct Range {
    int begin, end;
    __device__ Range(int i, int from, int to)
        : begin(int64_t(i) * to / from),
          end((int64_t(i + 1) * to - 1) / from + 1) {}
};

__device__ __forceinline__ unsigned word(const uint8_t* data, int64_t left) {
    if (left >= 4 && reinterpret_cast<uintptr_t>(data) % 4 == 0)
        return *reinterpret_cast<const uint32_t*>(data);
    unsigned v = data[0];
    if (left > 1) v |= unsigned(data[1]) << 8;
    if (left > 2) v |= unsigned(data[2]) << 16;
    if (left > 3) v |= unsigned(data[3]) << 24;
    return v;
}

// Return the first set bit relative to its plane (-1 for all zeros), or
// the population count. Mask both boundaries, including unaligned planes.
template <bool Maximum>
__device__ __forceinline__ int scan(const uint8_t* data, int64_t base, Range rows,
                                    Range cols, Pool p) {
    int count = 0;
    for (int y = rows.begin; y < rows.end; ++y) {
        const int64_t first = base + y * p.w + cols.begin;
        const int64_t last = base + y * p.w + cols.end - 1;
        for (int64_t i = first / 32; i <= last / 32; ++i) {
            unsigned v = word(data + 4*i, p.bytes - 4*i);
            if (i == first / 32) v &= ~0u << (first % 32);
            if (i == last / 32) v &= ~0u >> (31 - last % 32);
            if constexpr (Maximum) {
                if (v) return 32*i - base + __ffs(v) - 1;
            } else {
                count += __popc(v);
            }
        }
    }
    return Maximum ? -1 : count;
}

template <bool Maximum, class T>
__global__ void pool(const uint8_t* data, T* out, Pool p) {
    const int lane = threadIdx.x % 32;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
    for (int64_t start = first; start < p.outputs; start += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = start + lane;
        bool fired = false;
        if (i < p.outputs) {
            const int pos = i % p.out_plane;
            const Range rows(pos / p.ow, p.oh, p.h), cols(pos % p.ow, p.ow, p.w);
            const int value = scan<Maximum>(data, (i / p.out_plane) * p.in_plane, rows, cols, p);
            if constexpr (Maximum) fired = value >= 0;
            else out[i] = T(value) / T((rows.end - rows.begin) * (cols.end - cols.begin));
        }
        if constexpr (Maximum) {
            const unsigned mask = __ballot_sync(0xffffffffu, fired);
            if (lane < 4 && lane * 8 < p.outputs - start)
                out[start / 8 + lane] = uint8_t(mask >> (lane * 8));
        }
    }
}

template <class T>
__global__ void pool_dx(const uint8_t* data, const T* grad, T* out, Pool p) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < p.inputs;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int pos = i % p.in_plane;
        const int64_t plane = i / p.in_plane;
        const Range ys(pos / p.w, p.h, p.oh), xs(pos % p.w, p.w, p.ow);
        const bool fired = data && ((data[i / 8] >> (i % 8)) & 1);
        T sum = 0;
        for (int y = ys.begin; y < ys.end; ++y) {
            const Range rows(y, p.oh, p.h);
            for (int x = xs.begin; x < xs.end; ++x) {
                const Range cols(x, p.ow, p.w);
                const int64_t index = plane * p.out_plane + y * p.ow + x;
                if (!data) {
                    sum += grad[index] / T((rows.end - rows.begin) * (cols.end - cols.begin));
                } else {
                    const int first = rows.begin * p.w + cols.begin;
                    if (!fired && pos != first) continue;
                    const int hit = scan<true>(data, plane * p.in_plane, rows, cols, p);
                    if (pos == (hit < 0 ? first : hit)) sum += grad[index];
                }
            }
        }
        out[i] = sum;
    }
}

struct Sources {
    const uint8_t* ptr[8];
    int target[8];
    int count;
};

Sources sources(std::vector<at::Tensor>& data, int64_t n, int64_t mode) {
    TORCH_CHECK(data.size() >= 2 && data.size() <= 8 && mode >= 0 && mode <= 2,
                "expected 2 to 8 streams and AND, OR or XOR");
    Sources src{};
    src.count = int(data.size());
    for (int t = 0; t < src.count; ++t) {
        auto& x = data[t];
        check_data(x, n);
        TORCH_CHECK(x.device() == data[0].device(), "mixed logic devices");
        x = x.resolve_neg().contiguous();
        src.ptr[t] = x.data_ptr<uint8_t>();
        src.target[t] = -1;
    }
    return src;
}

__global__ void logic(Sources src, int mode, int64_t n, uint8_t* out) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n / 8 + (n % 8 != 0); i += int64_t(gridDim.x) * blockDim.x) {
        unsigned v = src.ptr[0][i];
        #pragma unroll
        for (int t = 1; t < 8; ++t) {
            if (t >= src.count) break;
            const unsigned b = src.ptr[t][i];
            v = mode == 0 ? v & b : mode == 1 ? v | b : v ^ b;
        }
        if (n - i*8 < 8) v &= (1u << (n - i*8)) - 1;
        out[i] = uint8_t(v);
    }
}

// A derivative of AND/OR is nonzero when every OTHER operand is 1/0.
// Track the positions with at least one and at least two violations.
// XOR instead needs just the parity of the other operands for its sign.
template <class T>
__global__ void logic_dx(Sources src, int mode, const T* grad, T* out, int64_t n, bool scalar) {
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4; i < n;
         i += int64_t(gridDim.x) * blockDim.x * 4) {
        unsigned mask[8] = {}, seen = 0, twice = 0;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= src.count) break;
            mask[t] = src.ptr[t][i / 8] ^ (mode == 0 ? 255u : 0u);
            if (mode == 2) seen ^= mask[t];
            else {
                twice |= seen & mask[t];
                seen |= mask[t];
            }
        }
        cutlass::Array<T, 4> g;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            g[j] = scalar ? grad[0] : (i+j < n ? grad[i+j] : T(0));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t >= src.count) break;
            if (src.target[t] < 0) continue;
            const unsigned gate = mode == 2 ? seen ^ mask[t] : ~twice & (~seen | mask[t]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i+j >= n) break;
                const bool bit = gate & (1u << ((i+j) % 8));
                out[src.target[t] * n + i+j] = mode == 2
                    ? (bit ? -g[j] : g[j]) : (bit ? g[j] : T(0));
            }
        }
    }
}

}  // namespace

at::Tensor packed_adaptive_pool2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape, std::vector<int64_t> size,
    bool maximum, bool fp64) {
    const auto p = geometry(shape, size);
    check_data(data, p.inputs);
    const c10::cuda::CUDAGuard guard(data.device());
    auto result = maximum ? at::empty({bytes(p.outputs)}, data.options())
        : at::empty({shape[0], p.oh, p.ow}, data.options().dtype(fp64 ? at::kDouble : at::kFloat));
    if (!p.outputs) return result;
    const auto b = data.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (maximum) {
        pool<true><<<blocks(p.outputs), threads, 0, stream>>>(
            b.data_ptr<uint8_t>(), result.data_ptr<uint8_t>(), p);
    } else {
        AT_DISPATCH_FLOATING_TYPES(result.scalar_type(), "adaptive_average", [&] {
            pool<false><<<blocks(p.outputs), threads, 0, stream>>>(
                b.data_ptr<uint8_t>(), result.data_ptr<scalar_t>(), p);
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

at::Tensor packed_adaptive_pool2d_dx_cuda(
    const std::optional<at::Tensor>& data, const at::Tensor& grad,
    std::vector<int64_t> shape, std::vector<int64_t> size) {
    const auto p = geometry(shape, size);
    check_grad(grad);
    TORCH_CHECK(grad.dim() == 3 && grad.size(0) == shape[0] &&
                grad.size(1) == p.oh && grad.size(2) == p.ow, "invalid pooled gradient shape");
    if (data) {
        check_data(*data, p.inputs);
        TORCH_CHECK(data->device() == grad.device(), "mixed pooling devices");
    }
    const c10::cuda::CUDAGuard guard(grad.device());
    auto result = at::empty(shape, grad.options());
    if (!p.inputs) return result;
    const auto b = data ? data->resolve_neg().contiguous() : at::Tensor();
    const auto g = grad.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(g.scalar_type(), "adaptive_pool_dx", [&] {
        pool_dx<<<blocks(p.inputs), threads, 0, stream>>>(
            data ? b.data_ptr<uint8_t>() : nullptr, g.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), p);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

at::Tensor packed_logic_cuda(std::vector<at::Tensor> data, int64_t n, int64_t mode) {
    TORCH_CHECK(!data.empty() && data[0].is_cuda(), "expected CUDA logic inputs");
    const c10::cuda::CUDAGuard guard(data[0].device());
    const auto src = sources(data, n, mode);
    auto result = at::empty({bytes(n)}, data[0].options());
    if (n) {
        logic<<<blocks(bytes(n)), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            src, int(mode), n, result.data_ptr<uint8_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}

at::Tensor packed_logic_dx_cuda(
    std::vector<at::Tensor> data, const at::Tensor& grad,
    int64_t mode, std::vector<int64_t> needed) {
    check_grad(grad);
    TORCH_CHECK(!data.empty() && data[0].device() == grad.device(), "mixed logic devices");
    const c10::cuda::CUDAGuard guard(grad.device());
    const auto n = grad.numel();
    auto src = sources(data, n, mode);
    for (int64_t i = 0; i < int64_t(needed.size()); ++i) {
        const auto t = needed[i];
        TORCH_CHECK(t >= 0 && t < src.count && src.target[t] < 0, "invalid logic gradient selection");
        src.target[t] = int(i);
    }
    auto result = at::empty({int64_t(needed.size()), n}, grad.options());
    if (!result.numel()) return result;
    bool scalar = true;
    for (int64_t d = 0; d < grad.dim(); ++d)
        if (grad.size(d) > 1 && grad.stride(d)) scalar = false;
    const auto g = scalar ? grad.as_strided({}, {}).resolve_neg() : grad.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(g.scalar_type(), "packed_logic_dx", [&] {
        logic_dx<<<blocks((n - 1) / 4 + 1), threads, 0, stream>>>(
            src, int(mode), g.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), n, scalar);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
