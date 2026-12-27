// SPDX-License-Identifier: Apache-2.0
#include "packed_pool_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>

namespace {

constexpr int threads = 256;

struct Pool {
    int h, w, kh, kw, sy, sx, py, px, oh, ow, in_plane, out_plane;
    int64_t inputs, outputs;
};

int positive(int64_t n) {
    TORCH_CHECK(n > 0 && n <= INT_MAX, "invalid packed pooling extent: ", n);
    return static_cast<int>(n);
}

int64_t bytes(int64_t count) {
    return count / 8 + (count % 8 != 0);
}

Pool geometry(const at::Tensor& data, const std::vector<int64_t>& shape,
              const std::vector<int64_t>& kernel, const std::vector<int64_t>& stride,
              const std::vector<int64_t>& padding) {
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.scalar_type() == at::kByte && data.dim() == 1,
                "expected flat CUDA uint8 payload");
    TORCH_CHECK(shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 &&
                padding.size() == 2, "expected NCHW and two spatial parameters per option");
    Pool p{};
    p.h = positive(shape[2]);
    p.w = positive(shape[3]);
    p.kh = positive(kernel[0]);
    p.kw = positive(kernel[1]);
    p.sy = positive(stride[0]);
    p.sx = positive(stride[1]);
    TORCH_CHECK(padding[0] >= 0 && padding[0] <= p.kh / 2 &&
                padding[1] >= 0 && padding[1] <= p.kw / 2, "invalid max pool padding");
    p.py = padding[0];
    p.px = padding[1];
    const int h = positive(p.h + 2LL * p.py);
    const int w = positive(p.w + 2LL * p.px);
    TORCH_CHECK(h >= p.kh && w >= p.kw, "pool window exceeds padded input");
    p.oh = (h - p.kh) / p.sy + 1;
    p.ow = (w - p.kw) / p.sx + 1;
    p.in_plane = positive(int64_t(p.h) * p.w);
    p.out_plane = positive(int64_t(p.oh) * p.ow);
    TORCH_CHECK(shape[0] >= 0 && shape[1] > 0 &&
                shape[0] <= INT64_MAX / shape[1] / std::max(p.in_plane, p.out_plane),
                "invalid or overflowing max pool shape");
    p.inputs = shape[0] * shape[1] * p.in_plane;
    p.outputs = shape[0] * shape[1] * p.out_plane;
    TORCH_CHECK(data.numel() == bytes(p.inputs), "incorrect packed byte count");
    return p;
}

__device__ __forceinline__ bool fired(const uint8_t* data, int64_t bit) {
    return (data[bit >> 3] >> (bit & 7)) & 1;
}

// Return a row-major offset within the plane, or -1 for all zeros.
// Padding is outside the set of potential winners, even in all-zero tiles.
__device__ __forceinline__ int first_one(const uint8_t* data, int64_t plane,
                                        int y0, int x0, const Pool& p) {
    const int end_y = min(p.h, y0 + p.kh);
    const int end_x = min(p.w, x0 + p.kw);
    for (int y = max(0, y0); y < end_y; ++y) {
        for (int x = max(0, x0); x < end_x; ++x) {
            const int pos = y * p.w + x;
            if (fired(data, plane * p.in_plane + pos)) return pos;
        }
    }
    return -1;
}

__global__ void pool_forward(const uint8_t* data, uint8_t* out, Pool p) {
    const int lane = threadIdx.x % 32;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
    for (int64_t base = first; base < p.outputs; base += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = base + lane;
        bool active = false;
        if (i < p.outputs) {
            const int pos = i % p.out_plane;
            const int y0 = (pos / p.ow) * p.sy - p.py;
            const int x0 = (pos % p.ow) * p.sx - p.px;
            active = first_one(data, i / p.out_plane, y0, x0, p) >= 0;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, active);
        if (lane < 4 && lane * 8 < p.outputs - base)
            out[base / 8 + lane] = static_cast<uint8_t>(mask >> (lane * 8));
    }
}

// Gather into a unique input element per thread. Recomputing the first
// winner for covering windows avoids both a dense index map and atomics.
template <typename T>
__global__ void pool_backward(const uint8_t* data, const T* grad, T* dx, Pool p) {
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t i = first; i < p.inputs; i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t plane = i / p.in_plane;
        const int pos = i % p.in_plane;
        const int y = pos / p.w + p.py;
        const int x = pos % p.w + p.px;
        const int begin_y = y < p.kh ? 0 : 1 + (y - p.kh) / p.sy;
        const int begin_x = x < p.kw ? 0 : 1 + (x - p.kw) / p.sx;
        const bool active = fired(data, i);
        T sum = 0;
        for (int oy = begin_y; oy < p.oh && oy <= y / p.sy; ++oy) {
            const int y0 = oy * p.sy - p.py;
            for (int ox = begin_x; ox < p.ow && ox <= x / p.sx; ++ox) {
                const int x0 = ox * p.sx - p.px;
                // A zero can win only if it is the first valid element.
                const int first_valid = max(y0, 0) * p.w + max(x0, 0);
                if (!active && pos != first_valid) continue;
                const int hit = first_one(data, plane, y0, x0, p);
                if ((hit < 0 ? first_valid : hit) == pos)
                    sum += grad[plane * p.out_plane + oy * p.ow + ox];
            }
        }
        dx[i] = sum;
    }
}

int blocks(int64_t n) {
    return std::min<int64_t>((n - 1) / threads + 1, 65535);
}

}  // namespace

at::Tensor packed_max_pool2d_cuda(
    const at::Tensor& data, std::vector<int64_t> shape, std::vector<int64_t> kernel,
    std::vector<int64_t> stride, std::vector<int64_t> padding) {
    const auto p = geometry(data, shape, kernel, stride, padding);
    const c10::cuda::CUDAGuard guard(data.device());
    auto out = at::empty({bytes(p.outputs)}, data.options());
    if (!p.outputs) return out;
    const auto bits = data.contiguous();
    pool_forward<<<blocks(p.outputs), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        bits.data_ptr<uint8_t>(), out.data_ptr<uint8_t>(), p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor packed_max_pool2d_dx_cuda(
    const at::Tensor& data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride, std::vector<int64_t> padding) {
    const auto p = geometry(data, shape, kernel, stride, padding);
    TORCH_CHECK(grad.device() == data.device() && grad.layout() == at::kStrided &&
                grad.dim() == 4 && grad.size(0) == shape[0] && grad.size(1) == shape[1] &&
                grad.size(2) == p.oh && grad.size(3) == p.ow,
                "expected a matching NCHW pooling gradient on the same CUDA device");
    TORCH_CHECK(grad.scalar_type() == at::kFloat || grad.scalar_type() == at::kDouble,
                "expected float32 or float64 pooling gradient");
    const c10::cuda::CUDAGuard guard(data.device());
    auto out = at::empty(shape, grad.options());
    if (!p.inputs) return out;
    const auto bits = data.contiguous();
    const auto dy = grad.resolve_neg().contiguous();
    AT_DISPATCH_FLOATING_TYPES(grad.scalar_type(), "packed_max_pool2d_dx", [&] {
        pool_backward<scalar_t><<<blocks(p.inputs), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            bits.data_ptr<uint8_t>(), dy.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), p);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
