// SPDX-License-Identifier: Apache-2.0
#include "packed_conv_cuda.h"
#include "linear_dx.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>

#include "packed_conv_cifar.cuh"

namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

// Coordinates within a plane fit in int. Offsets between planes and bit
// addresses use int64_t, including for payloads with more than 2^31 spikes.
struct Conv {
    int n, ci, h, w, co, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    int ci_group, co_group, plane, out_plane, filter;
};

int checked_int(int64_t value, int minimum = 1) {
    TORCH_CHECK(value >= minimum && value <= INT_MAX,
                "invalid packed Conv2d dimension or parameter: ", value);
    return static_cast<int>(value);
}

int output_size(int input, int kernel, int stride, int pad, int dilation) {
    const int padded = checked_int(input + 2LL * pad);
    const int64_t effective = 1 + int64_t(kernel - 1) * dilation;
    TORCH_CHECK(padded >= effective, "kernel exceeds padded input");
    return (padded - effective) / stride + 1;
}

Conv geometry(const at::Tensor& data, const at::Tensor& operand,
              const std::vector<int64_t>& shape, const std::vector<int64_t>& kernel,
              const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
              const std::vector<int64_t>& dilation, int64_t groups, bool backward) {
    TORCH_CHECK(data.is_cuda() && data.device() == operand.device(),
                "packed Conv2d inputs must be on the same CUDA device");
    TORCH_CHECK(data.layout() == at::kStrided && data.scalar_type() == at::kByte &&
                data.dim() == 1, "expected flat uint8 payload");
    TORCH_CHECK(operand.layout() == at::kStrided && operand.scalar_type() == at::kFloat &&
                operand.dim() == 4, "expected 4D float32 weight or output gradient");
    TORCH_CHECK(shape.size() == 4 && kernel.size() == 2 && stride.size() == 2 &&
                padding.size() == 2 && dilation.size() == 2,
                "expected NCHW shape and two values per spatial parameter");
    Conv p{};
    p.n = checked_int(shape[0], 0);
    p.ci = checked_int(shape[1]);
    p.h = checked_int(shape[2]);
    p.w = checked_int(shape[3]);
    p.co = checked_int(operand.size(backward ? 1 : 0));
    TORCH_CHECK(groups > 0 && p.ci % groups == 0 && p.co % groups == 0,
                "groups must divide both channel counts");
    p.ci_group = p.ci / groups;
    p.co_group = p.co / groups;
    p.kh = checked_int(kernel[0]);
    p.kw = checked_int(kernel[1]);
    p.sy = checked_int(stride[0]);
    p.sx = checked_int(stride[1]);
    p.py = checked_int(padding[0], 0);
    p.px = checked_int(padding[1], 0);
    p.dy = checked_int(dilation[0]);
    p.dx = checked_int(dilation[1]);
    p.oh = output_size(p.h, p.kh, p.sy, p.py, p.dy);
    p.ow = output_size(p.w, p.kw, p.sx, p.px, p.dx);
    p.plane = checked_int(int64_t(p.h) * p.w);
    p.out_plane = checked_int(int64_t(p.oh) * p.ow);
    p.filter = checked_int(int64_t(p.ci_group) * checked_int(int64_t(p.kh) * p.kw));
    TORCH_CHECK(int64_t(p.n) * p.ci <= INT64_MAX / p.plane &&
                int64_t(p.n) * p.co <= INT64_MAX / p.out_plane, "Conv2d size overflow");
    const int64_t bits = int64_t(p.n) * p.ci * p.plane;
    TORCH_CHECK(data.numel() == bits / 8 + (bits % 8 != 0), "incorrect packed byte count");
    if (backward) {
        TORCH_CHECK(operand.size(0) == p.n && operand.size(2) == p.oh &&
                    operand.size(3) == p.ow, "incorrect Conv2d output gradient shape");
    } else {
        TORCH_CHECK(operand.size(1) == p.ci_group, "incorrect input channels per group");
    }
    return p;
}

__device__ __forceinline__ bool fired(const uint8_t* data, int64_t bit) {
    return (data[bit >> 3] >> (bit & 7)) & 1;
}

// Adjacent lanes visit adjacent output positions. Reuse each decoded spike
// across a register tile of output channels without crossing a group boundary.
template <int Tile, int K>
__global__ void conv_forward(const uint8_t* __restrict__ data,
                             const float* __restrict__ weight, float* __restrict__ out,
                             Conv p, int tiles_per_group, int64_t count) {
    const int kh = K ? K : p.kh;
    const int kw = K ? K : p.kw;
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < count;
         t += int64_t(gridDim.x) * blockDim.x) {
        const int pos = t % p.out_plane;
        const int64_t plane = t / p.out_plane;
        const int n = plane % p.n;
        const int tile = plane / p.n;
        const int group = tile / tiles_per_group;
        const int local = (tile % tiles_per_group) * Tile;
        const int oc = group * p.co_group + local;
        const int y0 = (pos / p.ow) * p.sy - p.py;
        const int x0 = (pos % p.ow) * p.sx - p.px;
        int64_t base = (int64_t(n) * p.ci + group * p.ci_group) * p.plane;
        float sum[Tile] = {};
        for (int c = 0; c < p.ci_group; ++c, base += p.plane) {
            #pragma unroll
            for (int r = 0; r < kh; ++r) {
                const int y = y0 + r * p.dy;
                if (unsigned(y) >= unsigned(p.h)) continue;
                #pragma unroll
                for (int s = 0; s < kw; ++s) {
                    const int x = x0 + s * p.dx;
                    if (unsigned(x) >= unsigned(p.w) || !fired(data, base + y * p.w + x))
                        continue;
                    const int tap = (c * kh + r) * kw + s;
                    #pragma unroll
                    for (int i = 0; i < Tile; ++i)
                        if (local + i < p.co_group)
                            sum[i] += weight[int64_t(oc + i) * p.filter + tap];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < Tile; ++i)
            if (local + i < p.co_group)
                out[(int64_t(n) * p.co + oc + i) * p.out_plane + pos] = sum[i];
    }
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int d = 16; d > 0; d /= 2)
        value += __shfl_down_sync(0xffffffffu, value, d);
    return value;
}

// A block owns one filter tap for Tile output channels. Partition the spatial
// plane first, then split the batch for small planes. No atomics or im2col.
template <int Tile>
__global__ void conv_dw(const uint8_t* __restrict__ data, const float* __restrict__ grad,
                        float* __restrict__ dw, Conv p, int tiles_per_group, int64_t count) {
    __shared__ float partial[Tile][kWarps];
    const int tid = threadIdx.x;
    const int batch_step = max(1, kThreads / p.out_plane);
    const int batch_start = tid / p.out_plane;
    for (int64_t t = blockIdx.x; t < count; t += gridDim.x) {
        const int tap = t % p.filter;
        const int tile = t / p.filter;
        const int group = tile / tiles_per_group;
        const int local = (tile % tiles_per_group) * Tile;
        const int oc = group * p.co_group + local;
        const int ic = group * p.ci_group + tap / (p.kh * p.kw);
        const int y0 = ((tap / p.kw) % p.kh) * p.dy - p.py;
        const int x0 = (tap % p.kw) * p.dx - p.px;
        float sum[Tile] = {};
        for (int64_t pos = tid % p.out_plane; batch_start < batch_step && pos < p.out_plane;
             pos += kThreads) {
            const int y = (int(pos) / p.ow) * p.sy + y0;
            const int x = (int(pos) % p.ow) * p.sx + x0;
            if (unsigned(y) >= unsigned(p.h) || unsigned(x) >= unsigned(p.w)) continue;
            for (int64_t n = batch_start; n < p.n; n += batch_step) {
                if (!fired(data, (n * p.ci + ic) * p.plane + y * p.w + x)) continue;
                #pragma unroll
                for (int i = 0; i < Tile; ++i)
                    if (local + i < p.co_group)
                        sum[i] += grad[(n * p.co + oc + i) * p.out_plane + pos];
            }
        }
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            const float total = warp_sum(sum[i]);
            if (tid % 32 == 0) partial[i][tid / 32] = total;
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int i = 0; i < Tile; ++i) {
                const float total = warp_sum(tid < kWarps ? partial[i][tid] : 0.f);
                if (tid == 0 && local + i < p.co_group)
                    dw[int64_t(oc + i) * p.filter + tap] = total;
            }
        }
        __syncthreads();
    }
}

template <int Tile>
void launch(const uint8_t* data, const float* operand, float* result, Conv p, bool backward) {
    const int tiles_per_group = (p.co_group - 1) / Tile + 1;
    const int tiles = (p.co / p.co_group) * tiles_per_group;
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    if (backward) {
        const int64_t count = int64_t(tiles) * p.filter;
        const int blocks = std::min<int64_t>(count, 65535);
        conv_dw<Tile><<<blocks, kThreads, 0, stream>>>(
            data, operand, result, p, tiles_per_group, count);
    } else {
        const int64_t count = int64_t(tiles) * p.n * p.out_plane;
        const int blocks = std::min<int64_t>((count - 1) / kThreads + 1, 65535);
        if (p.kh == 3 && p.kw == 3) {
            conv_forward<Tile, 3><<<blocks, kThreads, 0, stream>>>(
                data, operand, result, p, tiles_per_group, count);
        } else {
            conv_forward<Tile, 0><<<blocks, kThreads, 0, stream>>>(
                data, operand, result, p, tiles_per_group, count);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "packed_conv_tiles.cuh"
#include "packed_conv_extended.cuh"
#include "packed_conv_cifar_dw.cuh"

at::Tensor run(const at::Tensor& data, const at::Tensor& operand, Conv p, bool backward) {
    const c10::cuda::CUDAGuard guard(data.device());
    auto result = backward
        ? at::empty({p.co, p.ci_group, p.kh, p.kw}, operand.options())
        : at::empty({p.n, p.co, p.oh, p.ow}, operand.options());
    if (!p.n) {
        if (backward) result.zero_();
        return result;
    }
    const auto bits = data.contiguous();
    const auto values = operand.resolve_neg().contiguous();
    if (backward && cifar_dw::launch(bits.data_ptr<uint8_t>(), values.data_ptr<float>(),
                                    result.data_ptr<float>(), p))
        return result;
    if (!backward && snngrow::cifar::try_forward(
            bits.data_ptr<uint8_t>(), values.data_ptr<float>(), result.data_ptr<float>(),
            p, p.ci_group, c10::cuda::getCurrentCUDAStream()))
        return result;
    if (try_tiles(bits.data_ptr<uint8_t>(), values.data_ptr<float>(), result.data_ptr<float>(),
                  p, backward))
        return result;
    if (try_strips(bits.data_ptr<uint8_t>(), values.data_ptr<float>(), result.data_ptr<float>(),
                   p, backward))
        return result;
    // Keep enough independent reduction blocks for small filters and groups.
    auto kernel = p.co_group < 3 || (backward && result.numel() < 4096)
        ? launch<1> : launch<4>;
    kernel(bits.data_ptr<uint8_t>(), values.data_ptr<float>(), result.data_ptr<float>(),
           p, backward);
    return result;
}

// Backpropagation through a stride-two projection only needs the real
// product on the sampled grid. Write the two rows of every 2x4 tile once.
__global__ void scatter_projection(const float2* __restrict__ compact,
                                   float4* __restrict__ out, int count, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float2 v = compact[idx];
    const int dst = idx + idx / pairs * pairs;
    out[dst] = make_float4(v.x, 0.f, v.y, 0.f);
    out[dst + pairs] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// Compact NHWC product [N, 16, 256] -> NCHW [N, 256, 8, 8].
// One CTA transposes 32 channels. Each thread writes a 2 x 4 output
// rectangle, including the zeros skipped by a stride-two projection.
__global__ void scatter_4x4(const float* __restrict__ compact, float4* __restrict__ out) {
    __shared__ float tile[16][33];
    const int first = blockIdx.x * 32;
    const int n = first / 256, c0 = first % 256;
    const int tid = threadIdx.x, lane = tid % 32;
    #pragma unroll
    for (int pixel = tid / 32; pixel < 16; pixel += 8) {
        tile[pixel][lane] = compact[(n * 16 + pixel) * 256 + c0 + lane];
    }
    __syncthreads();
    const int channel = tid / 8, pair = tid % 8;
    const int dst = (first + channel) * 16 + (pair / 2) * 4 + pair % 2;
    out[dst] = make_float4(tile[2 * pair][channel], 0.f, tile[2 * pair + 1][channel], 0.f);
    out[dst + 2] = make_float4(0.f, 0.f, 0.f, 0.f);
}

}  // namespace

// The real-valued dInput of the last SEW stride-two transition is a
// 2304 x 512 times 512 x 2048 SGEMM. Keep [channel,tap,frame,pixel]
// order through the fold instead of materializing transposed columns.
namespace {
__global__ void sew_dx_fold(const float* __restrict__ columns, float2* __restrict__ out) {
    constexpr int pixels = 128 * 16;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = q / pixels, n = (q % pixels) / 16;
    const int y = (q / 4) % 4, x = q % 4;
    const float* v = columns + c * 9 * pixels + (q % pixels);
    const int dst = (n * 256 + c) * 32 + y * 8 + x;
    // Even positions have just the center tap. Odd positions see two
    // or four contributions. Visit them in ascending kernel row/column
    // order, preserving each FP32 rounding step and the bottom/right edge.
    const float center = v[4 * pixels];
    float right = x < 3 ? v[3 * pixels + 1] : 0.f;
    right = __fadd_rn(right, v[5 * pixels]);
    float bottom = y < 3 ? v[pixels + 4] : 0.f;
    bottom = __fadd_rn(bottom, v[7 * pixels]);
    float corner = x < 3 && y < 3 ? v[5] : 0.f;
    if (y < 3) corner = __fadd_rn(corner, v[2 * pixels + 4]);
    if (x < 3) corner = __fadd_rn(corner, v[6 * pixels + 1]);
    corner = __fadd_rn(corner, v[8 * pixels]);
    out[dst] = make_float2(center, right);
    out[dst + 4] = make_float2(bottom, corner);
}
}  // namespace

at::Tensor sew_dx_8x8_cuda(const at::Tensor& grad, const at::Tensor& weight) {
    TORCH_CHECK(grad.is_cuda() && grad.device() == weight.device() &&
                grad.layout() == at::kStrided && weight.layout() == at::kStrided &&
                grad.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat &&
                grad.is_contiguous() && weight.is_contiguous() && !grad.is_neg() && !weight.is_neg() &&
                grad.sizes() == at::IntArrayRef({128, 512, 4, 4}) &&
                weight.sizes() == at::IntArrayRef({512, 256, 3, 3}),
                "expected contiguous FP32 CUDA grad [128,512,4,4] and weight [512,256,3,3]");
    const c10::cuda::CUDAGuard guard(grad.device());
    const auto g = grad.permute({1, 0, 2, 3}).contiguous().view({512, 128 * 16});
    const auto taps = weight.view({512, 256 * 9}).t();
    const auto columns = packed_linear_dx_cuda(taps, g);
    auto dx = at::empty({128, 256, 8, 8}, grad.options());
    sew_dx_fold<<<256 * 128 * 16 / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        columns.data_ptr<float>(), reinterpret_cast<float2*>(dx.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

at::Tensor pointwise_4x4_dx_cuda(const at::Tensor& grad, const at::Tensor& weight) {
    TORCH_CHECK(grad.is_cuda() && grad.dim() == 4 && grad.is_contiguous() &&
                grad.size(0) >= 1 && grad.size(0) <= 256 && grad.size(1) == 512 &&
                grad.size(2) == 4 && grad.size(3) == 4 &&
                weight.dim() == 4 && weight.size(1) == 256,
                "expected NCHW [1..256,512,4,4] and a 256-channel projection");
    const c10::cuda::CUDAGuard guard(grad.device());
    // Pack only the real-valued derivative. One cuBLAS SGEMM replaces N
    // narrow GEMMs. The packed forward activation never enters this path.
    auto pixels = grad.contiguous(at::MemoryFormat::ChannelsLast);
    auto compact = pointwise_dx_cuda(pixels, weight);
    auto dx = at::empty({grad.size(0), 256, 8, 8}, grad.options());
    scatter_4x4<<<grad.size(0) * 8, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        compact.data_ptr<float>(), reinterpret_cast<float4*>(dx.data_ptr<float>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

at::Tensor pointwise_stride2_dx_cuda(const at::Tensor& grad, const at::Tensor& weight) {
    TORCH_CHECK(grad.is_cuda() && grad.dim() == 4 && grad.is_contiguous() &&
                grad.size(3) % 2 == 0 && grad.size(3) <= INT_MAX &&
                weight.dim() == 4 && weight.size(1) > 0 &&
                grad.size(0) <= INT_MAX / weight.size(1) / std::max<int64_t>(1, grad.size(2))
                    / std::max<int64_t>(1, grad.size(3)),
                "stride-two projection requires a compact NCHW gradient with even width");
    const c10::cuda::CUDAGuard guard(grad.device());
    // The cuBLAS helper also validates dtype, channel counts and kernel shape.
    auto compact = pointwise_dx_cuda(grad, weight).contiguous();
    auto dx = at::empty({grad.size(0), weight.size(1), 2 * grad.size(2), 2 * grad.size(3)},
                        grad.options());
    const int count = compact.numel() / 2;
    if (count) {
        scatter_projection<<<(count + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const float2*>(compact.data_ptr<float>()),
            reinterpret_cast<float4*>(dx.data_ptr<float>()), count, grad.size(3) / 2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return dx;
}

at::Tensor packed_conv2d_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups) {
    TORCH_CHECK(weight.dim() == 4, "expected 4D OIHW weight");
    auto p = geometry(data, weight, shape, {weight.size(2), weight.size(3)},
                      stride, padding, dilation, groups, false);
    return run(data, weight, p, false);
}

at::Tensor packed_conv2d_dw_cuda(
    const at::Tensor& data, const at::Tensor& grad, std::vector<int64_t> shape,
    std::vector<int64_t> kernel, std::vector<int64_t> stride,
    std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups) {
    auto p = geometry(data, grad, shape, kernel, stride, padding, dilation, groups, true);
    return run(data, grad, p, true);
}
