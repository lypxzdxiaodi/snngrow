// SPDX-License-Identifier: Apache-2.0
#include "packed_amp_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <cutlass/gemm_coord.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>

#include "packed_linear_forward.cuh"
#include "packed_conv_cifar.cuh"

namespace {

constexpr int kThreads = 128;
#include "packed_conv_channels.cuh"

using Warp = cutlass::gemm::GemmShape<4, 32, 32>;
using Block = cutlass::gemm::GemmShape<Warp::kM * (kThreads / 32), Warp::kN, Warp::kK>;

// The shared CUTLASS warp schedule consumes four weights per lane. Load
// eight bytes at once, then widen them in registers before gated addition.
template <typename Scalar>
struct alignas(8) AmpQuartet {
    cutlass::Array<Scalar, 4, true> values;

    __device__ __forceinline__ operator float4() const {
        return make_float4(float(values[0]), float(values[1]), float(values[2]), float(values[3]));
    }
};

void check_operands(const at::Tensor& data, const at::Tensor& weight, int rank) {
    TORCH_CHECK(data.is_cuda() && data.device() == weight.device(),
                "packed AMP operands must be on the same CUDA device");
    TORCH_CHECK(data.scalar_type() == at::kByte && data.layout() == at::kStrided &&
                data.dim() == 1, "expected flat strided uint8 payload");
    TORCH_CHECK((weight.scalar_type() == at::kHalf || weight.scalar_type() == at::kBFloat16) &&
                weight.layout() == at::kStrided && weight.dim() == rank,
                "expected strided ", rank, "-D FP16 or BF16 weight");
}

void check_size(const at::Tensor& data, int64_t rows, int64_t columns) {
    TORCH_CHECK(rows >= 0 && (!rows || columns <= INT64_MAX / rows),
                "invalid packed AMP shape");
    const int64_t count = rows * columns;
    TORCH_CHECK(data.numel() == count / 8 + (count % 8 != 0), "incorrect packed byte count");
}

// A 32-bit reduction tile can start anywhere inside a byte. Tail gates
// outside the current row have zero weights in shared memory.
__device__ __forceinline__ uint32_t load_gates(const uint8_t* data, int64_t start,
                                               int64_t bytes) {
    const int shift = start & 7;
    const int64_t first = start >> 3;
    uint32_t word = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (first + i < bytes) word |= uint32_t(data[first + i]) << (8 * i);
    if (!shift) return word;
    const uint32_t high = first + 4 < bytes ? data[first + 4] : 0;
    return __funnelshift_r(word, high, shift);
}

// Four warps share the same 32x32 tile of low-precision weights. Widen
// each element once, then broadcast it across 16 independent input rows.
template <typename Scalar>
__global__ void linear_amp(const uint8_t* __restrict__ data, const Scalar* __restrict__ weight,
                           float* __restrict__ out, int64_t m, int64_t n, int64_t k,
                           int64_t bytes) {
    __shared__ float tile[Block::kN][Block::kK + 1];
    __shared__ uint32_t masks[Block::kM];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (int64_t y = blockIdx.y * Block::kM; y < m; y += gridDim.y * Block::kM) {
        for (int64_t x = blockIdx.x * Block::kN; x < n; x += gridDim.x * Block::kN) {
            float sum[Warp::kM] = {};
            for (int64_t z = 0; z < k; z += Block::kK) {
                if (tid < Block::kM)
                    masks[tid] = y + tid < m ? load_gates(data, (y + tid) * k + z, bytes) : 0;
                #pragma unroll
                for (int i = warp; i < Block::kN; i += kThreads / 32) {
                    tile[i][lane] = (x + i < n && z + lane < k)
                        ? float(weight[(x + i) * k + z + lane]) : 0.f;
                }
                __syncthreads();
                uint32_t gates[Warp::kM];
                #pragma unroll
                for (int r = 0; r < Warp::kM; ++r) gates[r] = masks[warp * Warp::kM + r];
                #pragma unroll 8
                for (int q = 0; q < Block::kK; ++q) {
                    const float value = tile[lane][q];
                    #pragma unroll
                    for (int r = 0; r < Warp::kM; ++r)
                        if (gates[r] & (1u << q)) sum[r] += value;
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < Warp::kM; ++r) {
                const int64_t row = y + warp * Warp::kM + r;
                if (row < m && x + lane < n) out[row * n + x + lane] = sum[r];
            }
        }
    }
}

struct Geometry {
    int n, ci, co, h, w, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    int inputs, outputs, tiles, filter;
};

template <typename Row, int V, typename Scalar>
void amp_channel_tile(const uint8_t* data, const Scalar* weight, float* out, Geometry p,
                      cudaStream_t stream) {
    const dim3 grid(p.h * p.w / (kThreads * V), p.co / kChannelBlock, p.n);
    channel_forward<Row, V><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const Row*>(data), weight, reinterpret_cast<Pixels<V>*>(out), p);
}

// Match the existing 4-channel kernels. Each low-precision filter element
// is widened once per block, independently of how many spikes read it.
bool can_tile_channels(const uint8_t* bits, Geometry p) {
    return (p.w == 16 || p.w == 32) && p.h % 16 == 0 &&
           p.kh == 3 && p.kw == 3 && p.sy == 1 && p.sx == 1 &&
           p.py == 1 && p.px == 1 && p.dy == 1 && p.dx == 1 &&
           p.inputs == p.ci && p.ci <= kMaxChannelInputs &&
           p.co % kChannelBlock == 0 && p.co <= 65535 && p.n <= 65535 &&
           int64_t(p.n) * p.co * p.h * p.w <= INT_MAX &&
           int64_t(p.n) * p.ci * p.h <= INT_MAX &&
           reinterpret_cast<uintptr_t>(bits) % (p.w / 8) == 0;
}

int dimension(int64_t value, int minimum = 1) {
    TORCH_CHECK(value >= minimum && value <= INT_MAX, "invalid packed AMP Conv2d dimension");
    return static_cast<int>(value);
}

int spatial(int size, int kernel, int stride, int pad, int dilation) {
    const int padded = dimension(size + 2LL * pad);
    const int64_t extent = int64_t(kernel - 1) * dilation + 1;
    TORCH_CHECK(extent <= padded, "kernel exceeds padded input");
    return (padded - extent) / stride + 1;
}

// Four adjacent output channels share a decoded spike. Each block stages
// a bounded portion of the filter in FP32, including for grouped kernels.
// Index spikes in their original bit stream, with no im2col transformation.
template <typename Scalar>
__global__ void conv_amp(const uint8_t* __restrict__ data, const Scalar* __restrict__ weight,
                         float* __restrict__ out, Geometry p, int64_t blocks) {
    constexpr int chunk = 32;
    __shared__ float4 filter[chunk];
    const int tid = threadIdx.x;
    const int plane = p.oh * p.ow;
    const int spatial_blocks = (plane - 1) / kThreads + 1;
    for (int64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
        const int pos = (block % spatial_blocks) * kThreads + tid;
        const int64_t outer = block / spatial_blocks;
        const int local = (outer % p.tiles) * 4;
        const int group = (outer / p.tiles) % (p.ci / p.inputs);
        const int n = outer / (int64_t(p.tiles) * (p.ci / p.inputs));
        const int oc = group * p.outputs + local;
        const int ic = n * p.ci + group * p.inputs;
        const int y0 = pos < plane ? pos / p.ow * p.sy - p.py : 0;
        const int x0 = pos < plane ? pos % p.ow * p.sx - p.px : 0;
        float sum[4] = {};
        for (int64_t base = 0; base < p.filter; base += chunk) {
            if (tid < chunk) {
                float f[4] = {};
                #pragma unroll
                for (int o = 0; o < 4; ++o) {
                    if (local + o < p.outputs && base + tid < p.filter)
                        f[o] = float(weight[int64_t(oc + o) * p.filter + base + tid]);
                }
                filter[tid] = make_float4(f[0], f[1], f[2], f[3]);
            }
            __syncthreads();
            if (pos < plane) {
                const int count = p.filter - base < chunk ? int(p.filter - base) : chunk;
                int channel = base / (p.kh * p.kw);
                int r = (base / p.kw) % p.kh;
                int s = base % p.kw;
                #pragma unroll 4
                for (int i = 0; i < count; ++i) {
                    const int y = y0 + r * p.dy;
                    const int x = x0 + s * p.dx;
                    if (unsigned(y) < unsigned(p.h) && unsigned(x) < unsigned(p.w)) {
                        const int64_t bit = ((int64_t(ic + channel) * p.h + y) * p.w + x);
                        const float4 f = filter[i];
                        if (data[bit >> 3] & (1u << (bit & 7))) {
                            sum[0] += f.x;
                            sum[1] += f.y;
                            sum[2] += f.z;
                            sum[3] += f.w;
                        }
                    }
                    if (++s == p.kw) {
                        s = 0;
                        if (++r == p.kh) {
                            r = 0;
                            ++channel;
                        }
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int o = 0; o < 4; ++o)
            if (pos < plane && local + o < p.outputs)
                out[(int64_t(n) * p.co + oc + o) * plane + pos] = sum[o];
    }
}

}  // namespace

at::Tensor packed_linear_amp_cuda(const at::Tensor& data, const at::Tensor& weight,
                                  int64_t rows) {
    check_operands(data, weight, 2);
    const int64_t n = weight.size(0), k = weight.size(1);
    check_size(data, rows, k);
    const c10::cuda::CUDAGuard guard(data.device());
    auto result = at::empty({rows, n}, weight.options().dtype(at::kFloat));
    if (!result.numel()) return result;
    if (!k) return result.zero_();
    const auto bits = data.contiguous();
    const auto w = weight.resolve_neg().contiguous();
    const dim3 grid(std::min<int64_t>(65535, (n - 1) / Block::kN + 1),
                    std::min<int64_t>(65535, (rows - 1) / Block::kM + 1));
    const auto stream = c10::cuda::getCurrentCUDAStream();
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        using Vec = AmpQuartet<T>;
        static_assert(sizeof(Vec) == 4 * sizeof(T), "expected four tightly packed weights");
        if (rows <= INT_MAX / k && n <= INT_MAX / k && rows <= INT_MAX / n &&
            reinterpret_cast<uintptr_t>(bits.data_ptr<uint8_t>()) % alignof(uint32_t) == 0 &&
            reinterpret_cast<uintptr_t>(w.data_ptr<T>()) % alignof(Vec) == 0 &&
            snngrow::linear_tiles::try_forward(
                reinterpret_cast<const uint32_t*>(bits.data_ptr<uint8_t>()),
                reinterpret_cast<const Vec*>(w.data_ptr<T>()), result.data_ptr<float>(),
                rows, n, k, stream))
            return;
        linear_amp<T><<<grid, kThreads, 0, stream>>>(
            bits.data_ptr<uint8_t>(), w.data_ptr<T>(), result.data_ptr<float>(),
            rows, n, k, bits.numel());
    };
    if (w.scalar_type() == at::kHalf) launch(at::Half{});
    else launch(at::BFloat16{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

at::Tensor packed_conv2d_amp_cuda(
    const at::Tensor& data, const at::Tensor& weight, std::vector<int64_t> shape,
    std::vector<int64_t> stride, std::vector<int64_t> padding,
    std::vector<int64_t> dilation, int64_t groups) {
    check_operands(data, weight, 4);
    TORCH_CHECK(shape.size() == 4 && stride.size() == 2 && padding.size() == 2 &&
                dilation.size() == 2, "expected NCHW shape and spatial pairs");
    Geometry p{};
    p.n = dimension(shape[0], 0);
    p.ci = dimension(shape[1]);
    p.h = dimension(shape[2]);
    p.w = dimension(shape[3]);
    p.co = dimension(weight.size(0));
    p.inputs = dimension(weight.size(1));
    TORCH_CHECK(groups > 0 && p.co % groups == 0 && p.ci % groups == 0 &&
                p.inputs == p.ci / groups, "incompatible grouped AMP convolution");
    p.outputs = p.co / groups;
    p.tiles = (p.outputs - 1) / 4 + 1;
    p.kh = dimension(weight.size(2));
    p.kw = dimension(weight.size(3));
    p.filter = dimension(int64_t(p.inputs) * dimension(int64_t(p.kh) * p.kw));
    p.sy = dimension(stride[0]);
    p.sx = dimension(stride[1]);
    p.py = dimension(padding[0], 0);
    p.px = dimension(padding[1], 0);
    p.dy = dimension(dilation[0]);
    p.dx = dimension(dilation[1]);
    p.oh = spatial(p.h, p.kh, p.sy, p.py, p.dy);
    p.ow = spatial(p.w, p.kw, p.sx, p.px, p.dx);
    const int plane = dimension(int64_t(p.oh) * p.ow);
    const int inputs = dimension(int64_t(p.n) * p.ci, 0);
    check_size(data, inputs, int64_t(p.h) * p.w);
    const c10::cuda::CUDAGuard guard(data.device());
    auto result = at::empty({p.n, p.co, p.oh, p.ow}, weight.options().dtype(at::kFloat));
    if (!p.n) return result;
    const int64_t blocks = int64_t(p.n) * groups * p.tiles * ((plane - 1) / kThreads + 1);
    const auto bits = data.contiguous();
    const auto w = weight.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        if (snngrow::cifar::try_forward(bits.data_ptr<uint8_t>(), w.data_ptr<T>(),
                                        result.data_ptr<float>(), p, p.inputs, stream))
            return;
        if (can_tile_channels(bits.data_ptr<uint8_t>(), p)) {
            if (p.w == 16)
                amp_channel_tile<uint16_t, 1>(bits.data_ptr<uint8_t>(), w.data_ptr<T>(),
                                              result.data_ptr<float>(), p, stream);
            else
                amp_channel_tile<uint32_t, 4>(bits.data_ptr<uint8_t>(), w.data_ptr<T>(),
                                              result.data_ptr<float>(), p, stream);
            return;
        }
        conv_amp<T><<<std::min<int64_t>(65535, blocks), kThreads, 0, stream>>>(
            bits.data_ptr<uint8_t>(), w.data_ptr<T>(), result.data_ptr<float>(), p, blocks);
    };
    if (w.scalar_type() == at::kHalf) launch(at::Half{});
    else launch(at::BFloat16{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}
