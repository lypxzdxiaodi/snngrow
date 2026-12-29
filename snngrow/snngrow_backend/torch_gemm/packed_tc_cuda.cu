// SPDX-License-Identifier: Apache-2.0
#include "packed_tc_cuda.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/arch/mma.h>
#include <cutlass/arch/mma_sm80.h>
#include <cutlass/array.h>
#include <cutlass/gemm_coord.h>
#include <algorithm>
#include <climits>
#include <type_traits>

namespace {
struct PackedSources {
    const uint8_t* ptr[3];
    int terms;
};

template<class T>
using SpikeMma = cutlass::arch::Mma<cutlass::gemm::GemmShape<16, 8, 16>,
    32, T, cutlass::layout::RowMajor, T, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, cutlass::arch::OpMultiplyAdd>;

#include "packed_tc_dw.cuh"

// Each lane starts with 32 spatial bits for one channel. Swap one
// address bit at a time until it holds 32 channels for one pixel.
__device__ __forceinline__ unsigned transpose_bits(unsigned v, int lane) {
    #pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        const unsigned mask = 0xffffffffu / ((1u << k) + 1);
        const unsigned other = __shfl_xor_sync(0xffffffffu, v, k);
        v = (lane & k) ? (v & ~mask) | ((other >> k) & mask)
                       : (v & mask) | ((other & mask) << k);
    }
    return v;
}

// Keep a single stream at one bit. For ADD, carry-save addition occurs
// before the transpose. Two bits describe the exact count 0..3.
template<int W, bool Multi>
__global__ void pack_channel_tiles(PackedSources src, void* tiles, int ci) {
    constexpr int pixels = W * W, padded = (W + 2) * (W + 2);
    const int lane = threadIdx.x % 32;
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= (ci / 32) * pixels) return;
    const int group = pos / pixels, pix = pos % pixels;
    const int idx = ((blockIdx.y * ci + group * 32 + lane) * pixels + pix) / 32;
    unsigned lo = reinterpret_cast<const unsigned*>(src.ptr[0])[idx], hi = 0;
    if constexpr (Multi) {
        unsigned b = reinterpret_cast<const unsigned*>(src.ptr[1])[idx];
        unsigned c = src.terms == 3 ? reinterpret_cast<const unsigned*>(src.ptr[2])[idx] : 0;
        hi = (lo & b) | ((lo ^ b) & c);
        lo ^= b ^ c;
        hi = transpose_bits(hi, lane);
    }
    lo = transpose_bits(lo, lane);
    int dst = (blockIdx.y * (ci / 16) + group * 2) * padded
              + (pix / W + 1) * (W + 2) + pix % W + 1;
    if constexpr (Multi) {
        auto* p = static_cast<unsigned*>(tiles) + dst;
        p[0] = (lo & 65535u) | (hi << 16);
        p[padded] = (lo >> 16) | (hi & 0xffff0000u);
    } else {
        auto* p = static_cast<uint16_t*>(tiles) + dst;
        p[0] = uint16_t(lo);
        p[padded] = uint16_t(lo >> 16);
    }
}

// Two bit decisions become one pair in the MMA fragment. There is no
// floating-point activation tensor and no global im2col workspace.
template<class T, bool Multi>
__device__ __forceinline__ unsigned pair_bits(unsigned v) {
    constexpr bool half = std::is_same<T, cutlass::half_t>::value;
    constexpr unsigned one = half ? 0x3c00u : 0x3f80u;
    const unsigned low = (v & 1u) | ((v & 2u) << 15);
    if constexpr (!Multi) return low * one;
    const unsigned high = ((v >> 16) & 1u) | ((v >> 1) & 0x10000u);
    return (high << 14) | ((low & ~high) * one)
           | ((low & high) << (half ? 9 : 6));
}

template<class T, int W, int S, bool Multi, int K>
__global__ void gate_mma(const void* __restrict__ tiles, const unsigned* __restrict__ weight,
                         float* __restrict__ out, int ci, int co) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Mma = SpikeMma<T>;
    using Word = std::conditional_t<Multi, unsigned, uint16_t>;
    constexpr int ow = W / S, pixels = ow * ow, padded = (W + 2) * (W + 2);
    constexpr int cols = pixels == 16 ? 2 : 4;
    const int lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const int filter = blockIdx.y * 64 + (threadIdx.x / 32) * 32;
    const int start = blockIdx.x * (cols * 8);
    const int n = blockIdx.z;
    const Word* input = static_cast<const Word*>(tiles) + n * (ci / 16) * padded;
    typename Mma::FragmentC accum[2][cols];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < cols; ++j)
            accum[i][j].clear();

    for (int ch = 0; ch < ci / 16; ++ch) {
        #pragma unroll 3
        for (int tap = 0; tap < K * K; ++tap) {
            typename Mma::FragmentA a[2];
            typename Mma::FragmentB b[cols];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                auto* f = reinterpret_cast<unsigned*>(&a[i]);
                // Each lane loads its full 16x8x16 A fragment at once.
                const int tile = (filter / 16 + i) * (ci / 16) + ch;
                const uint4 v = reinterpret_cast<const uint4*>(weight)[(tile * K * K + tap) * 32 + lane];
                f[0] = v.x;
                f[1] = v.y;
                f[2] = v.z;
                f[3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < cols; ++j) {
                const int p = start + j * 8 + row;
                // 1x1 projections read the center of the same padded 3x3 tile.
                constexpr int offset = K == 1 ? 1 : 0;
                const int pos = (p / ow * S + tap / K + offset) * (W + 2)
                                + p % ow * S + tap % K + offset;
                const unsigned mask = unsigned(input[ch * padded + pos]) >> (pair * 2);
                auto* f = reinterpret_cast<unsigned*>(&b[j]);
                f[0] = pair_bits<T, Multi>(mask);
                f[1] = pair_bits<T, Multi>(mask >> 8);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < cols; ++j)
                    Mma{}(accum[i][j], a[i], b[j], accum[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < cols; ++j) {
            auto& f = accum[i][j];
            const int idx = ((n * co + filter + 16 * i + row) * pixels + start + 8 * j) / 2 + pair;
            reinterpret_cast<float2*>(out)[idx] = make_float2(f[0], f[1]);
            reinterpret_cast<float2*>(out)[idx + 4 * pixels] = make_float2(f[2], f[3]);
        }
    }
#else
    asm volatile("trap;");
#endif
}

template<int W, bool Multi>
at::Tensor make_tiles(PackedSources src, at::TensorOptions options,
                      int n, int ci, cudaStream_t stream) {
    auto tiles = at::zeros({n, ci / 16, W + 2, W + 2},
                           options.dtype(Multi ? at::kInt : at::kShort));
    const dim3 grid((ci / 32 * W * W + 127) / 128, n);
    pack_channel_tiles<W, Multi><<<grid, 128, 0, stream>>>(src, tiles.data_ptr(), ci);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return tiles;
}

template<class T, int W, int S, bool Multi, int K>
void launch_forward(const at::Tensor& tiles, const at::Tensor& weight, at::Tensor& output,
                    int n, int ci, int co, cudaStream_t stream) {
    constexpr int pixels = (W / S) * (W / S);
    // Reorder OHWI into [filter tile, input tile, tap, lane, K8, O8, pair].
    auto fragments = weight.permute({0, 2, 3, 1})
        .view({co / 16, 2, 8, K * K, ci / 16, 2, 4, 2})
        .permute({0, 4, 3, 2, 6, 5, 1, 7}).contiguous();
    gate_mma<T, W, S, Multi, K><<<dim3((pixels + 31) / 32, co / 64, n), 64, 0, stream>>>(
        tiles.data_ptr(), static_cast<const unsigned*>(fragments.data_ptr()),
        output.data_ptr<float>(), ci, co);
}

template<class T, int W, int S>
at::Tensor run_tile(PackedSources src, at::Tensor x, int n, int ci, int co, bool dw,
                    const at::Tensor& shared) {
    const auto options = x.options().dtype(at::kFloat);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (dw) {
        auto out = at::empty({co, ci, 3, 3}, options);
        launch_dw<T, W, S>(src, static_cast<const T*>(x.data_ptr()),
                            out.data_ptr<float>(), n, ci, co, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    auto out = at::empty({n, co, W / S, W / S}, options);
    if (src.terms == 1) {
        auto tiles = make_tiles<W, false>(src, options, n, ci, stream);
        launch_forward<T, W, S, false, 3>(tiles, x, out, n, ci, co, stream);
    } else {
        auto tiles = shared.defined() ? shared : make_tiles<W, true>(src, options, n, ci, stream);
        if (x.size(2) == 1)
            launch_forward<T, W, S, true, 1>(tiles, x, out, n, ci, co, stream);
        else
            launch_forward<T, W, S, true, 3>(tiles, x, out, n, ci, co, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template<class T, int W>
at::Tensor run_stride(PackedSources src, at::Tensor x, int n, int ci, int co,
                      int stride, bool dw, const at::Tensor& shared) {
    if (stride == 1) return run_tile<T, W, 1>(src, x, n, ci, co, dw, shared);
    return run_tile<T, W, 2>(src, x, n, ci, co, dw, shared);
}

template<class T>
at::Tensor run_width(PackedSources src, at::Tensor x, int n, int ci, int co,
                     int w, int stride, bool dw, const at::Tensor& shared = {}) {
    if (w == 32) return run_stride<T, 32>(src, x, n, ci, co, stride, dw, shared);
    if (w == 16) return run_stride<T, 16>(src, x, n, ci, co, stride, dw, shared);
    return run_stride<T, 8>(src, x, n, ci, co, stride, dw, shared);
}

void check_numeric(const at::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.layout() == at::kStrided && t.dim() == 4 &&
                (t.scalar_type() == at::kHalf || t.scalar_type() == at::kBFloat16),
                "Tensor Core convolution requires a rank-4 CUDA FP16 or BF16 operand");
}

PackedSources read_sources(std::vector<at::Tensor>& data, at::Device device,
                           int n, int ci, int w) {
    PackedSources src{};
    src.terms = int(data.size());
    for (int i = 0; i < src.terms; ++i) {
        auto& t = data[i];
        TORCH_CHECK(t.device() == device && t.scalar_type() == at::kByte &&
                    t.dim() == 1 && t.layout() == at::kStrided &&
                    t.numel() == n * ci * w * w / 8, "invalid packed input");
        t = t.resolve_neg().contiguous();
        if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 4) t = t.clone();
        src.ptr[i] = t.data_ptr<uint8_t>();
    }
    return src;
}

} // namespace

at::Tensor packed_tc_cuda(std::vector<at::Tensor> data, const at::Tensor& operand,
                          std::vector<int64_t> shape, int64_t stride, bool dw) {
    check_numeric(operand);
    TORCH_CHECK(!data.empty() && data.size() <= 3 && shape.size() == 4 &&
                shape[0] > 0 && shape[0] <= 65535 && shape[2] == shape[3] &&
                (shape[2] == 8 || shape[2] == 16 || shape[2] == 32) &&
                (stride == 1 || stride == 2), "invalid Tensor Core input geometry");
    const int64_t ci = shape[1], co = operand.size(dw ? 1 : 0);
    const int n = shape[0], w = shape[2], ow = w / stride;
    TORCH_CHECK(ci > 0 && co > 0 && ci % 64 == 0 && co % 64 == 0 &&
                ci <= 1024 && co <= 1024 && n * ci * w * w <= INT_MAX &&
                n * co * ow * ow <= INT_MAX, "invalid Tensor Core channel or batch size");
    TORCH_CHECK(operand.size(0) == (dw ? n : co) && operand.size(1) == (dw ? co : ci) &&
                operand.size(2) == (dw ? ow : 3) && operand.size(3) == (dw ? ow : 3),
                "incorrect Tensor Core weight or gradient shape");
    const c10::cuda::CUDAGuard guard(operand.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    auto src = read_sources(data, operand.device(), n, ci, w);
    auto x = operand.resolve_neg().contiguous(dw ? at::MemoryFormat::Contiguous :
                                                  at::MemoryFormat::ChannelsLast);
    if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 4) x = x.clone();
    if (x.scalar_type() == at::kHalf)
        return run_width<cutlass::half_t>(src, x, n, ci, co, w, stride, dw);
    return run_width<cutlass::bfloat16_t>(src, x, n, ci, co, w, stride, dw);
}

// One int32 holds the low and carry bit planes for 16 input channels.
// The physical zero border serves both convolution and projection consumers.
at::Tensor packed_tc_tiles_cuda(std::vector<at::Tensor> data, std::vector<int64_t> shape) {
    TORCH_CHECK((data.size() == 2 || data.size() == 3) && data[0].is_cuda() &&
                shape.size() == 4 && shape[0] > 0 && shape[0] <= 65535 &&
                shape[1] > 0 && shape[1] <= 1024 && shape[1] % 64 == 0 &&
                shape[2] == shape[3] && (shape[2] == 8 || shape[2] == 16 || shape[2] == 32) &&
                shape[0] * shape[1] * shape[2] * shape[3] <= INT_MAX,
                "invalid Tensor Core multi-stream tile input");
    const int n = shape[0], ci = shape[1], w = shape[2];
    const c10::cuda::CUDAGuard guard(data[0].device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    auto src = read_sources(data, data[0].device(), n, ci, w);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto opts = data[0].options();
    if (w == 32) return make_tiles<32, true>(src, opts, n, ci, stream);
    if (w == 16) return make_tiles<16, true>(src, opts, n, ci, stream);
    return make_tiles<8, true>(src, opts, n, ci, stream);
}

at::Tensor packed_tc_from_tiles_cuda(const at::Tensor& tiles, const at::Tensor& weight,
                                     int64_t stride) {
    check_numeric(weight);
    TORCH_CHECK(tiles.device() == weight.device() && tiles.layout() == at::kStrided &&
                tiles.scalar_type() == at::kInt && tiles.dim() == 4 &&
                tiles.size(0) > 0 && tiles.size(0) <= 65535 &&
                tiles.size(1) > 0 && tiles.size(1) <= 64 && tiles.size(1) % 4 == 0 &&
                tiles.size(2) == tiles.size(3) &&
                (tiles.size(2) == 10 || tiles.size(2) == 18 || tiles.size(2) == 34) &&
                (stride == 1 || stride == 2), "invalid Tensor Core channel tiles or stride");
    const int n = tiles.size(0), ci = tiles.size(1) * 16, w = tiles.size(2) - 2, ow = w / stride;
    const int64_t co = weight.size(0);
    TORCH_CHECK(co > 0 && co <= 1024 && co % 64 == 0 &&
                weight.size(1) == ci && weight.size(2) == weight.size(3) &&
                (weight.size(2) == 1 || weight.size(2) == 3) &&
                int64_t(n) * ci * w * w <= INT_MAX && n * co * ow * ow <= INT_MAX,
                "invalid Tensor Core tile weight or batch size");
    const c10::cuda::CUDAGuard guard(weight.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    auto t = tiles.resolve_neg().contiguous();
    auto x = weight.resolve_neg().contiguous(at::MemoryFormat::ChannelsLast);
    if (x.scalar_type() == at::kHalf)
        return run_width<cutlass::half_t>({}, x, n, ci, co, w, stride, false, t);
    return run_width<cutlass::bfloat16_t>({}, x, n, ci, co, w, stride, false, t);
}

// dInput for a 1x1 projection is a product of two numeric tensors.
// [N,H,W,O] and [O,I] are column-major [O,NHW] and [I,O] to cuBLAS.
at::Tensor packed_tc_point_dx_cuda(const at::Tensor& grad, const at::Tensor& weight) {
    check_numeric(grad);
    check_numeric(weight);
    TORCH_CHECK(grad.device() == weight.device() && grad.scalar_type() == weight.scalar_type() &&
                weight.size(0) == grad.size(1) && weight.size(2) == 1 && weight.size(3) == 1 &&
                weight.numel() && grad.numel() && grad.numel() <= INT_MAX &&
                weight.numel() <= INT_MAX, "invalid 1x1 dInput operands");
    const c10::cuda::CUDAGuard guard(weight.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    const int ci = weight.size(1), co = weight.size(0), rows = grad.numel() / co;
    auto g = grad.resolve_neg().contiguous(at::MemoryFormat::ChannelsLast);
    auto w = weight.resolve_neg().contiguous();
    auto out = at::empty({grad.size(0), grad.size(2), grad.size(3), ci},
                         grad.options().dtype(at::kFloat));
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    at::cuda::blas::PointerModeGuard mode(handle, CUBLAS_POINTER_MODE_HOST);
    const float alpha = 1.f, beta = 0.f;
    const auto type = w.scalar_type() == at::kHalf ? CUDA_R_16F : CUDA_R_16BF;
    TORCH_CUDABLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
        ci, rows, co, &alpha, w.data_ptr(), type, ci, g.data_ptr(), type, co,
        &beta, out.data_ptr(), CUDA_R_32F, ci, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return out.permute({0, 3, 1, 2});
}

#include "packed_tc_if.cuh"

#include "packed_tc_channel_if.cuh"

namespace {
template <class T, int W>
at::Tensor channel_hidden(const at::Tensor& tiles, const at::Tensor& operand,
                          int n, int ci, int co, bool dw) {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto opts = operand.options().dtype(at::kFloat);
    if (dw) {
        auto out = at::empty({co, ci, 3, 3}, opts);
        PackedSources src{};
        src.ptr[0] = static_cast<const uint8_t*>(tiles.data_ptr());
        src.terms = tiles.scalar_type() == at::kShort ? 1 : 2;
        launch_dw<T, W, 1, true>(src, static_cast<const T*>(operand.data_ptr()),
                                  out.data_ptr<float>(), n, ci, co, stream);
        return out;
    }
    auto out = at::empty({n, co, W, W}, opts);
    launch_forward<T, W, 1, false, 3>(tiles, operand, out, n, ci, co, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <class T>
at::Tensor channel_width(const at::Tensor& tiles, const at::Tensor& x,
                         int n, int ci, int co, int w, bool dw) {
    if (w == 32) return channel_hidden<T, 32>(tiles, x, n, ci, co, dw);
    if (w == 16) return channel_hidden<T, 16>(tiles, x, n, ci, co, dw);
    return channel_hidden<T, 8>(tiles, x, n, ci, co, dw);
}
} // namespace

// The producer supplies the physical zero halo. No spatial payload is
// materialized in either pass. This interface is private to hidden edges.
at::Tensor packed_tc_channel_conv_cuda(const at::Tensor& tiles, const at::Tensor& operand, bool dw) {
    check_numeric(operand);
    TORCH_CHECK(tiles.device() == operand.device() && tiles.layout() == at::kStrided &&
                (tiles.scalar_type() == at::kShort || (dw && tiles.scalar_type() == at::kInt)) &&
                tiles.dim() == 4 &&
                tiles.size(0) > 0 && tiles.size(0) <= 65535 &&
                tiles.size(1) > 0 && tiles.size(1) <= 64 && tiles.size(1) % 4 == 0 &&
                tiles.size(2) == tiles.size(3) &&
                (tiles.size(2) == 10 || tiles.size(2) == 18 || tiles.size(2) == 34),
                "invalid packed hidden channel tiles");
    const int n = tiles.size(0), ci = tiles.size(1) * 16, w = tiles.size(2) - 2;
    const int64_t co = operand.size(dw ? 1 : 0);
    TORCH_CHECK(co > 0 && co <= 1024 && co % 64 == 0 &&
                operand.size(0) == (dw ? n : co) && operand.size(1) == (dw ? co : ci) &&
                operand.size(2) == (dw ? w : 3) && operand.size(3) == (dw ? w : 3) &&
                int64_t(n) * ci * w * w <= INT_MAX && n * co * w * w <= INT_MAX,
                "invalid hidden convolution operand or batch size");
    const c10::cuda::CUDAGuard guard(operand.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    auto t = tiles.resolve_neg().contiguous();
    auto x = operand.resolve_neg().contiguous(dw ? at::MemoryFormat::Contiguous :
                                                  at::MemoryFormat::ChannelsLast);
    if (reinterpret_cast<uintptr_t>(t.data_ptr()) % 4) t = t.clone();
    if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 4) x = x.clone();
    if (x.scalar_type() == at::kHalf)
        return channel_width<cutlass::half_t>(t, x, n, ci, co, w, dw);
    return channel_width<cutlass::bfloat16_t>(t, x, n, ci, co, w, dw);
}
