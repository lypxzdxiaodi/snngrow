// SPDX-License-Identifier: Apache-2.0
#include "packed_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include "active_linear.cuh"
#include "packed_linear_tiles.cuh"

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ bool fires(uint8_t spike) { return spike != 0; }
__device__ __forceinline__ bool fires(float voltage) { return voltage >= 0.f; }

template <typename T>
__global__ void pack_kernel(const T* input, uint8_t* data, int64_t count) {
    // Keep the entire warp active for the ballot, even on the last word.
    const int lane = threadIdx.x % 32;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
    for (int64_t base = first; base < count; base += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = base + lane;
        const uint32_t bits = __ballot_sync(0xffffffffu, i < count && fires(input[i]));
        if (count - base >= 32) {
            // The destination is a fresh, aligned allocation on little-endian CUDA.
            if (lane == 0) {
                reinterpret_cast<uint32_t*>(data)[base / 32] = bits;
            }
        } else if (lane * 8 < count - base) {
            data[base / 8 + lane] = static_cast<uint8_t>(bits >> (8 * lane));
        }
    }
}

__global__ void unpack_kernel(const uint8_t* data, bool* spikes, int64_t count) {
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (int64_t i = first; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        spikes[i] = (data[i / 8] >> (i % 8)) & 1u;
    }
}

// Read up to 32 successive bits without touching bytes beyond the allocation.
// Rows can start in the middle of a byte. Sliced uint8 tensors can also have
// nonzero storage offsets, so a word load requires both alignment checks.
__device__ __forceinline__ uint32_t read_bits(const uint8_t* data, int64_t row,
                                              int64_t col, int64_t m, int64_t k) {
    if (row >= m || col >= k) {
        return 0;
    }
    const int64_t start = row * k + col;
    if (k % 32 == 0 && reinterpret_cast<uintptr_t>(data) % 4 == 0) {
        return reinterpret_cast<const uint32_t*>(data)[start / 32];
    }
    const uint8_t* p = data + start / 8;
    const int shift = start % 8;
    const int width = k - col >= 32 ? 32 : int(k - col);
    const int end = shift + width;
    uint32_t word = p[0];
    if (end > 8)  word |= uint32_t(p[1]) << 8;
    if (end > 16) word |= uint32_t(p[2]) << 16;
    if (end > 24) word |= uint32_t(p[3]) << 24;
    word >>= shift;
    if (end > 32) word |= uint32_t(p[4]) << (32 - shift);
    return word & (0xffffffffu >> (32 - width));
}

__device__ __forceinline__ float warp_sum(float sum) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    }
    return sum;
}

// Small classifier heads would occupy just one tile. Instead use one CTA
// per output and reduce the long feature axis in a fixed order, no atomics.
__global__ void linear_dot_kernel(const uint8_t* __restrict__ data,
                                  const float* __restrict__ weight,
                                  float* __restrict__ out, int64_t k) {
    const int64_t start = blockIdx.y * k;
    const float* w = weight + blockIdx.x * k;
    float sums[4] = {};
    if (k % 8 == 0 && reinterpret_cast<uintptr_t>(w) % alignof(float4) == 0) {
        // Each adjacent pair of threads shares one byte, four gates per lane.
        const uint8_t* row = data + start / 8;
        const float4* vectors = reinterpret_cast<const float4*>(w);
        for (int64_t t = threadIdx.x; t < k / 4; t += kThreads) {
            const unsigned gates = row[t / 2] >> ((t % 2) * 4);
            const float4 v = vectors[t];
            if (gates & 1u) sums[0] += v.x;
            if (gates & 2u) sums[1] += v.y;
            if (gates & 4u) sums[2] += v.z;
            if (gates & 8u) sums[3] += v.w;
        }
    } else {
        // Packed rows have no implicit padding. An odd K can put the first
        // feature of every successive row at a different bit offset.
        for (int64_t base = threadIdx.x; base < k; base += 4 * kThreads) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t col = base + i * kThreads;
                const int64_t bit = start + col;
                if (col < k && (data[bit / 8] & (1u << (bit % 8)))) {
                    sums[i] += w[col];
                }
            }
        }
    }
    __shared__ float partials[kThreads / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    float total = warp_sum((sums[0] + sums[1]) + (sums[2] + sums[3]));
    if (!lane) partials[warp] = total;
    __syncthreads();
    if (!warp) {
        total = warp_sum(lane < kThreads / 32 ? partials[lane] : 0.f);
        if (!lane) out[blockIdx.y * gridDim.x + blockIdx.x] = total;
    }
}

// Each block produces a 32 x 64 output tile. Each of its eight warps owns
// four rows, each lane accumulates two columns separated by 32. In forward
// the packed masks run along the reduction axis. For dW they run along the
// output columns, so we can reuse the same packed payload without a transpose.
template <bool DW>
__global__ void linear_kernel(const uint8_t* __restrict__ data,
                              const float* __restrict__ dense,
                              float* __restrict__ out,
                              int64_t m, int64_t n, int64_t k) {
    __shared__ uint32_t masks[DW ? 64 : 32];
    // Padding avoids bank conflicts when a warp reads a column of weights.
    __shared__ float tile[DW ? 32 : 64][33];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int64_t rows = DW ? n : m;
    const int64_t cols = DW ? k : n;
    const int64_t depth = DW ? m : k;

    for (int64_t y = int64_t(blockIdx.y) * 32; y < rows; y += int64_t(gridDim.y) * 32) {
        for (int64_t x = int64_t(blockIdx.x) * 64; x < cols; x += int64_t(gridDim.x) * 64) {
            float acc[4][2] = {};
            for (int64_t z = 0; z < depth; z += 32) {
                if (DW) {
                    if (warp < 2) {
                        masks[warp * 32 + lane] = read_bits(data, z + lane, x + warp * 32, m, k);
                    }
                } else if (warp == 0) {
                    masks[lane] = read_bits(data, y + lane, z, m, k);
                }
                // Coalesced reads from grad[M,N] or weight[N,K].
                #pragma unroll
                for (int i = warp; i < (DW ? 32 : 64); i += 8) {
                    const int64_t row = (DW ? z : x) + i;
                    const int64_t col = (DW ? y : z) + lane;
                    tile[i][lane] = row < (DW ? m : n) && col < (DW ? n : k)
                        ? dense[row * (DW ? n : k) + col] : 0.f;
                }
                __syncthreads();

                if (DW) {
                    const uint32_t bit = 1u << lane;
                    #pragma unroll 8
                    for (int q = 0; q < 32; ++q) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float g = tile[q][warp * 4 + r];
                            if (masks[q] & bit) acc[r][0] += g;
                            if (masks[q + 32] & bit) acc[r][1] += g;
                        }
                    }
                } else {
                    uint32_t gates[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        gates[r] = masks[warp * 4 + r];
                    }
                    #pragma unroll 8
                    for (int q = 0; q < 32; ++q) {
                        const float a = tile[lane][q];
                        const float b = tile[lane + 32][q];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            if (gates[r] & (1u << q)) {
                                acc[r][0] += a;
                                acc[r][1] += b;
                            }
                        }
                    }
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int64_t row = y + warp * 4 + r;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int64_t col = x + lane + c * 32;
                    if (row < rows && col < cols) {
                        out[row * cols + col] = acc[r][c];
                    }
                }
            }
        }
    }
}

// All launch sites handle empty outputs before computing the grid.
unsigned blocks(int64_t size, int tile) {
    return static_cast<unsigned>(std::min<int64_t>(65535, (size - 1) / tile + 1));
}

int64_t packed_size(int64_t count) {
    return count / 8 + (count % 8 != 0);
}

void check_payload(const at::Tensor& data, int64_t count) {
    TORCH_CHECK(count >= 0, "spike count must be non-negative");
    TORCH_CHECK(data.is_cuda() && data.layout() == at::kStrided &&
                data.scalar_type() == at::kByte && data.dim() == 1,
                "packed payload must be a strided 1-D CUDA uint8 tensor");
    TORCH_CHECK(data.numel() == packed_size(count),
                "wrong packed payload length for ", count, " spikes");
}

template <bool DW>
at::Tensor linear_impl(const at::Tensor& data, const at::Tensor& dense, int64_t size) {
    TORCH_CHECK(size >= 0, "rows and features must be non-negative");
    TORCH_CHECK(dense.layout() == at::kStrided && dense.dim() == 2 &&
                dense.scalar_type() == at::kFloat,
                "weight or grad must be a strided float32 matrix");
    TORCH_CHECK(data.device() == dense.device(), "operands must be on the same device");
    const int64_t m = DW ? dense.size(0) : size;
    const int64_t n = DW ? dense.size(1) : dense.size(0);
    const int64_t k = DW ? size : dense.size(1);
    TORCH_CHECK(!m || k <= std::numeric_limits<int64_t>::max() / m,
                "spike count overflows int64");
    check_payload(data, m * k);
    const c10::cuda::CUDAGuard guard(data.device());
    const int64_t rows = DW ? n : m;
    const int64_t cols = DW ? k : n;
    auto out = at::empty({rows, cols}, dense.options());
    if (!out.numel()) return out;
    if ((DW ? m : k) == 0) return out.zero_();

    const auto payload = data.contiguous();
    if (!DW && snngrow::active_linear::try_launch(payload, dense, out)) return out;
    const auto matrix = dense.resolve_neg().contiguous();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    if (!DW && m <= 16 && n <= 32 && k >= 1024) {
        linear_dot_kernel<<<dim3(n, m), kThreads, 0, stream>>>(
            payload.data_ptr<uint8_t>(), matrix.data_ptr<float>(), out.data_ptr<float>(), k);
    } else if (!snngrow::linear_tiles::try_launch<DW>(
                   payload.data_ptr<uint8_t>(), matrix.data_ptr<float>(), out.data_ptr<float>(),
                   m, n, k, stream)) {
        const dim3 grid(blocks(cols, 64), blocks(rows, 32));
        linear_kernel<DW><<<grid, kThreads, 0, stream>>>(
            payload.data_ptr<uint8_t>(), matrix.data_ptr<float>(), out.data_ptr<float>(), m, n, k);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

at::Tensor pack_cuda(const at::Tensor& spikes) {
    TORCH_CHECK(spikes.is_cuda() && spikes.layout() == at::kStrided &&
                spikes.scalar_type() == at::kBool,
                "spikes must be a strided CUDA bool tensor");
    const c10::cuda::CUDAGuard guard(spikes.device());
    const int64_t count = spikes.numel();
    auto out = at::empty({packed_size(count)}, spikes.options().dtype(at::kByte));
    if (!count) return out;
    const auto input = spikes.contiguous();
    pack_kernel<uint8_t><<<blocks(count, kThreads), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(input.data_ptr<bool>()), out.data_ptr<uint8_t>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor threshold_pack_cuda(const at::Tensor& voltage) {
    TORCH_CHECK(voltage.is_cuda() && voltage.layout() == at::kStrided &&
                voltage.scalar_type() == at::kFloat,
                "voltage must be a strided CUDA float32 tensor");
    const c10::cuda::CUDAGuard guard(voltage.device());
    const int64_t count = voltage.numel();
    auto out = at::empty({packed_size(count)}, voltage.options().dtype(at::kByte));
    if (!count) return out;
    const auto input = voltage.resolve_neg().contiguous();
    pack_kernel<float><<<blocks(count, kThreads), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<float>(), out.data_ptr<uint8_t>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor unpack_cuda(const at::Tensor& data, int64_t count) {
    check_payload(data, count);
    const c10::cuda::CUDAGuard guard(data.device());
    auto out = at::empty({count}, data.options().dtype(at::kBool));
    if (!count) return out;
    const auto payload = data.contiguous();
    unpack_kernel<<<blocks(count, kThreads), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        payload.data_ptr<uint8_t>(), out.data_ptr<bool>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor packed_linear_cuda(const at::Tensor& data, const at::Tensor& weight,
                              int64_t rows) {
    return linear_impl<false>(data, weight, rows);
}

at::Tensor packed_linear_dw_cuda(const at::Tensor& data, const at::Tensor& grad,
                                 int64_t features) {
    return linear_impl<true>(data, grad, features);
}
