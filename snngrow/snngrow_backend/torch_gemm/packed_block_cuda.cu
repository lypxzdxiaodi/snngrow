// SPDX-License-Identifier: Apache-2.0
#include "packed_block_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/array.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace {
struct Params {
    int steps, batch, groups, in, out, height, width;
    float eps, threshold, rest;
    bool hard, decay;
};

// One warp owns 32 adjacent pixels in a group. Reuse each gate for up to
// four output channels. Neither the convolution nor the BN current is written
// to global memory. The only temporal dependency is in the register 'prev'.
template<int K, int Tile, int W = 0>
__global__ void run(const uint8_t* data, const float* filter, const float* bias,
                    const float* mean, const float* variance, const float* gamma,
                    const float* beta, const float* initial, const float* w,
                    Params p, uint8_t* bits, float* last) {
    using Fragment = cutlass::Array<float, Tile>;
    const int lane = threadIdx.x % 32;
    const int width = W ? W : p.width;
    const int pixels = p.height * width;
    const int tiles = (p.out - 1) / Tile + 1;
    const int planes = p.batch * p.groups;
    const int chunks = (pixels - 1) / 32 + 1;
    const int frame = planes * p.out * pixels;
    const float k = w ? 1.f / (1.f + expf(-*w)) : 0.f;
    for (int64_t job = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
         job < int64_t(planes) * tiles * chunks; job += gridDim.x * (blockDim.x / 32)) {
        const int plane = job / chunks / tiles;
        const int first = (job / chunks % tiles) * Tile;
        const int base = (job % chunks) * 32;
        const int pixel = base + lane;
        const int row = pixel / width, col = pixel % width;
        // For 16/32-wide maps a warp loads complete packed rows. Stage its
        // filter once across all T steps. The generic path still supports
        // partial warps, arbitrary widths and larger channel counts.
        __shared__ float taps[W ? 64 * K * K : 1];
        if constexpr (W) {
            static_assert(Tile == 1);
            __syncwarp();
            const int count = p.in * K * K;
            const int c = (plane % p.groups) * p.out + first;
            for (int i = lane; i < count; i += 32) taps[i] = filter[c * count + i];
            __syncwarp();
        }
        Fragment scale, offset, prev;
        #pragma unroll
        for (int j = 0; j < Tile; ++j) {
            if (first + j >= p.out) continue;
            const int c = (plane % p.groups) * p.out + first + j;
            scale[j] = rsqrtf(variance[c] + p.eps) * (gamma ? gamma[c] : 1.f);
            offset[j] = (beta ? beta[c] : 0.f) - __fmul_rn(mean[c], scale[j]);
            prev[j] = initial && pixel < pixels
                ? initial[(plane * p.out + first + j) * pixels + pixel] : p.rest;
        }
        for (int t = 0; t < p.steps; ++t) {
            Fragment acc;
            acc.clear();
            for (int i = 0; i < p.in; ++i) {
                const int start = ((t * planes + plane) * p.in + i) * pixels;
                if constexpr (W) {
                    #pragma unroll
                    for (int r = 0; r < K; ++r) {
                        const int y = row + r - K / 2;
                        unsigned line = 0;
                        if (unsigned(y) < unsigned(p.height)) {
                            using Row = std::conditional_t<W == 16, uint16_t, uint32_t>;
                            line = reinterpret_cast<const Row*>(data)[start / W + y];
                        }
                        #pragma unroll
                        for (int s = 0; s < K; ++s) {
                            const unsigned shifted = s == K / 2 ? line :
                                (s < K / 2 ? line << 1 : line >> 1);
                            if ((shifted >> col) & 1u) acc[0] += taps[i * K * K + r * K + s];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < K; ++r) {
                        #pragma unroll
                        for (int s = 0; s < K; ++s) {
                            const int y = row + r - K / 2, x = col + s - K / 2;
                            if (unsigned(y) >= unsigned(p.height) || unsigned(x) >= unsigned(p.width))
                                continue;
                            const int bit = start + y * p.width + x;
                            if (!(data[bit >> 3] & (1u << (bit & 7)))) continue;
                            #pragma unroll
                            for (int j = 0; j < Tile; ++j) {
                                if (first + j >= p.out) continue;
                                const int c = (plane % p.groups) * p.out + first + j;
                                acc[j] += filter[((c * p.in + i) * K + r) * K + s];
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < Tile; ++j) {
                if (first + j >= p.out) continue;
                const int c = (plane % p.groups) * p.out + first + j;
                const float current = __fmul_rn(acc[j] + (bias ? bias[c] : 0.f), scale[j]) + offset[j];
                const float old = prev[j], leak = old - p.rest;
                const float kept = p.rest == 0.f ? __fmul_rn(old, 1.f - k) : old - __fmul_rn(leak, k);
                const float u = !w ? old + current : (p.decay
                    ? old + __fmul_rn(current - leak, k) : kept + current);
                const bool spike = u >= p.threshold;
                prev[j] = spike ? (p.hard ? p.rest : u - p.threshold) : u;
                const uint32_t word = __ballot_sync(0xffffffffu, spike);
                const int dst = (plane * p.out + first + j) * pixels + base;
                if (lane < 4 && base + lane * 8 < pixels)
                    bits[(t * frame + dst) / 8 + lane] = uint8_t(word >> (8 * lane));
                if (t + 1 == p.steps && pixel < pixels) last[dst + lane] = prev[j];
            }
        }
    }
}

const float* ptr(const at::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}
}  // namespace

std::vector<at::Tensor> packed_block_cuda(
    const at::Tensor& data, const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& mean, const at::Tensor& variance, const std::optional<at::Tensor>& gamma,
    const std::optional<at::Tensor>& beta, const std::optional<at::Tensor>& initial,
    const std::optional<at::Tensor>& w, std::vector<int64_t> shape, int64_t groups,
    double eps, bool decay, double threshold, std::optional<double> reset) {
    TORCH_CHECK(data.is_cuda() && data.scalar_type() == at::kByte && data.dim() == 1 &&
                data.is_contiguous(), "expected flat packed CUDA bytes");
    const c10::cuda::CUDAGuard guard(data.device());
    TORCH_CHECK(shape.size() == 5 && groups > 0 && weight.dim() == 4 &&
                weight.size(0) > 0 && weight.size(0) % groups == 0 &&
                shape[2] % groups == 0 && weight.size(1) == shape[2] / groups &&
                weight.size(2) == weight.size(3) && (weight.size(2) == 1 || weight.size(2) == 3),
                "expected [T,N,C,H,W] with grouped 1x1 or 3x3 weights");
    int64_t count = 1;
    for (auto n : shape) {
        TORCH_CHECK(n > 0 && n <= INT32_MAX / count, "invalid or oversized input");
        count *= n;
    }
    const auto outputs = weight.size(0);
    TORCH_CHECK(count / shape[2] <= INT32_MAX / outputs && weight.numel() <= INT32_MAX &&
                shape[3] * shape[4] % 8 == 0 && count / 8 == data.numel(),
                "invalid payload length, spatial alignment or output size");
    TORCH_CHECK(std::isfinite(float(threshold)) && std::isfinite(float(reset.value_or(0.))) &&
                std::isfinite(float(eps)) && eps >= 0, "invalid neuron or BN parameters");
    auto check = [&](const at::Tensor& v, at::IntArrayRef sizes) {
        TORCH_CHECK(v.device() == data.device() && v.layout() == at::kStrided &&
                    v.scalar_type() == at::kFloat && v.sizes() == sizes,
                    "expected FP32 on the spike device with shape ", sizes);
        return v.resolve_neg().contiguous();
    };
    shape[2] = outputs;
    at::IntArrayRef state_shape = at::IntArrayRef(shape).slice(1);
    auto filter = check(weight, weight.sizes()), m = check(mean, {outputs}), v = check(variance, {outputs});
    auto b = bias ? check(*bias, {outputs}) : at::Tensor();
    auto g = gamma ? check(*gamma, {outputs}) : at::Tensor();
    auto shift = beta ? check(*beta, {outputs}) : at::Tensor();
    auto start = initial ? check(*initial, state_shape) : at::Tensor();
    auto leak = w ? check(*w, {}) : at::Tensor();
    auto last = at::empty(state_shape, weight.options());
    auto bits = at::empty({last.numel() * shape[0] / 8}, data.options());
    Params p{int(shape[0]), int(shape[1]), int(groups), int(weight.size(1)), int(outputs / groups),
             int(shape[3]), int(shape[4]), float(eps), float(threshold), float(reset.value_or(0.)),
             reset.has_value(), decay};
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const auto launch = [&](auto kernel, int tile, int warps = 8) {
        const int64_t jobs = p.batch * p.groups * ((p.out - 1) / tile + 1) *
                             ((p.height * p.width - 1) / 32 + 1);
        const int grid = std::min<int64_t>(65535, (jobs + warps - 1) / warps);
        kernel<<<grid, warps * 32, 0, stream>>>(data.data_ptr<uint8_t>(), ptr(filter), ptr(b), ptr(m),
            ptr(v), ptr(g), ptr(shift), ptr(start), ptr(leak), p, bits.data_ptr<uint8_t>(),
            last.data_ptr<float>());
    };
    if (p.in <= 64 && (p.width == 16 || p.width == 32) &&
        reinterpret_cast<uintptr_t>(data.data_ptr<uint8_t>()) % (p.width / 8) == 0) {
        if (weight.size(2) == 1) {
            if (p.width == 16) launch(run<1, 1, 16>, 1, 1);
            else launch(run<1, 1, 32>, 1, 1);
        } else {
            if (p.width == 16) launch(run<3, 1, 16>, 1, 1);
            else launch(run<3, 1, 32>, 1, 1);
        }
    } else if (weight.size(2) == 1) {
        if (p.out == 1) launch(run<1, 1>, 1);
        else launch(run<1, 4>, 4);
    } else {
        if (p.out == 1) launch(run<3, 1>, 1);
        else launch(run<3, 4>, 4);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {bits, last};
}
