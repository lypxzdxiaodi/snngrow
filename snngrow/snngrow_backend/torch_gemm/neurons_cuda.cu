// SPDX-License-Identifier: Apache-2.0
#include "neurons_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>

namespace {

constexpr int threads = 256;

struct Config {
    float threshold, rest;
    bool hard_reset, decay_input;
};

Config config(double threshold, std::optional<double> reset, bool decay_input) {
    const float rest = reset.value_or(0.);
    TORCH_CHECK(std::isfinite(float(threshold)) && std::isfinite(rest),
                "threshold and reset must be finite float32 values");
    return {float(threshold), rest, reset.has_value(), decay_input};
}

void check(const at::Tensor& t) {
    TORCH_CHECK(t.is_cuda() && t.layout() == at::kStrided && t.scalar_type() == at::kFloat,
                "expected a strided float32 CUDA tensor");
}

at::Tensor operand(const at::Tensor& input, const std::optional<at::Tensor>& t,
                   bool scalar = false) {
    if (!t) return {};
    check(*t);
    TORCH_CHECK(t->device() == input.device(), "all operands must be on the same device");
    TORCH_CHECK(scalar ? t->dim() == 0 : t->sizes() == input.sizes(),
                "expected a scalar w and matching current, state and gradient shapes");
    return t->resolve_neg().contiguous();
}

const float* read_ptr(const at::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__global__ void step(const float* x, const float* state, const float* w,
                     uint8_t* bits, float* next, float* voltage, float* slope,
                     int64_t n, Config cfg) {
    const int lane = threadIdx.x % 32;
    const float k = w ? sigmoid(*w) : 0.f;
    const int64_t first = int64_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
    for (int64_t base = first; base < n; base += int64_t(gridDim.x) * blockDim.x) {
        const int64_t i = base + lane;
        bool active = false;
        if (i < n) {
            const float prev = state ? state[i] : cfg.rest;
            float u;
            if (!w) {
                u = prev + x[i];
            } else {
                // Keep the product rounded before addition at threshold ties.
                // du/dk is needed only when learning w. Saving it avoids
                // retaining both x and the prior state for the backward pass.
                const float leak = prev - cfg.rest;
                if (cfg.decay_input) {
                    u = prev + __fmul_rn(x[i] - leak, k);
                    if (slope) slope[i] = x[i] - leak;
                } else {
                    const float retained = cfg.rest == 0.f
                        ? __fmul_rn(prev, 1.f - k) : prev - __fmul_rn(leak, k);
                    u = retained + x[i];
                    if (slope) slope[i] = -leak;
                }
            }
            active = u >= cfg.threshold;
            next[i] = active ? (cfg.hard_reset ? cfg.rest : u - cfg.threshold) : u;
            if (voltage) voltage[i] = u;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, active);
        if (lane < 4 && lane * 8 < n - base)
            bits[base / 8 + lane] = uint8_t(mask >> (lane * 8));
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__global__ void backward(const float* voltage, const float* slope, const float* w,
                         const float* ds, const float* dv, float* dx, float* dp,
                         float* dw, int64_t n, Config cfg, float alpha, bool detach) {
    const int tid = threadIdx.x;
    const float k = w ? sigmoid(*w) : 0.f;
    float dk = 0.f;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + tid; i < n;
         i += int64_t(gridDim.x) * blockDim.x) {
        const float u = voltage[i];
        const float state_grad = dv ? dv[i] : 0.f;
        float du = cfg.hard_reset && u >= cfg.threshold ? 0.f : state_grad;
        if (ds || (dv && !detach)) {
            float spike_grad = ds ? ds[i] : 0.f;
            if (dv && !detach)
                spike_grad += state_grad * (cfg.hard_reset ? cfg.rest - u : -cfg.threshold);
            const float s = sigmoid(alpha * (u - cfg.threshold));
            du += spike_grad * (1.f - s) * s * alpha;
        }
        if (dx) dx[i] = w && cfg.decay_input ? du * k : du;
        if (dp) dp[i] = !w ? du : (!cfg.decay_input && cfg.rest == 0.f
            ? du * (1.f - k) : du - __fmul_rn(du, k));
        if (dw) dk += du * slope[i];
    }
    if (dw) {
        // One block subtotal per shared scalar. No contended atomic adds.
        __shared__ float sums[threads / 32];
        dk = warp_sum(dk);
        if (tid % 32 == 0) sums[tid / 32] = dk;
        __syncthreads();
        if (tid < 32) {
            dk = warp_sum(tid < threads / 32 ? sums[tid] : 0.f);
            if (tid == 0) dw[blockIdx.x] = dk * (1.f - k) * k;
        }
    }
}

int blocks(int64_t n) {
    return std::min<int64_t>((n - 1) / threads + 1, 65535);
}

}  // namespace

std::vector<at::Tensor> neuron_step_cuda(
    const at::Tensor& input, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope) {
    check(input);
    TORCH_CHECK(!save_slope || w.has_value(), "saving du/dk requires PLIF w");
    const auto cfg = config(threshold, reset, decay_input);
    const c10::cuda::CUDAGuard guard(input.device());
    const auto x = input.resolve_neg().contiguous();
    const auto prev = operand(x, state), weight = operand(x, w, true);
    const int64_t n = x.numel();
    auto bits = at::empty({n / 8 + (n % 8 != 0)}, x.options().dtype(at::kByte));
    auto next = at::empty_like(x);
    auto v = save_voltage ? at::empty_like(x) : at::empty({0}, x.options());
    auto slope = save_slope ? at::empty_like(x) : at::empty({0}, x.options());
    if (n) {
        step<<<blocks(n), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            read_ptr(x), read_ptr(prev), read_ptr(weight), bits.data_ptr<uint8_t>(),
            next.data_ptr<float>(), save_voltage ? v.data_ptr<float>() : nullptr,
            save_slope ? slope.data_ptr<float>() : nullptr, n, cfg);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {bits, next, v, slope};
}

std::vector<at::Tensor> neuron_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& slope,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay_input, double threshold,
    std::optional<double> reset, double alpha, bool detach_reset,
    bool need_input, bool need_state, bool need_w) {
    check(voltage);
    TORCH_CHECK(std::isfinite(float(alpha)) && float(alpha) > 0, "invalid surrogate alpha");
    TORCH_CHECK(!need_w || (w && slope), "gradient of w requires w and du/dk");
    const auto cfg = config(threshold, reset, decay_input);
    const c10::cuda::CUDAGuard guard(voltage.device());
    const auto v = voltage.resolve_neg().contiguous();
    const auto s = operand(v, slope), weight = operand(v, w, true);
    const auto spike_grad = operand(v, ds), state_grad = operand(v, dv);
    auto dx = need_input ? at::empty_like(v) : at::empty({0}, v.options());
    auto dp = need_state ? at::empty_like(v) : at::empty({0}, v.options());
    const int grid = v.numel() ? blocks(v.numel()) : 0;
    auto dw = at::empty({need_w ? grid : 0}, v.options());
    if (grid) {
        backward<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            read_ptr(v), read_ptr(s), read_ptr(weight), read_ptr(spike_grad), read_ptr(state_grad),
            need_input ? dx.data_ptr<float>() : nullptr, need_state ? dp.data_ptr<float>() : nullptr,
            need_w ? dw.data_ptr<float>() : nullptr, v.numel(), cfg, float(alpha), detach_reset);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (need_w) dw = grid == 1 ? dw.reshape({}) : dw.sum();
    return {dx, dp, dw};
}
