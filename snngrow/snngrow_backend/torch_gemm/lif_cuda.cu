// SPDX-License-Identifier: Apache-2.0
#include "lif_cuda.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>

namespace {

struct LIF {
    float inv_tau, threshold, rest;
    bool decay_input, hard_reset;
};

LIF params(double tau, bool decay_input, double threshold, std::optional<double> reset) {
    TORCH_CHECK(std::isfinite(tau) && tau > 1 && std::isfinite(threshold) &&
                std::isfinite(reset.value_or(0.)), "invalid LIF parameters");
    return {float(1. / tau), float(threshold), float(reset.value_or(0.)),
            decay_input, reset.has_value()};
}

void check(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.layout() == at::kStrided,
                "expected strided float32 CUDA tensor");
}

at::Tensor optional_input(const at::Tensor& x, const std::optional<at::Tensor>& y) {
    if (!y) return {};
    check(*y);
    TORCH_CHECK(x.sizes() == y->sizes() && x.device() == y->device(),
                "LIF operands must have identical shapes and devices");
    return y->resolve_neg().contiguous();
}

const float* ptr(const at::Tensor& t) {
    return t.defined() ? t.data_ptr<float>() : nullptr;
}

constexpr int threads = 256;
unsigned blocks(int64_t n) {
    return std::min<int64_t>((n - 1) / threads + 1, 65535);
}

__global__ void lif_step(const float* x, const float* state, uint8_t* bits, float* next,
                         float* voltage, int64_t n, LIF p) {
    const int lane = threadIdx.x % 32;
    const auto warp_start = int64_t(blockIdx.x) * threads + threadIdx.x - lane;
    for (int64_t base = warp_start; base < n; base += int64_t(gridDim.x) * threads) {
        const auto i = base + lane;
        bool fired = false;
        if (i < n) {
            const float prev = state ? state[i] : p.rest;
            const float leak = prev - p.rest;
            // Explicit rounding keeps the threshold decision stable: do not
            // fuse the multiply into the addition across the update boundary.
            const float v = p.decay_input
                ? prev + __fmul_rn(x[i] - leak, p.inv_tau)
                : (prev - __fmul_rn(leak, p.inv_tau)) + x[i];
            fired = v >= p.threshold;
            next[i] = fired ? (p.hard_reset ? p.rest : v - p.threshold) : v;
            if (voltage) voltage[i] = v;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, fired);
        if (lane < 4 && lane * 8 < n - base)
            bits[base / 8 + lane] = uint8_t(mask >> (8 * lane));
    }
}

__global__ void lif_grad(const float* voltage, const float* ds, const float* dv,
                         float* dx, float* dprev, int64_t n, LIF p,
                         float alpha, bool detach) {
    const auto start = int64_t(blockIdx.x) * threads + threadIdx.x;
    for (int64_t i = start; i < n; i += int64_t(gridDim.x) * threads) {
        const float v = voltage[i];
        const float state_grad = dv ? dv[i] : 0.f;
        float spike_grad = ds ? ds[i] : 0.f;
        if (dv && !detach)
            spike_grad += state_grad * (p.hard_reset ? p.rest - v : -p.threshold);
        float total = p.hard_reset && v >= p.threshold ? 0.f : state_grad;
        if (ds || (dv && !detach)) {
            const float s = 1.f / (1.f + expf(-alpha * (v - p.threshold)));
            total += spike_grad * (1.f - s) * s * alpha;
        }
        if (dx) dx[i] = p.decay_input ? total * p.inv_tau : total;
        if (dprev) dprev[i] = total - __fmul_rn(total, p.inv_tau);
    }
}

}  // namespace

std::vector<at::Tensor> lif_step_cuda(
    const at::Tensor& input, const std::optional<at::Tensor>& state,
    double tau, bool decay_input, double threshold, std::optional<double> reset,
    bool save_voltage) {
    check(input);
    const c10::cuda::CUDAGuard guard(input.device());
    const auto cfg = params(tau, decay_input, threshold, reset);
    const auto x = input.resolve_neg().contiguous(), prev = optional_input(x, state);
    const auto n = x.numel();
    auto bits = at::empty({n / 8 + (n % 8 != 0)}, x.options().dtype(at::kByte));
    auto next = at::empty(x.sizes(), x.options());
    auto v = save_voltage ? at::empty_like(next) : at::empty({0}, x.options());
    if (n) {
        lif_step<<<blocks(n), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            ptr(x), ptr(prev), bits.data_ptr<uint8_t>(), next.data_ptr<float>(),
            save_voltage ? v.data_ptr<float>() : nullptr, n, cfg);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {bits, next, v};
}

std::vector<at::Tensor> lif_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, double tau, bool decay_input,
    double threshold, std::optional<double> reset, double alpha,
    bool detach_reset, bool need_input, bool need_state) {
    check(voltage);
    TORCH_CHECK(std::isfinite(alpha) && alpha > 0, "invalid surrogate alpha");
    const c10::cuda::CUDAGuard guard(voltage.device());
    const auto cfg = params(tau, decay_input, threshold, reset);
    const auto v = voltage.resolve_neg().contiguous();
    const auto spike = optional_input(v, ds), state = optional_input(v, dv);
    auto dx = need_input ? at::empty_like(v) : at::empty({0}, v.options());
    auto dp = need_state ? at::empty_like(v) : at::empty({0}, v.options());
    if (v.numel()) {
        lif_grad<<<blocks(v.numel()), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            ptr(v), ptr(spike), ptr(state), need_input ? dx.data_ptr<float>() : nullptr,
            need_state ? dp.data_ptr<float>() : nullptr, v.numel(), cfg, float(alpha), detach_reset);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx, dp};
}
