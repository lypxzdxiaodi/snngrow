// SPDX-License-Identifier: Apache-2.0
// Included by packed_tc_cuda.cu. IF with unit threshold, zero-reset,
// alpha=4 and non-detached reset, matching the training AMP oracle.
#pragma once

namespace {
template<class T>
__device__ __forceinline__ float if_round(float x) {
    return static_cast<float>(static_cast<T>(x));
}

template<class T>
__global__ void tc_if_forward(const T* x, unsigned* bits, T* final, T* saved,
                              int steps, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((i & ~31) >= width) return;
    float v = 0.f;
    for (int t = 0; t < steps; ++t) {
        const int idx = t * width + i;
        // Round before the threshold decision, including at t > 0.
        float u = i < width ? if_round<T>(v + float(x[idx])) : 0.f;
        bool fire = u >= 1.f;
        unsigned mask = __ballot_sync(0xffffffffu, fire);
        if ((i & 31) == 0) {
            if ((width & 31) == 0) {
                bits[idx >> 5] = mask;
            } else {
                // Only unaligned frames can share output words. The last
                // warp's inactive positions are guaranteed to vote zero.
                int shift = idx & 31;
                atomicOr(bits + (idx >> 5), mask << shift);
                if (shift && (mask >> (32 - shift)))
                    atomicOr(bits + (idx >> 5) + 1, mask >> (32 - shift));
            }
        }
        if (saved && i < width) saved[idx] = T(u);
        v = u * (fire ? 0.f : 1.f);
    }
    if (i < width) final[i] = T(v);
}

template<class T>
__global__ void tc_if_backward(const T* saved, const float* ds, const T* dv, T* dx,
                               int steps, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float carry = dv ? float(dv[i]) : 0.f;
    for (int t = steps - 1; t >= 0; --t) {
        const int idx = t * width + i;
        const float u = float(saved[idx]);
        // Gradient carriers accumulate in FP32 across residual branches.
        // Round once on entry and at each primitive in Threshold.backward.
        float g = ds ? if_round<T>(ds[idx]) : 0.f;
        g = if_round<T>(g - if_round<T>(u * carry));
        float a = if_round<T>(4.f * if_round<T>(u - 1.f));
        float s = if_round<T>(1.f / (1.f + expf(-a)));
        float d = if_round<T>(g * if_round<T>(1.f - s));
        d = if_round<T>(4.f * if_round<T>(d * s));
        carry = if_round<T>(d + (u >= 1.f ? 0.f : carry));
        dx[idx] = T(carry);
    }
}

void check_tc_if(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.layout() == at::kStrided &&
                (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16) &&
                x.dim() == 5 && x.numel() > 0 && x.numel() <= INT_MAX - 256,
                "expected non-empty CUDA FP16/BF16 IF tensor [T,N,C,H,W]");
}

template<class T>
std::vector<at::Tensor> run_tc_if(const at::Tensor& x, bool save) {
    const int steps = x.size(0), width = x.numel() / steps;
    auto bits = at::empty({4 * ((x.numel() + 31) / 32)}, x.options().dtype(at::kByte));
    if (width & 31) bits.zero_();
    auto final = at::empty(x.sizes().slice(1), x.options());
    auto saved = save ? at::empty_like(x) : at::empty({0}, x.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    tc_if_forward<T><<<(width + 255) / 256, 256, 0, stream>>>(
        x.data_ptr<T>(), reinterpret_cast<unsigned*>(bits.data_ptr<uint8_t>()),
        final.data_ptr<T>(), save ? saved.data_ptr<T>() : nullptr, steps, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {bits.narrow(0, 0, (x.numel() + 7) / 8), final, saved};
}

template<class T>
at::Tensor run_tc_if_backward(const at::Tensor& u, const at::Tensor& ds, const at::Tensor& dv) {
    const int steps = u.size(0), width = u.numel() / steps;
    auto dx = at::empty_like(u);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    tc_if_backward<T><<<(width + 255) / 256, 256, 0, stream>>>(
        u.data_ptr<T>(), ds.numel() ? ds.data_ptr<float>() : nullptr,
        dv.numel() ? dv.data_ptr<T>() : nullptr, dx.data_ptr<T>(), steps, width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}
} // namespace

std::vector<at::Tensor> packed_tc_if_cuda(const at::Tensor& current, bool save) {
    check_tc_if(current);
    const c10::cuda::CUDAGuard guard(current.device());
    auto x = current.resolve_neg().contiguous();
    if (x.scalar_type() == at::kHalf) return run_tc_if<at::Half>(x, save);
    return run_tc_if<at::BFloat16>(x, save);
}

at::Tensor packed_tc_if_backward_cuda(const at::Tensor& voltage, const at::Tensor& ds,
                                      const at::Tensor& dv) {
    check_tc_if(voltage);
    TORCH_CHECK(ds.device() == voltage.device() && dv.device() == voltage.device() &&
                ds.layout() == at::kStrided && dv.layout() == at::kStrided &&
                (!ds.numel() || (ds.scalar_type() == at::kFloat && ds.sizes() == voltage.sizes())) &&
                (!dv.numel() || (dv.scalar_type() == voltage.scalar_type() &&
                                 dv.sizes() == voltage.sizes().slice(1))),
                "incompatible IF gradients");
    const c10::cuda::CUDAGuard guard(voltage.device());
    auto u = voltage.resolve_neg().contiguous();
    auto g = ds.resolve_neg().contiguous(), v = dv.resolve_neg().contiguous();
    if (u.scalar_type() == at::kHalf) return run_tc_if_backward<at::Half>(u, g, v);
    return run_tc_if_backward<at::BFloat16>(u, g, v);
}
