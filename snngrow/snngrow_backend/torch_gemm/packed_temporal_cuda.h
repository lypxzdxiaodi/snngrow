// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <optional>
#include <vector>

std::vector<at::Tensor> temporal_forward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& offset, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope);

std::vector<at::Tensor> temporal_skip_forward_cuda(
    const at::Tensor& current, const std::optional<at::Tensor>& state,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& offset, bool decay_input, double threshold,
    std::optional<double> reset, bool save_voltage, bool save_slope,
    const at::Tensor& identity);

std::vector<at::Tensor> temporal_backward_cuda(
    const at::Tensor& voltage, const std::optional<at::Tensor>& slope,
    const std::optional<at::Tensor>& w, const std::optional<at::Tensor>& scale,
    const std::optional<at::Tensor>& current, const std::optional<at::Tensor>& ds,
    const std::optional<at::Tensor>& dv, bool decay_input, double threshold,
    std::optional<double> reset, double alpha, bool detach_reset,
    bool need_input, bool need_state, bool need_w, bool need_scale, bool need_offset);

#ifdef __CUDACC__
namespace snngrow_temporal {

inline at::Tensor identity_bytes(const at::Tensor& x, const at::Tensor* identity) {
    if (!identity) return {};
    TORCH_CHECK(identity->device() == x.device() && identity->layout() == at::kStrided &&
                identity->scalar_type() == at::kByte && identity->dim() == 1,
                "expected a flat uint8 identity payload on the current device");
    const int64_t n = x.numel();
    TORCH_CHECK(identity->numel() == n / 8 + (n % 8 != 0), "invalid identity byte count");
    return identity->resolve_neg().contiguous();
}

// The affine transform is rounded before adding the residual bit. Forward
// and replay call this only for valid positions in the continuous T*N stream.
__device__ __forceinline__ float normalized(const float* x, int64_t i, float a, float b,
                                            const uint8_t* identity) {
    const float z = __fmul_rn(x[i], a) + b;
    return identity && ((identity[i >> 3] >> (i & 7)) & 1) ? z + 1.f : z;
}

}  // namespace snngrow_temporal
#endif
