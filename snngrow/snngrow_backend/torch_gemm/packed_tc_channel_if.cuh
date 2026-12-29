// SPDX-License-Identifier: Apache-2.0
// Included after packed_tc_if.cuh. The IF producer writes the single-stream
// MMA input in its native channel layout, without an intermediate NCHW mask.
#pragma once

namespace {
template<class T, int W>
__global__ void channel_if(const T* __restrict__ x, uint16_t* __restrict__ tiles,
                           T* __restrict__ final, T* __restrict__ saved,
                           int steps, int channels) {
    // Each half warp owns 16 consecutive pixels and eight channels per lane.
    // The two halves merge their bytes in registers. All NCHW accesses use
    // contiguous runs of 16 elements, even for an 8x8 feature map.
    constexpr int pixels = W * W, padded = (W + 2) * (W + 2);
    constexpr int blocks = pixels / 64;
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x / blocks;
    const int pix = (blockIdx.x % blocks) * 64 + (threadIdx.x / 32) * 16 + (lane & 15);
    const int ch = (blockIdx.y * channels) + group * 16 + (lane / 16) * 8;
    const int src = ch * pixels + pix;
    const int frame = gridDim.y * channels * pixels;
    const int dst = (blockIdx.y * (channels / 16) + group) * padded
                    + (pix / W + 1) * (W + 2) + pix % W + 1;
    const int stride = gridDim.y * (channels / 16) * padded;
    float v[8] = {};
    for (int t = 0; t < steps; ++t) {
        unsigned byte = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = src + t * frame + i * pixels;
            const float u = if_round<T>(v[i] + float(x[idx]));
            const bool fire = u >= 1.f;
            byte |= unsigned(fire) << i;
            if (saved) saved[idx] = T(u);
            v[i] = u * (fire ? 0.f : 1.f);
        }
        const unsigned hi = __shfl_down_sync(0xffffffffu, byte, 16);
        if (lane < 16) tiles[dst + t * stride] = uint16_t(byte | (hi << 8));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) final[src + i * pixels] = T(v[i]);
}

template<class T, int W>
std::vector<at::Tensor> run_channel_if(const at::Tensor& x, bool save) {
    const int steps = x.size(0), batch = x.size(1), channels = x.size(2);
    auto tiles = at::zeros({steps * batch, channels / 16, W + 2, W + 2},
                            x.options().dtype(at::kShort));
    auto final = at::empty(x.sizes().slice(1), x.options());
    auto saved = save ? at::empty_like(x) : at::empty({0}, x.options());
    const dim3 grid((channels / 16) * (W * W / 64), batch);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    channel_if<T, W><<<grid, 128, 0, stream>>>(
        x.data_ptr<T>(), reinterpret_cast<uint16_t*>(tiles.data_ptr<int16_t>()),
        final.data_ptr<T>(), save ? saved.data_ptr<T>() : nullptr, steps, channels);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {tiles, final, saved};
}

template<class T>
std::vector<at::Tensor> channel_if_width(const at::Tensor& x, bool save) {
    if (x.size(4) == 32) return run_channel_if<T, 32>(x, save);
    if (x.size(4) == 16) return run_channel_if<T, 16>(x, save);
    return run_channel_if<T, 8>(x, save);
}
} // namespace

std::vector<at::Tensor> packed_tc_channel_if_cuda(const at::Tensor& current, bool save) {
    check_tc_if(current);
    const auto c = current.size(2), w = current.size(4);
    TORCH_CHECK(current.size(0) * current.size(1) <= 65535 &&
                c <= 1024 && c % 64 == 0 && current.size(3) == w &&
                (w == 8 || w == 16 || w == 32), "invalid channel-packed IF shape");
    const c10::cuda::CUDAGuard guard(current.device());
    TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "SM80 required");
    auto x = current.resolve_neg().contiguous();
    if (x.scalar_type() == at::kHalf) return channel_if_width<at::Half>(x, save);
    return channel_if_width<at::BFloat16>(x, save);
}
