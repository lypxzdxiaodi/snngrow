// SPDX-License-Identifier: Apache-2.0
#include "cifar_batch.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/core/DistributionsHelper.h>
#include <algorithm>
#include <mutex>

namespace {
struct Crop {
    int y, x;
    bool flip;
};
}

std::vector<at::Tensor> cifar_batch_cpu(
    const at::Tensor& data, const at::Tensor& labels, const at::Tensor& values,
    const std::vector<int64_t>& indices, bool train, bool pin) {
    TORCH_CHECK(data.device().is_cpu() && data.scalar_type() == at::kByte &&
                data.is_contiguous() && data.dim() == 4 && data.size(1) == 3 &&
                data.size(2) == 32 && data.size(3) == 32, "expected CPU byte [N,3,32,32]");
    TORCH_CHECK(labels.device().is_cpu() && labels.scalar_type() == at::kLong &&
                labels.dim() == 1 && labels.is_contiguous() && labels.numel() == data.size(0),
                "expected one CPU int64 target per image");
    TORCH_CHECK(values.device().is_cpu() && values.scalar_type() == at::kFloat &&
                values.is_contiguous() && values.numel() == 256 &&
                !values.requires_grad() && !values.is_neg(), "expected 256 CPU float levels");
    TORCH_CHECK(!labels.is_neg(), "negative views are unsupported");
    for (const auto i : indices)
        TORCH_CHECK(i >= 0 && i < data.size(0), "CIFAR index outside dataset");
    const int64_t n = indices.size();
    auto options = at::TensorOptions().device(at::kCPU).pinned_memory(pin);
    auto batch = at::empty({n, 3, 32, 32}, options.dtype(at::kFloat));
    auto targets = at::empty({n}, options.dtype(at::kLong));
    std::vector<Crop> crops(n, Crop{0, 0, false});
    if (train) {
        // Match RandomCrop then RandomHorizontalFlip, interleaved per sample.
        auto gen = at::detail::getDefaultCPUGenerator();
        auto* rng = gen.get<at::CPUGeneratorImpl>();
        at::uniform_int_from_to_distribution<int64_t> offset(9, 0);
        at::uniform_real_distribution<float> uniform(0, 1);
        std::lock_guard<std::mutex> guard(rng->mutex_);
        for (auto& crop : crops) {
            crop.y = int(offset(rng)) - 4;
            crop.x = int(offset(rng)) - 4;
            crop.flip = uniform(rng) < 0.5f;
        }
    }
    // Use the caller's torch.div(255) levels, including the exact rounding.
    const float* lut = values.data_ptr<float>();
    const auto* src = data.data_ptr<uint8_t>();
    const auto* classes = labels.data_ptr<int64_t>();
    auto* out = batch.data_ptr<float>();
    auto* y = targets.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) {
        const auto k = indices[i];
        y[i] = classes[k];
        const auto crop = crops[i];
        const int begin = std::max(-crop.x, 0), end = 32 - std::max(crop.x, 0);
        for (int c = 0; c < 3; ++c) {
            for (int row = 0; row < 32; ++row, out += 32) {
                const int sy = row + crop.y;
                if (unsigned(sy) >= 32) {
                    std::fill_n(out, 32, 0.f);
                    continue;
                }
                const auto* line = src + ((k * 3 + c) * 32 + sy) * 32;
                if (crop.flip) {
                    std::fill_n(out, 32 - end, 0.f);
                    for (int x = begin; x < end; ++x) out[31 - x] = lut[line[x + crop.x]];
                    std::fill_n(out + 32 - begin, begin, 0.f);
                } else {
                    std::fill_n(out, begin, 0.f);
                    for (int x = begin; x < end; ++x) out[x] = lut[line[x + crop.x]];
                    std::fill_n(out + end, 32 - end, 0.f);
                }
            }
        }
    }
    return {batch, targets};
}
