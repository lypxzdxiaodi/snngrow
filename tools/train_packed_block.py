# SPDX-License-Identifier: Apache-2.0
"""Eight local MNIST steps with packed spiking layers. Never downloads data."""
import json
import torch
from torchvision.datasets import MNIST
from snngrow.experimental import (
    PackedSpikes, PackedConv2d, PackedBatchNorm2d, PackedIFCell,
    PackedPLIFCell, PackedDropout, PackedResidual, PackedMaxPool2d, PackedLinear,
)

def main():
    torch.manual_seed(2026)
    dataset = MNIST("snngrow/datasets/mnist", train=True, download=False)
    conv = PackedConv2d(1, 8, 3, padding=1, bias=False, backend="cuda").cuda()
    depth = PackedConv2d(8, 8, 3, groups=8, padding=1, bias=False, backend="cuda").cuda()
    cell = PackedIFCell(v_threshold=.3, v_reset=None, backend="cuda")
    plif = PackedPLIFCell(v_threshold=.35, v_reset=None, backend="cuda").cuda()
    bn = PackedBatchNorm2d(8, backend="cuda").cuda()
    fire = PackedIFCell(v_threshold=.5, backend="cuda")
    join = PackedResidual("OR", backend="cuda")
    drop = PackedDropout(.2, locked=True, backend="cuda")
    pool = PackedMaxPool2d(2, backend="cuda")
    head = PackedLinear(8 * 14 * 14, 10, backend="cuda").cuda()
    modules = torch.nn.ModuleList([conv, depth, plif, bn, head])
    opt = torch.optim.Adam(modules.parameters(), lr=.001)
    order = torch.randperm(len(dataset))
    records = []
    for step in range(8):
        idx = order[step * 16:(step + 1) * 16]
        images = dataset.data[idx, None].cuda().float() / 255
        labels = dataset.targets[idx].cuda()
        events = torch.rand(4, *images.shape, device="cuda") < images
        opt.zero_grad(set_to_none=True)
        drop.reset()
        a = b = c = None
        logits = []
        for frame in events:
            skip, a = cell(conv(PackedSpikes.from_bool(frame)), a)
            response, b = plif(depth(skip), b)
            branch, c = fire(bn(response), c)
            features = pool(drop(join(skip, branch)))
            logits.append(head(features.flatten(1)))
        loss = torch.nn.functional.cross_entropy(torch.stack(logits).mean(0), labels)
        loss.backward()
        checks = torch.stack([p.grad.norm() for p in modules.parameters()])
        assert torch.isfinite(loss) and torch.isfinite(checks).all()
        assert (checks > 0).all()
        opt.step()
        records.append([loss.item(), *checks.tolist()])
    print(json.dumps(records))


if __name__ == "__main__":
    main()
