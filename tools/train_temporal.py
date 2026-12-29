# SPDX-License-Identifier: Apache-2.0
"""Bounded MNIST training check. Uses the local training split, never downloads."""
import argparse
import json
import torch
from torch import nn
from torchvision.datasets import MNIST

from snngrow.experimental import (
    PackedSpikes, PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedPLIFCell,
    PackedResidual, PackedDropout, PackedLinear,
)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = PackedConvBNNeuron(
            PackedConv2d(1, 8, 3, padding=1, bias=False, backend="cuda"),
            nn.BatchNorm2d(8), PackedIFCell(backend="cuda"))
        self.second = PackedConvBNNeuron(
            PackedConv2d(8, 8, 3, padding=1, groups=2, bias=False, backend="cuda"),
            nn.BatchNorm2d(8), PackedPLIFCell(backend="cuda"))
        self.drop = PackedDropout(.15, backend="cuda", step_mode="m")
        self.skip = PackedResidual("OR", backend="cuda")
        self.readout = PackedLinear(8 * 28 * 28, 10, backend="cuda")

    def forward(self, events):
        a, _ = self.first(PackedSpikes.from_bool(events))
        b, _ = self.second(a)
        kept = self.drop(self.skip(b, a))
        return self.readout(kept.flatten(2)).mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--compile", action="store_true")
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    args = p.parse_args()
    torch.manual_seed(2026)
    data = MNIST("snngrow/datasets/mnist", train=True, download=False)
    net = Network().cuda().train()
    run = torch.compile(net, fullgraph=True, dynamic=False) if args.compile else net
    opt = torch.optim.SGD(net.parameters(), lr=.01, momentum=.9)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    losses = []
    for start in range(0, 128, 16):
        rate = data.data[start:start + 16].cuda().float() / 255
        events = torch.rand(4, 16, 1, 28, 28, device="cuda") < rate[:, None]
        target = data.targets[start:start + 16].cuda()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=args.precision != "fp32", dtype=dtype):
            loss = nn.functional.cross_entropy(run(events), target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grads = torch.stack([param.grad.norm() for param in net.parameters()])
        if not (torch.isfinite(grads) & (grads > 0)).all().item():
            raise RuntimeError("disconnected or non-finite gradients")
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
    assert net.first.bn.num_batches_tracked.item() == len(losses)
    assert net.second.bn.num_batches_tracked.item() == len(losses)
    print(json.dumps(dict(compiled=args.compile, precision=args.precision,
                          losses=losses, w=net.second.cell.w.item(), scale=scaler.get_scale())))


if __name__ == "__main__":
    main()
