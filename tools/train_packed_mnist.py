# SPDX-License-Identifier: Apache-2.0
"""Bounded example. Expects an existing torchvision MNIST directory, no download."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST

from snngrow.experimental import PackedConv2d, PackedLIFCell, PackedLinear, PackedSpikes


class Classifier(nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.conv = PackedConv2d(1, 8, 3, stride=2, padding=1, backend=backend)
        self.lif = PackedLIFCell(v_threshold=.3, v_reset=None, backend=backend)
        self.readout = PackedLinear(8 * 14 * 14, 10, backend=backend)

    def forward(self, events):
        # Independent images in a batch, recurrent voltage across time only.
        state = None
        logits = []
        for frame in events:
            current = self.conv(PackedSpikes.from_bool(frame))
            spikes, state = self.lif(current, state)
            logits.append(self.readout(spikes.flatten(1)))
        return torch.stack(logits).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="parent of MNIST/raw")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.timesteps) < 1:
        parser.error("steps, batch size and timesteps must be positive")
    torch.manual_seed(2026)
    dataset = MNIST(args.data, train=True, download=False)
    device = torch.device(args.device)
    model = Classifier("cuda" if device.type == "cuda" else "reference").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    order = torch.randperm(len(dataset))
    losses, norms = [], []
    for step in range(args.steps):
        idx = order[(step * args.batch_size + torch.arange(args.batch_size)) % len(dataset)]
        images = dataset.data[idx, None].to(device).float() / 255
        target = dataset.targets[idx].to(device)
        # Bernoulli rate encoding. No implicit conversion of analog pixels to spikes.
        events = torch.rand(args.timesteps, *images.shape, device=device) < images
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(events), target)
        loss.backward()
        norm = model.conv.weight.grad.norm()
        if not torch.isfinite(loss) or not torch.isfinite(norm) or norm == 0:
            raise RuntimeError("expected finite loss and finite nonzero conv gradient")
        opt.step()
        losses.append(loss.item())
        norms.append(norm.item())
    print(json.dumps({"steps": args.steps, "timesteps": args.timesteps,
                      "batch_size": args.batch_size, "loss": losses,
                      "conv_grad_norm": norms, "device": args.device}))


if __name__ == "__main__":
    main()
