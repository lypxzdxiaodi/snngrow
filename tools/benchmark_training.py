# SPDX-License-Identifier: Apache-2.0
"""Profile the same temporal network on packed and PyTorch eager and graph paths.

Start with identical bool events and FP32 weights. Include packing, state updates,
spike generation, optional pooling, the classifier, and backward. No optimizer.
"""
import argparse
import json

import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (PackedLIFCell, PackedSpikes, packed_conv2d,
                                  packed_linear, packed_max_pool2d)
from .benchmark_kernels import measure, values


def training(args):
    events = torch.rand(args.steps, 8, 16, 16, 16, device="cuda") < args.rate
    params = (values(32, 16, 3, 3).requires_grad_(),
              values(10, 32 * (8 if args.pool else 16) ** 2).requires_grad_())
    wc, wh = params
    grad = values(8, 10)
    neuron = PackedLIFCell(v_threshold=.25, v_reset=None, backend="cuda")
    surrogate = Sigmoid(spike_out=False)

    def step(packed):
        state, logits = None, []
        for event in events:
            if packed:
                current = packed_conv2d(PackedSpikes.from_bool(event), wc, padding=1, backend="cuda")
                spikes, state = neuron(current, state)
                if args.pool:
                    spikes = packed_max_pool2d(spikes, 2, backend="cuda")
                logits.append(packed_linear(spikes.flatten(1), wh, backend="cuda"))
            else:
                current = F.conv2d(event.float(), wc, padding=1)
                prev = 0. if state is None else state
                voltage = prev + (current - prev) / 2
                spikes = surrogate(voltage - .25)
                state = voltage - .25 * spikes
                if args.pool:
                    spikes = F.max_pool2d(spikes, 2)
                logits.append(F.linear(spikes.flatten(1), wh))
        y = torch.stack(logits).mean(0)
        return y.detach(), *torch.autograd.grad(y, params, grad)

    calls = {"torch": lambda: step(False), "packed": lambda: step(True)}
    result = {}
    for name, fn in calls.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        result[name + "_peak_delta_bytes"] = torch.cuda.max_memory_allocated() - baseline
    # Check logits and both weight gradients before timing and after capture.
    for args.eager in (True, False):
        result["eager" if args.eager else "graph"] = measure(
            calls, args, atol=4e-5, rtol=2e-4)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--rate", type=float, default=.1)
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--inner", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if min(args.steps, args.inner, args.repeats) < 1 or not 0 <= args.rate <= 1:
        p.error("positive sizes and rate in [0, 1] required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "tf32": False, "settings": vars(args).copy()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for args.pool in (False, True):
            torch.manual_seed(args.seed)
            results["maxpool" if args.pool else "plain"] = training(args)
    stream.synchronize()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
