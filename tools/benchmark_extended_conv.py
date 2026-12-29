# SPDX-License-Identifier: Apache-2.0
"""Compare packed 3x3 forward and weight gradients to FP32 PyTorch.

Run python -m tools.benchmark_extended_conv --baseline PATH --rates .01 .1 .5
with a trusted 9ef8dd9 extension built against the same Python and PyTorch ABI.
The measured inputs are already packed or converted to float32.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import snngrow_backend as ext

from .benchmark_kernels import measure, previous, values


# NCHW, output channels, groups. conv32 exercises the previous fast path.
CASES = {
    "conv128": ((2, 16, 128, 128), 32, 1),
    "odd37": ((4, 15, 31, 37), 33, 1),
    "odd65": ((4, 16, 63, 65), 32, 1),
    "groups4": ((4, 32, 64, 64), 64, 4),
    "depthwise64": ((4, 32, 64, 64), 32, 32),
    "conv32": ((8, 32, 32, 32), 64, 1),
}


def benchmark(args, old, case, rate):
    shape, outputs, groups = CASES[case]
    batch, channels, h, w = shape
    # One reproducible draw per case. A higher target includes every event at
    # lower rates, and the weight and gradient samples stay fixed.
    torch.manual_seed(args.seed + list(CASES).index(case))
    events = torch.rand(shape, device="cuda") < rate
    data, dense = ext.pack_cuda(events), events.float()
    weight = values(outputs, channels // groups, 3, 3)
    grad = values(batch, outputs, h, w)
    cl, wc, gc = (v.contiguous(memory_format=torch.channels_last)
                  for v in (dense, weight, grad))
    params = (1, 1), (1, 1), (1, 1), groups
    fwd = {"torch": lambda: F.conv2d(dense, weight, padding=1, groups=groups),
           "channels_last": lambda: F.conv2d(cl, wc, padding=1, groups=groups),
           "packed": lambda: ext.packed_conv2d_cuda(data, weight, shape, *params)}
    dw = {"torch": lambda: torch.nn.grad.conv2d_weight(
              dense, weight.shape, grad, padding=1, groups=groups),
          "channels_last": lambda: torch.nn.grad.conv2d_weight(
              cl, weight.shape, gc, padding=1, groups=groups),
          "packed": lambda: ext.packed_conv2d_dw_cuda(data, grad, shape, (3, 3), *params)}
    if old is not None:
        fwd["base"] = lambda: old.packed_conv2d_cuda(data, weight, shape, *params)
        dw["base"] = lambda: old.packed_conv2d_dw_cuda(data, grad, shape, (3, 3), *params)
    return {"case": case, "input": list(shape), "weight": list(weight.shape),
            "groups": groups, "target": rate, "rate": dense.mean().item(),
            "forward": measure(fwd, args), "dw": measure(dw, args)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rates", nargs="+", type=float, default=[.1])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--inner", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.inner, args.repeats) < 1 or not all(0 <= r <= 1 for r in args.rates):
        parser.error("positive timing counts and rates in [0, 1] required")
    old = previous(args.baseline.resolve()) if args.baseline else None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "tf32": False, "baseline": old is not None,
              "mode": "eager" if args.eager else "graph", "seed": args.seed,
              "inner": args.inner, "repeats": args.repeats, "runs": []}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rate in args.rates:
            for case in args.cases:
                report["runs"].append(benchmark(args, old, case, rate))
    stream.synchronize()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
