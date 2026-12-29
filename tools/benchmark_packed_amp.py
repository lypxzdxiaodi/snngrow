# SPDX-License-Identifier: Apache-2.0
"""Time CUDA autocast and FP32 packed synapses with shared multistep inputs.

Run with python -m tools.benchmark_packed_amp --output results.json.
Input preparation and surrogate derivatives are outside the timed region.
Forward/backward includes dInput, dWeight and dBias. Linear dInput uses
the SNNGrow cuBLAS wrapper. Autocast includes per-call weight conversion.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from snngrow.experimental import packed_conv2d, packed_linear, packed_sigmoid
from .benchmark_kernels import measure


# [time, batch, ...], weight shape. Both paths flatten the same T*N axis.
CASES = {
    "linear": ((4, 32, 512), (256, 512)),
    "wide": ((4, 32, 1024), (512, 1024)),
    "conv16": ((4, 2, 16, 16, 16), (32, 16, 3, 3)),
    "conv32": ((4, 2, 32, 32, 32), (64, 32, 3, 3)),
}


def dyadic(shape):
    # Leave room for exact BF16 sums. Still report any rounding in PyTorch's
    # narrow current and gradients separately from timing.
    return torch.randint(-1, 2, shape, device="cuda").float().div_(64)


def benchmark(args, case, dtype):
    torch.manual_seed(args.seed + list(CASES).index(case))
    shape, filter_shape = CASES[case]
    conv = len(filter_shape) == 4
    events = torch.rand(shape, device="cuda") < .1
    dense = events.float().requires_grad_()
    packed = packed_sigmoid((dense.detach() - .5).requires_grad_(), backend="cuda")
    weight = dyadic(filter_shape).requires_grad_()
    bias = dyadic((filter_shape[0],)).requires_grad_()
    grad = dyadic((*shape[:2], filter_shape[0], *shape[3:]))

    def project(native):
        if native:
            if conv:
                return packed_conv2d(packed, weight, bias, padding=1, backend="cuda")
            return packed_linear(packed, weight, bias, backend="cuda")
        flat = dense.flatten(0, 1)
        out = F.conv2d(flat, weight, bias, padding=1) if conv else F.linear(flat, weight, bias)
        return out.view_as(grad).float()

    def invoke(native, mixed, backward):
        with torch.set_grad_enabled(backward):
            with torch.autocast("cuda", enabled=mixed, dtype=dtype, cache_enabled=False):
                out = project(native)
            if not backward:
                return out
            # Stop at dL/dSpike so no threshold or surrogate math enters
            # the comparison. The packed edge has one scalar of storage.
            inputs = (packed._carrier if native else dense, weight, bias)
            grads = torch.autograd.grad(out, inputs, grad)
            return (out.detach(), *grads)

    def calls(backward):
        return {"torch": lambda: invoke(False, True, backward),
                "packed_fp32": lambda: invoke(True, False, backward),
                "packed_amp": lambda: invoke(True, True, backward)}

    reference = invoke(False, False, True)
    errors = {}
    for name, call in calls(True).items():
        result = call()
        torch.testing.assert_close(result, reference, atol=1e-5, rtol=8e-3)
        errors[name] = {key: (actual - ref).abs().max().item()
                        for key, actual, ref in zip(("out", "dx", "dw", "db"), result, reference)}
    return {"case": case, "dtype": str(dtype).split(".")[-1], "input": list(shape),
            "weight": list(filter_shape), "rate": events.float().mean().item(),
            "max_abs_vs_fp32": errors,
            "forward": measure(calls(False), args, atol=1e-5, rtol=8e-3),
            "forward_backward": measure(calls(True), args, atol=1e-5, rtol=8e-3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--inner", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if min(args.inner, args.repeats) <= 0:
        parser.error("--repeats and --inner must be positive")
    if not torch.cuda.is_available():
        parser.error("a CUDA device and the packed AMP extension are required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "tf32": False, "cache_enabled": False,
              "mode": "eager" if args.eager else "graph", "seed": args.seed,
              "inner": args.inner, "repeats": args.repeats, "target": .1,
              "bf16_supported": torch.cuda.is_bf16_supported(), "runs": []}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for dtype in (torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not report["bf16_supported"]:
                continue
            for case in args.cases:
                report["runs"].append(benchmark(args, case, dtype))
    stream.synchronize()
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
