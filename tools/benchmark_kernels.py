# SPDX-License-Identifier: Apache-2.0
"""Interleave original, packed and PyTorch kernels on one CUDA stream.

Run from the repo with python -m tools.benchmark_kernels. To compare builds,
save the original snngrow_backend*.so before rebuilding and use --baseline.
Only load a trusted extension built with the same CUDA/PyTorch/Python ABI.
"""
import argparse
import importlib.util
import json
import random
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
import snngrow_backend as ext


def previous(path):
    spec = importlib.util.spec_from_file_location("baseline.snngrow_backend", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.packed_linear_cuda is ext.packed_linear_cuda:
        raise RuntimeError("Expected two independent extensions")
    return mod


def stats(times):
    m = median(times)
    return {"median_us": round(m, 3), "mad_us": round(median(abs(t - m) for t in times), 3),
            "p10_us": round(sorted(times)[len(times) // 10], 3)}


def measure(calls, args, *, atol=1e-5, rtol=1e-5):
    """Check outputs first. Capture multiple calls to amortize replay overhead."""
    ref = calls["torch"]()
    for fn in calls.values():
        torch.testing.assert_close(fn(), ref, atol=atol, rtol=rtol)
        for _ in range(4):
            fn()
    stream = torch.cuda.current_stream()
    stream.synchronize()
    runners = {}
    for name, fn in calls.items():
        if args.eager:
            def run(call=fn):
                for _ in range(args.inner):
                    call()
            runners[name] = run
        else:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(args.inner):
                    result = fn()
            graph.replay()
            torch.testing.assert_close(result, ref, atol=atol, rtol=rtol)
            runners[name] = graph.replay
    # Keep event insertion off the synchronization path between methods.
    samples = {key: [] for key in calls}
    order = list(calls)
    rng = random.Random(args.seed)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            runners[name]()
            end.record()
            samples[name].append((start, end))
    stream.synchronize()
    return {k: stats([a.elapsed_time(b) * 1000 / args.inner for a, b in pairs])
            for k, pairs in samples.items()}


def values(*shape):
    # Exact dyadic values distinguish indexing defects from reduction order.
    return torch.randint(-8, 9, shape, device="cuda").float() / 64


def linear(args, old, m, k, n, rate):
    x = torch.rand(m, k, device="cuda") < rate
    data, xf = ext.pack_cuda(x), x.float()
    w, g = values(n, k), values(m, n)
    wt = w.t().contiguous()
    im = wt.t()
    fwd = {"torch": lambda: F.linear(xf, w),
           "packed": lambda: ext.packed_linear_cuda(data, w, m),
           "input_major": lambda: ext.packed_linear_cuda(data, im, m),
           "cutlass_bool": lambda: ext.spike_gemm_cuda(x, wt)}
    dw = {"torch": lambda: g.t() @ xf,
          "packed": lambda: ext.packed_linear_dw_cuda(data, g, k)}
    dx = {"torch": lambda: g @ w, "cublas": lambda: ext.packed_linear_dx_cuda(g, w),
          "input_major": lambda: ext.packed_linear_dx_cuda(g, im)}
    if old:
        fwd["base"] = lambda: old.packed_linear_cuda(data, w, m)
        dw["base"] = lambda: old.packed_linear_dw_cuda(data, g, k)
        dx["base_input_major"] = lambda: old.packed_linear_dx_cuda(g, im)
    return {"input": list(x.shape), "weight": list(w.shape), "rate": x.float().mean().item(),
            "forward": measure(fwd, args), "dw": measure(dw, args), "dx": measure(dx, args)}


def conv(args, old, batch, channels, size, outputs, kernel, rate):
    shape = (batch, channels, size, size)
    x = torch.rand(shape, device="cuda") < rate
    data, xf = ext.pack_cuda(x), x.float()
    w = values(outputs, channels, kernel, kernel)
    g = values(batch, outputs, size, size)
    pad = kernel // 2
    pars = ((1, 1), (pad, pad), (1, 1), 1)
    fwd = {"torch": lambda: F.conv2d(xf, w, padding=pad),
           "packed": lambda: ext.packed_conv2d_cuda(data, w, shape, *pars)}
    dw = {"torch": lambda: torch.nn.grad.conv2d_weight(xf, w.shape, g, padding=pad),
          "packed": lambda: ext.packed_conv2d_dw_cuda(data, g, shape, w.shape[2:], *pars)}
    dx = {"torch": lambda: torch.nn.grad.conv2d_input(shape, w, g, padding=pad)}
    if kernel == 1:
        dx["cublas"] = lambda: ext.pointwise_dx_cuda(g, w)
    if old:
        fwd["base"] = lambda: old.packed_conv2d_cuda(data, w, shape, *pars)
        dw["base"] = lambda: old.packed_conv2d_dw_cuda(data, g, shape, w.shape[2:], *pars)
    return {"input": list(shape), "weight": list(w.shape), "rate": x.float().mean().item(),
            "forward": measure(fwd, args), "dw": measure(dw, args), "dx": measure(dx, args)}


CASES = {
    "linear": (linear, (256, 512, 256)),
    "wide": (linear, (128, 1024, 512)),
    "head": (linear, (8, 8192, 10)),
    "conv16": (conv, (8, 16, 16, 32, 3)),
    "conv32": (conv, (8, 32, 32, 64, 3)),
    "pointwise": (conv, (8, 32, 32, 64, 1)),
}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--rates", nargs="+", type=float, default=[.1])
    p.add_argument("--eager", action="store_true")
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--inner", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if min(args.inner, args.repeats) < 1 or not all(0 <= r <= 1 for r in args.rates):
        p.error("positive timing counts and rates in [0, 1] required")
    old = previous(args.baseline.resolve()) if args.baseline else None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "tf32": False, "baseline": old is not None,
              "mode": "eager" if args.eager else "graph", "repeats": args.repeats,
              "inner": args.inner, "seed": args.seed, "runs": []}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for rate in args.rates:
            for key in args.cases:
                fn, shape = CASES[key]
                run = fn(args, old, *shape, rate)
                report["runs"].append({"case": key, "target": rate, **run})
    stream.synchronize()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
