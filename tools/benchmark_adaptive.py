# SPDX-License-Identifier: Apache-2.0
"""Compare f15d475, adaptive kernels and PyTorch on identical local inputs.

Run python -m tools.benchmark_adaptive --baseline /trusted/old/snngrow_backend.so
with the same Python/PyTorch/CUDA ABI as the installed extension.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import snngrow_backend as ext

from snngrow.base import SpikeTensor
from snngrow.experimental import PackedSpikes
from .benchmark_kernels import measure, previous, values


def row(r, case, stage, inputs, args, calls):
    return dict(case=case, stage=stage, shape=inputs, target=r,
                times=measure(calls, args, atol=2e-5, rtol=2e-5))


def linear(args, old, case, dims, rate):
    m, k, n = dims
    x = torch.rand(m, k, device="cuda") < rate
    b, xf, w = ext.pack_cuda(x), x.float(), values(n, k)
    im = w.t().contiguous().t()
    calls = {"torch": lambda: F.linear(xf, w),
             "row": lambda: ext.packed_linear_cuda(b, w, m),
             "im": lambda: ext.packed_linear_cuda(b, im, m)}
    if old:
        calls.update(base=lambda: old.packed_linear_cuda(b, w, m),
                     base_im=lambda: old.packed_linear_cuda(b, im, m))
    result = row(rate, case, "fwd", dims, args, calls)
    result["rate"] = x.float().mean().item()
    # Descriptive statistics only. The timed calls make the decision anew.
    occupied = x.reshape(-1, 4, k // 1024, 32, 32).any(4).any(1).sum(-1)
    result["row_sparse_fraction"] = (occupied <= 16).float().mean().item()
    vector = n % 64 == 0 and m * n >= 131072
    tile = (8 if vector else 4) * k
    pop = x.reshape(-1, tile // k, k).sum(2)
    routed = ((pop.sum(1) <= tile // (8 if vector else 16)) &
              (pop.amax(1) <= k // (4 if vector else 8)))
    result["im_sparse_fraction"] = routed.float().mean().item()
    return result


def conv(args, old, case, dims, rate, backward=False):
    b, c, hw, o = dims
    shape = b, c, hw, hw
    x = torch.rand(*shape, device="cuda") < rate
    bits, xf, w = ext.pack_cuda(x), x.float(), values(o, c, 3, 3)
    pars = ((1, 1), (1, 1), (1, 1), 1)
    if backward:
        g = values(b, o, hw, hw)
        calls = {"torch": lambda: torch.nn.grad.conv2d_weight(xf, w.shape, g, padding=1),
                 "packed": lambda: ext.packed_conv2d_dw_cuda(bits, g, shape, (3, 3), *pars)}
        if old:
            calls["base"] = lambda: old.packed_conv2d_dw_cuda(bits, g, shape, (3, 3), *pars)
    else:
        calls = {"torch": lambda: F.conv2d(xf, w, padding=1),
                 "packed": lambda: ext.packed_conv2d_cuda(bits, w, shape, *pars)}
        if old:
            calls["base"] = lambda: old.packed_conv2d_cuda(bits, w, shape, *pars)
    result = row(rate, case, "dw" if backward else "fwd", dims, args, calls)
    result["rate"] = x.float().mean().item()
    return result


def extra(args, old):
    w = values(1024, 2048)
    g = values(1, 1024).expand(256, -1)
    calls = {"torch": lambda: g @ w,
             "packed": lambda: ext.packed_linear_dx_cuda(g, w)}
    if old:
        calls["base"] = lambda: old.packed_linear_dx_cuda(g, w)
    yield row(None, "broadcast_linear", "dx", [256, 2048, 1024], args, calls)
    w = values(64, 32, 1, 1)
    g = values(8, 64, 32, 32).contiguous(memory_format=torch.channels_last)
    shape = [8, 32, 32, 32]
    calls = {"torch": lambda: torch.nn.grad.conv2d_input(shape, w, g),
             "packed": lambda: ext.pointwise_dx_cuda(g, w)}
    if old:
        calls["base"] = lambda: old.pointwise_dx_cuda(g, w)
    yield row(None, "channels_last", "dx", shape, args, calls)
    x = torch.rand(1024, 1024, device="cuda") < .1
    s, legacy, xf = PackedSpikes.from_bool(x), SpikeTensor(x), x.float()
    for name, a in [("scalar", -1.25), ("tensor", values(*x.shape)),
                    ("row_scale", values(1024, 1))]:
        # Legacy f15d475 multiplied an explicit FP32 cast of byte-bool spikes.
        calls = {"torch": lambda: xf * a, "base": lambda: x.float() * a,
                 "legacy": lambda: legacy * a, "packed": lambda: s * a}
        yield row(.1, name, "mul", list(x.shape), args, calls)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline")
    p.add_argument("--rates", nargs="+", type=float, default=[.001, .01, .03, .05, .1, .5])
    p.add_argument("--eager", action="store_true")
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--inner", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if min(args.inner, args.repeats) < 1 or not all(0 <= r <= 1 for r in args.rates):
        p.error("positive timing counts and rates in [0, 1] required")
    old = previous(Path(args.baseline).resolve()) if args.baseline else None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    runs = []
    with torch.cuda.stream(stream):
        for rate in args.rates:
            runs.append(linear(args, old, "wide", [128, 1024, 512], rate))
            runs.append(linear(args, old, "xl", [256, 2048, 1024], rate))
            runs.append(conv(args, old, "conv32", [8, 32, 32, 64], rate))
            runs.append(conv(args, old, "conv64", [4, 32, 64, 64], rate))
        for case, dims in [("conv32", [8, 32, 32, 64]), ("conv64", [4, 32, 64, 64])]:
            runs.append(conv(args, old, case, dims, .1, backward=True))
        runs.extend(extra(args, old))
    stream.synchronize()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          tf32=False, baseline=old is not None, seed=args.seed, repeats=args.repeats,
                          inner=args.inner, eager=args.eager, runs=runs), indent=2))


if __name__ == "__main__":
    main()
