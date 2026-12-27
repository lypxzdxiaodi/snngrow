# SPDX-License-Identifier: Apache-2.0
"""One-time packed weight calibration, then time independent held-out samples."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import snngrow_backend as ext

from snngrow.experimental import PackedSpikes, PackedLinear
from .benchmark_kernels import measure, previous, values


def events(m, k, rate, pattern):
    x = torch.rand(m, k, device="cuda")
    if pattern == "burst":
        # 3/16 on one row out of four. Mean is below 6.25% but the slowest
        # row takes much longer than its neighbours in an event-only loop.
        x[1::4] = 1.
        x[2::4] = 1.
        x[3::4] = 1.
    return x < rate


def linear(args, old, dims, rate, pattern):
    m, k, n = dims
    layer = PackedLinear(k, n, bias=False, device="cuda", backend="cuda")
    w = values(n, k)
    layer.weight.copy_(w)
    im = w.t().contiguous().t()
    samples = [PackedSpikes.from_bool(events(m,k,rate,pattern)) for _ in range(2)]
    calibration = layer.calibrate_layout_(samples)
    x = events(m,k,rate,pattern)
    xf, b = x.float(), ext.pack_cuda(x)
    calls = {"torch": lambda: F.linear(xf, w),
             "row": lambda: ext.packed_linear_cuda(b,w,m),
             "im": lambda: ext.packed_linear_cuda(b,im,m),
             "selected": lambda: ext.packed_linear_cuda(b,layer.weight,m)}
    if old:
        calls["old_im"] = lambda: old.packed_linear_cuda(b,im,m)
        calls["old_row"] = lambda: old.packed_linear_cuda(b,w,m)
    return {"dims": dims, "pattern": pattern, "target": rate, "rate": xf.mean().item(),
            "calibration": calibration, "times": measure(calls,args)}


def grouped(args):
    g = values(8,64,32,32).contiguous(memory_format=torch.channels_last)
    w = values(64,8,1,1)
    shape = (8,32,32,32)
    return measure({"torch": lambda: torch.nn.grad.conv2d_input(shape,w,g,groups=4),
                    "cublas": lambda: ext.grouped_pointwise_dx_cuda(g,w,4)}, args)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--repeats", type=int, default=17)
    p.add_argument("--inner", type=int, default=5)
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()
    if min(args.inner,args.repeats)<1:
        p.error("positive timing counts required")
    old = previous(args.baseline.resolve()) if args.baseline else None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        runs = [linear(args,old,dims,rate,"uniform")
                for dims in ((128,1024,512),(256,2048,1024),(127,1024,512))
                for rate in (.001,.01,.1,.5)]
        runs.append(linear(args,old,(128,1024,512),.1875,"burst"))
        dx = grouped(args)
    stream.synchronize()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          tf32=False, seed=args.seed, repeats=args.repeats, inner=args.inner,
                          eager=args.eager, runs=runs, grouped_pointwise_dx=dx), indent=2))


if __name__ == "__main__":
    main()
