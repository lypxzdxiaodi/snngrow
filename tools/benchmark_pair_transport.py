# SPDX-License-Identifier: Apache-2.0
"""Round trip through pinned host memory for shared-weight ADD operands.

python -m tools.benchmark_pair_transport --batches 16 128 --output pair.json
One device, two directions. Excludes CPU work on a received message.
"""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import median
import time

import torch
from snngrow.experimental import PackedAddPair, PackedConv2d, PackedSpikes, packed_terms_conv2d
from snngrow.experimental._backend import cuda_extension


def _bounce(t):
    host = torch.empty_like(t, device="cpu", pin_memory=True)
    dest = torch.empty_like(t)

    def run(src):
        host.copy_(src, non_blocking=True)
        dest.copy_(host, non_blocking=True)
        return dest

    return run


@torch.no_grad()
def _case(n, args):
    shape = (n, 64, 32, 32)
    a, b = [PackedSpikes.from_bool(torch.rand(shape, device="cuda") < args.rate)
            for _ in range(2)]
    layer = PackedConv2d(64, 64, 3, padding=1, bias=False, backend="cuda").cuda()
    msg = PackedAddPair.from_spikes(a, b)
    left, right, wire = map(_bounce, (a._data, b._data, msg._data))

    # Also time the ideal contiguous 2-bit payload, already concatenated.
    joined = torch.cat((a._data, b._data))
    block = _bounce(joined)

    def raw():
        return left(a._data), right(b._data)

    def compact():
        data = PackedAddPair.from_spikes(a, b)._data
        return PackedAddPair._owned(wire(data), shape, a.numel).as_terms()

    def conv(terms):
        return packed_terms_conv2d(terms, layer, add_backend="ordered")

    # Only locally produced bytes cross this trusted loopback. Do not skip
    # PackedAddPair(payload, shape) validation for external payloads.
    u, v = raw()
    decoded = compact()
    assert torch.equal(u, a._data) and torch.equal(v, b._data)
    assert torch.equal(decoded[0]._data, u | v) and torch.equal(decoded[1]._data, u & v)
    assert torch.equal(conv((a, b)), conv(decoded))
    calls = dict(raw=raw, joined=lambda: block(joined), wire=lambda: wire(msg._data), round_trip=compact,
                 encode=lambda: PackedAddPair.from_spikes(a, b), decode=msg.as_terms,
                 conv=lambda: conv((a, b)), decode_conv=lambda: conv(msg.as_terms()))
    samples = {k: [] for k in calls}
    order = list(calls)
    rng = Random(args.seed)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for fn in calls.values():
        for _ in range(4):
            fn()
    torch.cuda.synchronize()
    for _ in range(args.repeats):
        rng.shuffle(order)
        for name in order:
            op = calls[name]
            start.record()
            for _ in range(args.inner):
                op()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / args.inner)
        time.sleep(.02)
    return dict(shape=shape, raw_bytes=a.storage_nbytes + b.storage_nbytes,
                message_bytes=msg.storage_nbytes, median_us={k: median(t) for k, t in samples.items()},
                samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", nargs="+", type=int, default=[16, 128])
    p.add_argument("--rate", type=float, default=.8)
    p.add_argument("--repeats", type=int, default=25)
    p.add_argument("--inner", type=int, default=5)
    p.add_argument("--seed", type=int, default=919)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.inner, args.repeats, *args.batches) < 1 or not 0 <= args.rate <= 1:
        p.error("positive counts and a firing rate between zero and one required")
    if not torch.cuda.is_available() or not hasattr(cuda_extension(), "encode_add_pair_cuda"):
        p.error("requires the CUDA pair transport extension")
    if args.output.exists():
        p.error("use a new output path")
    torch.manual_seed(args.seed)
    cases = [_case(n, args) for n in args.batches]
    for c in cases:
        print(c["shape"], c["message_bytes"], c["median_us"])
    with args.output.open("x", encoding="utf8") as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       rate=args.rate, seed=args.seed, repeats=args.repeats, inner=args.inner,
                       results=cases), f, indent=2)


if __name__ == "__main__":
    main()
