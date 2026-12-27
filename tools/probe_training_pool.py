# SPDX-License-Identifier: Apache-2.0
"""Measure native CUDA graph reservations on packed SEW-ResNet18.

python -m tools.probe_training_pool --batch-size 32 64

The input is synthetic. This checks replay equivalence and private-pool
residency, not dataset accuracy, board memory or whole-job peak allocation.
"""
import argparse
import copy
import gc
import json
from time import perf_counter_ns

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet, PackedSpikes, PackedTrainingGraph


def _capture(net, opt, example, amp):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    graph = PackedTrainingGraph(net, *example, optimizer=opt, compact_pool=True, amp_dtype=amp)
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) * .001
    owner = graph._graph.pool()
    segments = [s for s in torch.cuda.memory_snapshot() if s.get("segment_pool_id") == owner
                and s["device"] == torch.cuda.current_device()]
    if not segments:
        raise RuntimeError("requires native allocator snapshots with segment_pool_id")
    stats = graph.reuse_stats
    result = dict(pool_bytes=sum(s["total_size"] for s in segments),
                  segments=len(segments), capture_us=elapsed,
                  selected_seed=stats["pool_seed_bytes"], measured=stats["capture_reserved_bytes"],
                  records=stats["capture_records"], hit=stats["pool_cache_hit"],
                  trials=stats["pool_trials"], refinements=stats.get("refined_seeds_bytes", []))
    return graph, result


def _step(net, opt, batch, amp):
    x, y = batch
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=amp is not None, dtype=amp, cache_enabled=False):
        logits = net(x)
        loss = cross_entropy(logits, y)
    loss.backward()
    opt.step()
    return loss.detach(), logits.detach()


def probe(size, amp, replay):
    torch.manual_seed(48)
    PackedTrainingGraph.clear_pool_cache()
    net = PackedResNet((2, 2, 2, 2), widths=(64, 128, 256, 512), device="cuda", num_classes=10,
                       small_stem=True, sew="ADD", bn_mode="torch", memory_efficient=replay)
    ref = copy.deepcopy(net)
    opt, control = [torch.optim.SGD(m.parameters(), lr=.004, momentum=.9, weight_decay=.0005)
                    for m in (net, ref)]

    def batch(n):
        return (PackedSpikes.from_bool(torch.rand(2, n, 3, 32, 32, device="cuda") < .4),
                torch.arange(n, device="cuda") % 10)

    example = batch(size)
    expected = _step(ref, control, example, amp)
    cold, search = _capture(net, opt, example, amp)
    del cold
    gc.collect()
    torch.cuda.empty_cache()
    graph, restored = _capture(net, opt, example, amp)
    if not restored["hit"] or restored["records"] != 1:
        raise RuntimeError("expected a single cached capture")
    for i, data in enumerate((example, batch(max(1, size // 2)), batch(size))):
        if i:
            expected = _step(ref, control, data, amp)
        actual = _step(net, opt, data, amp) if i == 1 else graph(*data)
        target = expected, ref.state_dict(), control.state_dict(), [p.grad for p in ref.parameters()]
        got = actual, net.state_dict(), opt.state_dict(), [p.grad for p in net.parameters()]
        torch.testing.assert_close(got, target, rtol=0., atol=0.)
    return dict(batch_size=size, search=search, cached=restored, exact_updates=3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", nargs="+", type=int, default=[32, 64])
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--save-current", action="store_true")
    args = p.parse_args()
    if min(args.batch_size) < 2 or torch.cuda.get_allocator_backend() != "native":
        p.error("use a native allocator and a batch size of at least two")
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        for size in args.batch_size:
            result = probe(size, torch.bfloat16 if args.bf16 else None, not args.save_current)
            print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                  bf16=args.bf16, save_current=args.save_current, **result)), flush=True)


if __name__ == "__main__":
    main()
