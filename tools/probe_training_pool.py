# SPDX-License-Identifier: Apache-2.0
"""Measure native CUDA graph reservations on packed SEW-ResNet18.

python -m tools.probe_training_pool --batch-size 32 64 --replays 8

For optional gross board energy, expose one idle GPU and add --device-index
with its physical NVML index. Short counter windows can be noisy.

The input is synthetic. This checks replay equivalence and private-pool
residency. Capture peaks start after an eager reference step and include
warmup, graph search and live momentum. Optional timed replays reuse the
same input, skip data I/O and follow the three exactness checks.
"""
import argparse
import copy
import gc
import json
from time import perf_counter_ns

import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet, PackedSpikes, PackedTrainingGraph


def _energy_start(board):
    if board is not None:
        board.sample()
        return board.energy()


def _energy_delta(board, start):
    if board is not None:
        delta = board.energy() - start
        board.sample()
        if delta <= 0:
            raise RuntimeError("NVML energy did not advance")
        return delta


def _capture(net, opt, example, amp, board=None):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    energy = _energy_start(board)
    start = perf_counter_ns()
    graph = PackedTrainingGraph(net, *example, optimizer=opt, compact_pool=True, amp_dtype=amp)
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) * .001
    capture_mj = _energy_delta(board, energy)
    owner = graph._graph.pool()
    segments = [s for s in torch.cuda.memory_snapshot() if s.get("segment_pool_id") == owner
                and s["device"] == torch.cuda.current_device()]
    if not segments:
        raise RuntimeError("requires native allocator snapshots with segment_pool_id")
    stats = graph.reuse_stats
    result = dict(pool_bytes=sum(s["total_size"] for s in segments),
                  segments=len(segments), capture_us=elapsed, capture_mJ=capture_mj,
                  peak_added_bytes=torch.cuda.max_memory_allocated() - allocated,
                  peak_reserved_added_bytes=torch.cuda.max_memory_reserved() - reserved,
                  resident_added_bytes=torch.cuda.memory_reserved() - reserved,
                  sgd_captures=stats.get("sgd_captures", stats["capture_records"]),
                  deferred_momentum_bytes=stats.get("deferred_momentum_bytes", 0),
                  skipped_gc=stats.get("skipped_gc", False),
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


def probe(size, amp, replay, replays=0, board=None):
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
    cold, search = _capture(net, opt, example, amp, board)
    del cold
    gc.collect()
    torch.cuda.empty_cache()
    graph, restored = _capture(net, opt, example, amp, board)
    if not restored["hit"] or restored["records"] != 1:
        raise RuntimeError("expected a single cached capture")
    for i, data in enumerate((example, batch(max(1, size // 2)), batch(size))):
        if i:
            expected = _step(ref, control, data, amp)
        actual = _step(net, opt, data, amp) if i == 1 else graph(*data)
        target = expected, ref.state_dict(), control.state_dict(), [p.grad for p in ref.parameters()]
        got = actual, net.state_dict(), opt.state_dict(), [p.grad for p in net.parameters()]
        torch.testing.assert_close(got, target, rtol=0., atol=0.)
    replay_us = replay_mj = None
    if replays:
        torch.cuda.synchronize()
        energy = _energy_start(board)
        start = perf_counter_ns()
        for _ in range(replays):
            graph(*example)
        torch.cuda.synchronize()
        replay_us = (perf_counter_ns() - start) * .001 / replays
        replay_mj = _energy_delta(board, energy)
    return dict(batch_size=size, search=search, cached=restored, exact_updates=3,
                replay_mJ=replay_mj, peak_C=board.peak if board else None,
                timed_replays=replays, mean_replay_us=replay_us)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", nargs="+", type=int, default=[32, 64])
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--save-current", action="store_true")
    p.add_argument("--replays", type=int, default=0)
    p.add_argument("--device-index", type=int, help="physical NVML device index")
    args = p.parse_args()
    board = None
    if args.device_index is not None:
        from .benchmark_tile_energy import Board
        board = Board(args.device_index)
        board.attach()
    if args.replays < 0:
        p.error("replays must be nonnegative")
    if min(args.batch_size) < 2 or torch.cuda.get_allocator_backend() != "native":
        p.error("use a native allocator and a batch size of at least two")
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        for size in args.batch_size:
            result = probe(size, torch.bfloat16 if args.bf16 else None,
                           not args.save_current, args.replays, board)
            print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                  bf16=args.bf16, save_current=args.save_current, **result)), flush=True)


if __name__ == "__main__":
    main()
