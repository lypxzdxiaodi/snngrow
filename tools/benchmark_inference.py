# SPDX-License-Identifier: Apache-2.0
"""Interleave four packed inference modes with the CIFAR reference models.

python -m tools.benchmark_inference --resume runs/cifar/best.pt --batch-size 16 \
    --max-eval-batches 32 --test --output inference.json

Graph capture uses the first evaluation shape. If the split ends in a
shorter batch, omit that batch for every method and report the omission.
All packed methods use cold dispatch, even for calibrated checkpoints.
"""
import gc
from contextlib import contextmanager
from functools import partial
from itertools import chain, islice
from time import perf_counter_ns

import torch

from . import compare_cifar


def _memory():
    """Measure retained memory after releasing free, non-captured blocks."""
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == device]
    # Older PyTorch releases omit the pool ID. Never infer zero graph
    # residency from a small active allocation or an absent field.
    private = None
    if segments and all("segment_pool_id" in s for s in segments):
        private = sum(s["total_size"] for s in segments if any(s["segment_pool_id"]))
    return dict(allocated_bytes=allocated, reserved_bytes=reserved,
                private_pool_reserved_bytes=private), segments


def _snapshot(model, segments):
    # Count each backing storage only once, including the frozen BN buffers.
    # Prefer its allocator block size so rounding is not charged to the graph.
    storage = {}
    for tensor in chain(model.parameters(), model.buffers()):
        value = tensor.untyped_storage()
        if value.nbytes():
            storage[value.data_ptr()] = value.nbytes()
    blocks = {}
    for segment in segments:
        address = segment["address"]
        for block in segment["blocks"]:
            if block["state"] == "active_allocated":
                blocks[block.get("address", address)] = block["size"]
            address += block["size"]
    return dict(snapshot_storage_bytes=sum(storage.values()),
                snapshot_allocated_bytes=sum(blocks.get(addr, size) for addr, size in storage.items()),
                snapshot_blocks_identified=all(addr in blocks for addr in storage))


def _residency(before, after, snapshot):
    allocated = after["allocated_bytes"] - before["allocated_bytes"]
    reserved = after["reserved_bytes"] - before["reserved_bytes"]
    pools = [m["private_pool_reserved_bytes"] for m in (before, after)]
    weight = snapshot["snapshot_allocated_bytes"]
    return dict(before=before, after=after, **snapshot,
                added_allocated_bytes=allocated, added_reserved_bytes=reserved,
                extra_allocated_bytes=max(0, allocated - weight),
                extra_reserved_estimate_bytes=max(0, reserved - weight),
                private_pool_added_bytes=None if None in pools else pools[1] - pools[0])


class _Runner:
    def __init__(self, *, graph, fuse):
        self.graph, self.fuse = graph, fuse

    @torch.no_grad()
    def prepare(self, model, x):
        from snngrow.experimental import PackedInference

        before, _ = _memory()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        self.run = PackedInference(model, x, graph=self.graph, fuse=self.fuse)
        self.run(x)
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) * .001
        peak = torch.cuda.max_memory_allocated() - before["allocated_bytes"]
        after, segments = _memory()
        snapshot = _snapshot(self.run.model, segments)
        self.info = dict(graph=self.run.captured, fuse=self.run.fused, setup_us=elapsed,
                         setup_peak_added_bytes=peak, **_residency(before, after, snapshot))

    def __call__(self, packed):
        return self.run(packed)


@contextmanager
def _cold_dispatch(model, checkpoint_calibration_present):
    """Observe actual ADD choices during the first untimed eager warmup."""
    from snngrow.experimental import PackedConvBNNeuron

    model.clear_schedule_()
    layers, handles = {}, []
    report = dict(cold_dispatch=True, calibration_applied=False,
                  checkpoint_calibration_present=checkpoint_calibration_present,
                  training_replay=False, memory_policy=None,
                  add_backend=model.add_backend if model.sew == "ADD" else None,
                  add_layers=layers)

    def remove():
        while handles:
            handles.pop().remove()

    def watch(name, unit):
        # sum_current invokes conv for every term on the separate path.
        # The fused CUDA path reads the weights directly and bypasses conv.
        def branch(module, args):
            if isinstance(args[0], tuple):
                layers[name] = dict(terms=len(args[0]), backend=module.add_backend, mode="fused")

        def separate(module, args):
            if name in layers:
                layers[name]["mode"] = "separate"

        handles.append(unit.register_forward_pre_hook(branch))
        handles.append(unit.conv.register_forward_pre_hook(separate))

    def finish(module, args, result):
        plan = module._active_schedule
        report["memory_policy"] = plan[1] if plan else ("replay" if module.memory_efficient else "saved")
        # Remove observers before the model is copied, captured or timed.
        remove()

    if model.sew == "ADD":
        for name, unit in model.named_modules():
            if isinstance(unit, PackedConvBNNeuron):
                watch(name, unit)
    handles.append(model.register_forward_hook(finish))
    try:
        yield report
    finally:
        remove()


def _evaluate(config, models, loader, training_probe, *, checkpoint_calibration_present=False):
    runners = dict(packed_graph=_Runner(graph=True, fuse=False),
                   packed_fuse=_Runner(graph=False, fuse=True),
                   packed_graph_fuse=_Runner(graph=True, fuse=True))
    available = len(loader.dataset)
    limit = min(config.max_eval_batches, max(1, available // config.batch_size))
    with _cold_dispatch(models["packed"], checkpoint_calibration_present) as dispatch:
        result = compare_cifar._compare(config, models, islice(loader, limit), training_probe,
                                        runners=runners)
    setup = {name: runner.info for name, runner in runners.items()}
    for name, info in setup.items():
        row = result["eval"][name]
        row["non_model_active_plus_call_peak_bytes"] = (
            info["extra_allocated_bytes"] + row["peak_added_bytes"])
    result.update(
        setup=setup, dispatch=dispatch, captured_batch_size=min(config.batch_size, available),
        excluded_tail_samples=min(available, config.max_eval_batches * config.batch_size) - result["samples"],
        timing="Interleaved, synchronized wall clock including SJ reset and graph input/output copies",
        excluded="Loader, H2D, encoding, unpacking, snapshot setup, scoring and training probe",
        setup_note="Construction and one warm invocation, including capture. Setup peaks include snapshots.",
        peak="Per-call incremental PyTorch allocations beyond already resident models and graphs",
        dispatch_note=("All packed modes use the same cold policy. ADD paths are observed on the "
                       "first eager warmup. The memory policy selects training replay only when "
                       "gradients are enabled. Checkpoint calibration is deliberately ignored."),
        resident_note=("non_model_active_plus_call_peak_bytes counts active allocations beyond the "
                       "snapshot plus the incremental call peak. It excludes snapshot storage and "
                       "inactive blocks held by graph pools, so it cannot measure deployment memory. "
                       "Reserved deltas depend on allocator reuse and setup order in this shared "
                       "process. Snapshot and private pool figures overlap other counters and "
                       "must not be added together. Null means allocator pool IDs were unavailable."),
    )
    return result


def main(argv=None):
    args, config, saved = compare_cifar._arguments(argv, description=__doc__, batch_size=16, batches=32)
    evaluate = partial(_evaluate, checkpoint_calibration_present=saved.get("calibration") is not None)
    return compare_cifar._run(args, config, saved, evaluate)


if __name__ == "__main__":
    main()
