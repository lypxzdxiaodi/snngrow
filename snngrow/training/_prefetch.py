# SPDX-License-Identifier: Apache-2.0
"""One-batch lookahead for the built-in CIFAR trainer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice

import torch


@contextmanager
def batches(loader, limit, enabled, *, defer_first=False):
    """Yield (images, labels, original CPU labels) in sampler order.

    Only one producer touches the loader. Do not read past an epoch limit.
    Keep the original labels for input audits without a device round trip.
    """
    if not enabled:
        yield ((x, y, y) for x, y in islice(loader, limit))
        return
    from ._cifar_batch import _IndexedBatch
    if loader.num_workers or not isinstance(loader.collate_fn, _IndexedBatch):
        raise ValueError("async_prefetch requires native pinned CIFAR collation with zero workers")
    count = len(loader) if limit is None else min(len(loader), limit)
    device = torch.cuda.current_device()
    copy_stream = torch.cuda.Stream(device=device)
    it = iter(loader)

    def prepare():
        with torch.cuda.device(device), torch.cuda.stream(copy_stream):
            x, y = next(it)
            if not x.is_pinned() or not y.is_pinned():
                raise RuntimeError("expected pinned CIFAR inputs")
            # Torch's pinned allocator tracks the asynchronous DMA.
            return (x.cuda(non_blocking=True), y.cuda(non_blocking=True),
                    y, copy_stream.record_event())

    def consume(pool):
        # Calibration or CUDA Graph capture may allocate or reset RNGs.
        # Start lookahead only after the first such step has completed.
        first = int(defer_first and count > 0)
        if first:
            x, y = next(it)
            yield x, y, y
        if first == count:
            return
        pending = pool.submit(prepare)
        for i in range(first, count):
            x, y, host_labels, ready = pending.result()
            using = torch.cuda.current_stream(device)
            using.wait_event(ready)
            x.record_stream(using)
            y.record_stream(using)
            if i + 1 < count:
                pending = pool.submit(prepare)
            yield x, y, host_labels

    # Join the producer on failure too, before the caller restores CPU RNGs.
    with ThreadPoolExecutor(max_workers=1) as pool:
        yield consume(pool)
