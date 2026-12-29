# SPDX-License-Identifier: Apache-2.0
"""Common paired measurement protocol for prepared GPU workloads."""
import math
from statistics import median
import time

import torch


def record(calls, active, elapsed, delta_mj):
    """Compute time and energy from the *same* interval, including idle time."""
    if (calls < 1 or not 0 < active <= elapsed or delta_mj <= 0
            or not all(map(math.isfinite, (calls, active, elapsed, delta_mj)))):
        raise RuntimeError("Invalid board energy interval")
    return dict(calls=calls, seconds=elapsed, duty=active / elapsed,
                active_us=active * 1e6 / calls, gross_us=elapsed * 1e6 / calls,
                energy_mJ=delta_mj, mJ_per_call=delta_mj / calls,
                mean_W=delta_mj / (1000. * elapsed))


def cool(board):
    time.sleep(.65)
    # Allow a warm adjacent GPU to cool slowly after a long training phase.
    # Keep checking the same temperature and process guards twice a second.
    for _ in range(180):
        if board.sample() <= 59:
            return
        time.sleep(.5)
    raise RuntimeError("Board did not cool between windows")


def measure(board, fn, seconds, *, calls=1, duty=1/3, sync=torch.cuda.synchronize):
    """Measure batches or graph submissions. fn() executes calls forwards.

    Approximately ten milliseconds of synchronized work per burst, followed
    by a proportional pause. Keep the pause in the NVML energy delta. The
    reported active time includes Python dispatch and the synchronization.
    """
    if not .05 <= duty <= .5 or not math.isfinite(seconds) or seconds < .5 or calls < 1:
        raise ValueError("expected 0.05 <= duty <= 0.5 and seconds >= 0.5")
    board.sample()
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    chunk = min(256, max(1, round(.010 / max(1e-6, time.perf_counter() - t0))))

    def burst():
        tick = time.perf_counter()
        for _ in range(chunk):
            fn()
        sync()
        active = time.perf_counter() - tick
        board.sample()
        time.sleep(active * (1. / duty - 1.))
        return active

    for _ in range(10):
        burst()
    start = board.energy()
    t0 = time.perf_counter()
    count, active = 0, 0.
    while time.perf_counter() - t0 < seconds:
        active += burst()
        count += chunk * calls
    elapsed = time.perf_counter() - t0
    delta = board.energy() - start
    board.sample()
    return record(count, active, elapsed, delta)


def summary(records, samples=1):
    """Medians for display, pooled counters for exact P × time attribution."""
    if not records or samples < 1:
        raise ValueError("need at least one complete interval and one sample")
    pooled = record(sum(r["calls"] for r in records),
                    sum(r["duty"] * r["seconds"] for r in records),
                    sum(r["seconds"] for r in records),
                    sum(r["energy_mJ"] for r in records))
    return dict(pooled=pooled, median_mJ=median(r["mJ_per_call"] for r in records),
                median_mJ_per_sample=median(r["mJ_per_call"] for r in records) / samples,
                median_active_samples_s=median(samples * 1.e6 / r["active_us"] for r in records),
                energy_range_mJ=[min(r["mJ_per_call"] for r in records),
                                 max(r["mJ_per_call"] for r in records)])


def ratio(a, b):
    """Decompose gross energy per call as power × active time / duty."""
    x, y = a["pooled"], b["pooled"]
    return dict(power=x["mean_W"] / y["mean_W"],
                active_time=x["active_us"] / y["active_us"],
                inverse_duty=y["duty"] / x["duty"],
                energy=x["mJ_per_call"] / y["mJ_per_call"])
