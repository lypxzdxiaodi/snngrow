# SPDX-License-Identifier: Apache-2.0
"""Paced FP32 forward board energy with prepared operands on one NVIDIA GPU.

CUDA_VISIBLE_DEVICES=0 python -m tools.benchmark_tile_energy --output energy.json
Use --device-index for the physical NVML index. The script verifies CUDA's UUID.
"""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
from statistics import median
import time

import torch
import snngrow_backend as ext


class Board:
    def __init__(self, index):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.dev = ct.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(self.dev)))
        self.peak = 0
        self.gfx = self.client("Graphics")
        if self.client("Compute")[0] or self.gfx[1] > 16 << 20:
            raise RuntimeError("Choose an idle GPU")
        self.energy()

    def check(self, rc):
        if rc:
            raise RuntimeError(f"NVML returned {rc}. Total energy and process queries are required")

    def client(self, kind):
        # Use only processInfo_v3's leading PID and resident bytes. Never
        # record process IDs. The host PID can differ in a container.
        query = getattr(self.lib, f"nvmlDeviceGet{kind}RunningProcesses_v3")
        count = ct.c_uint(8)
        buf = (ct.c_uint64 * 128)()
        self.check(query(self.dev, ct.byref(count), buf))
        if count.value > 1:
            raise RuntimeError("Multiple GPU clients")
        return (buf[0] & 0xffffffff, buf[1]) if count.value else (0, 0)

    def attach(self):
        props = torch.cuda.get_device_properties(0)
        uuid = ("GPU-" + str(props.uuid).removeprefix("GPU-")).encode()
        handle = ct.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid, ct.byref(handle)))
        if handle.value != self.dev.value:
            raise RuntimeError("CUDA_VISIBLE_DEVICES and NVML index disagree")
        torch.zeros(1, device="cuda")
        self.owner = self.client("Compute")[0]
        if not self.owner:
            raise RuntimeError("Missing compute client")
        if self.sample() >= 77:
            raise RuntimeError("Board too warm to start")

    def energy(self):
        e = ct.c_ulonglong()
        self.check(self.lib.nvmlDeviceGetTotalEnergyConsumption(self.dev, ct.byref(e)))
        return e.value  # cumulative millijoules

    def sample(self):
        t = ct.c_uint()
        self.check(self.lib.nvmlDeviceGetTemperature(self.dev, 0, ct.byref(t)))
        self.peak = max(self.peak, t.value)
        if t.value >= 78:
            raise RuntimeError(f"Thermal limit reached ({self.peak} C). Retry once cool")
        if self.client("Compute")[0] != self.owner or self.client("Graphics") != self.gfx:
            raise RuntimeError("GPU clients changed during measurement")
        return t.value


INNER = 8


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8):
            warm = fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(INNER):
                output = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def window(board, graph, seconds):
    # Synchronize in short chunks for safety checks. Use identical
    # preparation, graph size and timing boundaries for both kernels.
    t0 = time.perf_counter()
    for _ in range(12):
        graph.replay()
    torch.cuda.synchronize()
    chunk = min(256, max(1, round(12 * .010 / (time.perf_counter() - t0))))

    # Pace both kernels equally. Include the rest interval in the
    # counter delta, so this measures gross board energy at this duty.
    def replay():
        tick = time.perf_counter()
        for _ in range(chunk):
            graph.replay()
        torch.cuda.synchronize()
        duration = time.perf_counter() - tick
        board.sample()
        time.sleep(2 * duration)
        return duration

    for _ in range(10):
        replay()
    start = board.energy()
    t0 = time.perf_counter()
    count = 0
    active = 0.0
    while time.perf_counter() - t0 < seconds:
        active += replay()
        count += chunk * INNER
    elapsed = time.perf_counter() - t0
    delta = board.energy() - start
    if delta <= 0:
        raise RuntimeError("Invalid cumulative board energy delta")
    return dict(calls=count, duty=round(active / elapsed, 4), seconds=round(elapsed, 6), energy_mJ=delta,
                mJ_per_call=round(delta / count, 5),
                mean_W=round(delta / (elapsed * 1000), 2))


@torch.no_grad()
def case(board, n, terms, args):
    stride = terms - 1
    shape = n, 64, 32, 32
    x = torch.zeros(shape, device="cuda")
    packed = []
    for _ in range(terms):
        mask = torch.rand(shape, device="cuda") < .8
        packed.append(ext.pack_cuda(mask))
        x.add_(mask)
    weight = torch.randn(64 * stride, 64, 3, 3, device="cuda") / 24
    params = packed, weight, shape, (stride, stride), (1, 1), (1, 1), 1
    ordered, a = capture(lambda: ext.packed_ordered_cuda(*params))
    dense, b = capture(lambda: torch.nn.functional.conv2d(x, weight, stride=stride, padding=1))
    torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    assert torch.equal(a.view(torch.int32), ext.packed_terms_cuda(*params).view(torch.int32))
    names = ("ordered", "dense")
    graphs = dict(zip(names, (ordered, dense)))
    trials = []
    for i in range(args.pairs):
        pair = {}
        for name in (names if i % 2 == 0 else names[::-1]):
            # Avoid long back-to-back runs in a shared chassis.
            time.sleep(.65)
            for _ in range(20):
                if board.sample() <= 59:
                    break
                time.sleep(.5)
            else:
                raise RuntimeError("Board did not cool between windows")
            pair[name] = window(board, graphs[name], args.seconds)
            print(name, pair[name], board.peak, flush=True)
        trials.append(pair)
    med = {k: round(median(r[k]["mJ_per_call"] for r in trials), 5) for k in names}
    saving = round(100 * (1 - med["ordered"] / med["dense"]), 2)
    print(n, terms, med, saving, board.peak, flush=True)
    return dict(batch=n, terms=terms, median_mJ_per_call=med,
                reduction_percent=saving, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=1.20)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('Choose a new JSON output file')
    if not math.isfinite(args.seconds) or args.pairs < 2 or args.pairs % 2 or args.seconds < .5:
        parser.error("Choose an even pair count >=2 and windows >=0.5 s")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    board = Board(args.device_index)
    try:
        board.attach()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(914)
        data = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    fp32=True, tf32=False, rate=.8, seed=914, graph_calls=INNER,
                    min_seconds=args.seconds, pairs=args.pairs,
                    static_graphics_bytes=board.gfx[1],
                    counter="nvmlDeviceGetTotalEnergyConsumption",
                    scope="paced ~33% duty, gross GPU board, prepared forward, no idle subtraction",
                    results=[])
        for n in (16, 128):
            for terms in (2, 3):
                data["results"].append(case(board, n, terms, args))
                data["peak_sampled_C"] = board.peak
                args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                time.sleep(.8)
    finally:
        board.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
