# SPDX-License-Identifier: Apache-2.0
"""Measure short Trainer jobs, including real calibration and checkpoint I/O.

python -m tools.probe_training_payback --epochs 4 --rounds 3 --amp off

Uses synthetic CIFAR-10 with 48 training and 16 validation examples, three
full updates per epoch. Times start after a separate eager warmup. Compare
auto with the same policy forced to measure all candidates, and with eager.
These small jobs measure scheduling costs, not CIFAR accuracy or energy.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns

import torch

from snngrow.experimental import PackedTrainingGraph
from snngrow.training import CIFARData, Trainer


def _run(path, mode, epochs, amp):
    data = CIFARData(fake=True, batch_size=16, val_size=16, steps=2, device="cuda")
    trainer = Trainer(model="sew_resnet18", profile="tiny", data=data,
                      amp=amp, epochs=epochs, deterministic_cudnn=True,
                      graph_policy="eager" if mode == "eager" else "auto",
                      reprofile_execution=mode == "force", compact_pool=mode != "eager")
    PackedTrainingGraph.clear_pool_cache()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    log = []
    start = perf_counter_ns()
    trainer.fit(output=path, on_epoch_end=log.append)
    torch.cuda.synchronize()
    elapsed = (perf_counter_ns() - start) * 1e-6
    info = log[0].get("execution_calibration", {})
    row = dict(mode=mode, elapsed_ms=elapsed, policy=log[0].get("graph_policy", "eager"),
               updates=sum(r["train"]["optimizer_steps"] for r in log),
               graph_batches=sum(r["train"]["graph_batches"] for r in log),
               probe_peaks={r["policy"]: r["peak_bytes"] for r in info.get("candidates", [])},
               probe_us=info.get("calibration_us", 0.), skipped=info.get("skipped"),
               decision_us=info.get("selection_us", 0.), capture_us=info.get("live_capture_us", 0.),
               projected_savings_us=info.get("projected_savings_us"),
               break_even_steps=info.get("total_break_even_steps"))
    state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
    return row, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--amp", choices=("off", "bf16"), default="off")
    args = parser.parse_args()
    if min(args.epochs, args.rounds) < 1:
        parser.error("epochs and rounds must be positive")

    modes = ["eager", "force", "auto"]
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        _run(root / "warmup", "eager", 1, args.amp)
        for i in range(args.rounds):
            offset = i % len(modes)
            states = {}
            for mode in modes[offset:] + modes[:offset]:
                row, states[mode] = _run(root / f"{mode}-{i}", mode, args.epochs, args.amp)
                if row["updates"] != 3 * args.epochs:
                    raise RuntimeError("unexpected update count")
                rows.append(row)
            for mode in ("force", "auto"):
                for key in ("model", "optimizer", "scheduler"):
                    torch.testing.assert_close(states[mode][key], states["eager"][key],
                                               rtol=0., atol=0.)
                for key in ("cpu", "cuda", "encoder", "shuffle"):
                    if not torch.equal(states[mode]["rng"][key], states["eager"]["rng"][key]):
                        raise RuntimeError(f"{mode} changed {key} RNG")
    times = {m: median(row["elapsed_ms"] for row in rows if row["mode"] == m) for m in modes}
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          settings=vars(args), median_ms=times, rows=rows)))


if __name__ == "__main__":
    main()
