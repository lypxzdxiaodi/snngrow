# SPDX-License-Identifier: Apache-2.0
"""Exercise epoch-boundary graph reselection on a disposable CIFAR copy.

python -m tools.probe_training_drift --resume runs/best.pt --data data \
    --batch-size 32 --output drift.json

Replace the measured eager timing with 1 microsecond in an in-memory copy
of a valid calibration. This deliberately stale profile exercises the guard
without generating contention on a shared GPU. Model a 3000-step horizon,
run two 17-update windows, and halve the LR between windows. Never write a
checkpoint. Selection and the decision to reprofile depend on local timings.
"""
import copy
from itertools import islice
import json

import torch

from snngrow.experimental import PackedResNet, calibrate_training_graph
from snngrow.training import cifar as train_cifar
from . import compare_cifar


def probe(cfg, saved):
    cfg = copy.copy(cfg)
    cfg.memory_efficient = "false"
    cfg.max_train_batches = None
    torch.manual_seed(cfg.seed)
    loader = train_cifar._loader(cfg, False, train_cifar._eval_rng(cfg, loader=True))
    data = list(islice(loader, 34))
    if len(data) != 34 or len(data[-1][1]) != cfg.batch_size:
        raise ValueError("need 34 complete held-out batches")

    model = PackedResNet(**train_cifar._model_config(cfg), backend="cuda")
    model.load_state_dict(saved["model"])
    model.cuda().train()
    ref = copy.deepcopy(model)
    optimizer, baseline = [
        torch.optim.SGD(m.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        for m in (model, ref)]
    x = train_cifar._encode(cfg, data[0][0].cuda(), train_cifar._eval_rng(cfg))
    horizon = 3000
    profile = calibrate_training_graph(model, optimizer, x, data[0][1].cuda(),
                                       compact_pool=True, expected_steps=horizon)
    if profile["rejected"]:
        raise RuntimeError("all three policies must fit for the cached-profile probe")
    row = next(r for r in profile["candidates"] if r["policy"] == "eager")
    measured = row["samples_us"]
    row["samples_us"] = [1.] * len(measured)

    runner = train_cifar._GraphRunner(model, "off", "dynamic", expected_steps=horizon,
                                     compact_pool=True, previous=profile)
    gen, ref_gen = train_cifar._eval_rng(cfg), train_cifar._eval_rng(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    report = dict(dataset=cfg.dataset, model=cfg.model, batch=cfg.batch_size, steps=cfg.steps,
                  modeled_steps=horizon, actual_steps=34, injected_eager_us=1.,
                  measured_eager_us=measured, epochs=[])
    for i in range(2):
        batches = data[i * 17:(i + 1) * 17]
        if i:
            for opt in (optimizer, baseline):
                opt.param_groups[0]["lr"] *= .5
        actual, _ = train_cifar._epoch(cfg, model, batches, gen, optimizer=optimizer, scaler=scaler,
                                      training_graph=runner)
        target, _ = train_cifar._epoch(cfg, ref, batches, ref_gen, optimizer=baseline, scaler=scaler)
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(optimizer.state_dict(), baseline.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close([p.grad for p in model.parameters()],
                                   [p.grad for p in ref.parameters()], atol=0, rtol=0)
        if (any(actual[k] != target[k] for k in ("samples", "loss", "top1", "top5"))
                or not torch.equal(gen.get_state(), ref_gen.get_state())):
            raise RuntimeError("epoch metrics or encoder RNG diverged")
        if i == 0 and not runner.report["reused"]:
            raise RuntimeError("failed to install deliberately stale timings")
        report["epochs"].append(dict(actual=actual, eager=target, chosen=runner.policy,
                                     profile_reused=runner.report["reused"],
                                     gradient_param_bn_momentum_max_abs=0, encoder_rng_equal=True))
    report["reprofiles"] = runner.monitor.reprofiles
    return report


def main(argv=None):
    args, cfg, saved = compare_cifar._arguments(argv, description=__doc__, batch_size=32, batches=34)
    if (args.output.suffix.lower() != ".json" or args.no_training_probe or cfg.test or not cfg.val_size
            or cfg.max_eval_batches != 34 or torch.cuda.device_count() != 1):
        raise ValueError("use one visible GPU, a JSON output and 34 validation batches")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            result = probe(cfg, saved)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
