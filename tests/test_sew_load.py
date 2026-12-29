# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from tools import benchmark_sew_load as load


@pytest.mark.parametrize("args", [
    ["--start-temp", "56"], ["--start-temp", "44"], ["--steps", "0"],
    ["--chunk", "-1"], ["--chunk", "4", "--steps", "3"], ["--duty", "nan"],
    ["--windows", "0"], ["--steps", "129"], ["--windows", "65"],
    ["--fresh", "--windows", "16", "--steps", "80"], ["--lr", "nan"],
])
def test_guard_before_nvml(args):
    with pytest.raises(SystemExit):
        load.main(["--resume", "best.pt", "--data", "./data",
                   "--output", "new.json", *args])


def test_score_and_trajectory():
    rows = [
        {"a": dict(step_loss=[4., 3.], step_correct=[0, 2], samples=8,
                   seconds=.5, energy_J=2, images_s=16., mJ_per_image=250.)},
        {"a": dict(step_loss=[2., 1.], step_correct=[1, 4], samples=8,
                   seconds=1., energy_J=4, images_s=8., mJ_per_image=500.)},
    ]
    result = load._summary(rows, "a", 4)
    assert result["first_quarter"] == dict(loss=4., top1=0.)
    assert result["last_quarter"] == dict(loss=1., top1=100.)
    assert result["top1"] == 43.75
    assert result["images_s"] == 12.
    assert result["pooled_images_s"] == pytest.approx(16 / 1.5)
    assert result["pooled_mJ_per_image"] == 375.
    with pytest.raises(FloatingPointError):
        load._score([float("nan")], [0], 4)
    with pytest.raises(ValueError):
        load._score([1.], [], 4)


def test_cooldown_waits_for_requested_limit(monkeypatch):
    readings = iter([57, 54, 50])
    board = SimpleNamespace(sample=lambda: next(readings))
    sleeps = []
    monkeypatch.setattr(load.time, "sleep", sleeps.append)
    assert load._start(board, 50) == 50
    assert sleeps == [.5, .5]
    board.sample = lambda: 56
    with pytest.raises(RuntimeError, match="cool"):
        load._start(board, 55)


def test_graph_probe_counts_shared_nodes_once():
    class _FusedIFBN(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x + 1

    x = torch.ones(3, requires_grad=True)
    y = _FusedIFBN.apply(x)
    assert load._count_fused((y + y.square()).sum()) == 1
    assert load._count_fused(x.square().sum()) == 0
