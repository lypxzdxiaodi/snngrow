# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from tools import benchmark_schedule_holdout as probe


def _table():
    return torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.uint8)


def test_disjoint_holdout_is_one_based_and_inclusive():
    calibration, held = probe._split(40, 72)
    assert list(calibration) == [1, 2, 3, 4]
    assert len(held) == 32 and held[0] == 41 and held[-1] == 72
    for skip, end in ((3, 8), (4, 4), (8, 7)):
        with pytest.raises(ValueError, match="disjoint"):
            probe._split(skip, end)


def test_xor_counts_every_changed_bit_including_partial_bytes(monkeypatch):
    x = PackedSpikes.from_bool(torch.zeros(13, dtype=torch.bool))
    y = PackedSpikes.from_bool(torch.ones(13, dtype=torch.bool))
    z = PackedSpikes.from_bool(torch.arange(13) % 2 == 0)
    other = PackedSpikes.from_bool(torch.ones(14, dtype=torch.bool))
    monkeypatch.setattr(PackedSpikes, "unpack", lambda self: pytest.fail("unpacked"))
    assert probe._flips({"a": x, "b": z}, {"b": y, "a": y}, _table()) == {"a": 13, "b": 6}
    with pytest.raises(ValueError, match="incompatible"):
        probe._flips({"x": x}, {"x": other}, _table())
    with pytest.raises(ValueError, match="firing cells"):
        probe._flips({"x": x}, {"y": y}, _table())


def test_paired_summary_uses_ratios_and_excludes_undefined_norms():
    rows = []
    for left, right, flips, norm in [(10, 5, 0, None), (90, 30, 7, .2)]:
        timing = {k: dict(wall_us=t, peak_added_bytes=14)
                  for k, t in [("gate", left), ("new", right)]}
        pair = dict(flips=flips, prediction_changes=1, max_abs_logits=.1,
                    gradients=dict(relative_l2=norm, max_abs=.4))
        rows.append(dict(samples=2, timing=timing, pairs={"new": pair}))
    result = probe._summary(rows)
    assert result["gate"]["images_per_second"] == 40000
    assert result["new"]["median_paired_speedup"] == 2.5
    assert result["new"]["flip_batches"] == 1 and result["new"]["flips"] == 7
    assert result["new"]["relative_l2_defined"] == 1 and result["new"]["max_relative_l2"] == .2


def test_correctness_pass_is_separate_and_resets_buffers(monkeypatch):
    net = PackedResNet((1,), widths=(1,), in_channels=1, num_classes=2,
                       small_stem=True, sew="ADD", backend="reference", memory_efficient=False)
    spikes = PackedSpikes.from_bool(torch.rand(2, 2, 1, 3, 3) > .5)
    labels = torch.tensor([0, 1])
    models = {"gate": net, "new": net}
    buffers = {k: [(b, b.clone()) for b in m.buffers()] for k, m in models.items()}

    def cpu_step(model, method, x, target, *, retain=False):
        assert bool(model.stem._forward_hooks) == retain
        assert model.stem.bn.num_batches_tracked.item() == 0
        y = model(x)
        loss = torch.nn.functional.cross_entropy(y, target)
        params = dict(model.named_parameters())
        grads = torch.autograd.grad(loss, tuple(params.values()))
        if retain:
            return y.detach(), loss.item(), dict(zip(params, grads)), dict(model.named_buffers())
        return {"wall_us": 1., "peak_added_bytes": 0}

    monkeypatch.setattr(probe.training, "_step", cpu_step)
    row = probe._measure(models, buffers, spikes, labels, ["new", "gate"], _table())
    assert row["decisions"] == 3 * 2 * 2 * 3 * 3
    assert row["pairs"]["new"]["flips"] == 0
    assert row["pairs"]["new"]["gradients"]["max_abs"] == 0
    json.dumps(row, allow_nan=False)
