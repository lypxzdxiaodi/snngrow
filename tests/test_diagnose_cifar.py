# SPDX-License-Identifier: Apache-2.0
"""CPU checks for first-event attribution and aggregate-only reporting."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from tools import diagnose_cifar as diag


def test_ties_use_temporal_then_spatial_order_and_keep_signed_margin():
    events = torch.zeros(3, 2, 1, 1, 4)
    actual = events.bool()
    actual[2, 0, 0, 0, 0] = True
    actual[1, 0, 0, 0, 2:] = True
    margin = torch.full_like(events, -1.)
    margin[1, 0, 0, 0, 2:] = torch.tensor([-.25, -1e-8])
    hit, t, delta = diag._first(PackedSpikes.from_bool(actual), events, margin)
    assert hit.tolist() == [1, 0]
    assert t[0] == 1 and delta[0] == -.25


@pytest.mark.parametrize("sew,neuron", [(None, "if"), ("ADD", "plif"), ("IAND", "if")])
@torch.no_grad()
def test_projection_and_packed_order(sew, neuron):
    model = PackedResNet((1, 1), widths=(1, 2), in_channels=1, num_classes=2, neuron=neuron,
                         sew=sew, small_stem=True, backend="reference").eval()
    for p in model.parameters():
        p.zero_()
    bits = PackedSpikes.from_bool(torch.ones(3, 2, 1, 3, 5, dtype=torch.bool))
    reference = diag.torch_resnet

    def inject(net, x, observer):
        def observe(cell, y, levels):
            altered = y.clone()
            levels = levels.clone()
            if cell is net.layer2[0].second.cell:
                altered[2, 0] = 1.
                levels[2, 0] = -.125
            if sew and cell is net.layer2[0].downsample.cell:
                altered[0, 0] = 1.
                levels[0, 0] = -.25
            observer(cell, altered, levels)
        return reference(net, x, observer=observe)

    with patch.object(diag, "torch_resnet", inject):
        names, rows = diag._batch(model, bits)
    assert names[:5] == ["stem.cell", "layer1.0.first.cell", "layer1.0.second.cell",
                         "layer2.0.first.cell", "layer2.0.second.cell"]
    assert names[5:] == (["layer2.0.downsample.cell"] if sew else [])
    # Earlier time in a later branch must not displace an earlier layer.
    assert rows[0].tolist() == [4., 2., -.125, 0.]
    assert rows[1, 0] == -1
    assert all(not module._forward_hooks for module in model.modules())


def test_prediction_change_denominators_include_readout_only_changes():
    rows = torch.tensor([[0., 2., -1e-8, 1.], [1., 0., .125, 1.], [-1., 0., 0., 1.]])
    result = diag._summary(rows, ["a", "b"], 3)
    assert result["first_time"] == [1, 0, 1]
    assert result["first_layer"] == {"a": 1, "b": 1}
    assert result["dense_below"] == result["dense_above"] == 1
    assert result["no_spike_difference"] == 1
    near = result["near_threshold"]["1e-06"]
    assert near["pct_of_subset"] == pytest.approx(100 / 3)
    assert near["pct_of_divergent"] == 50
    empty = diag._summary(rows[:0], ["a", "b"], 3)
    assert empty["abs_margin_quantiles"]["p50"] is None
    assert empty["near_threshold"]["1e-06"]["pct_of_subset"] is None
    json.dumps(empty, allow_nan=False)


def test_shared_encoding_and_tail_no_labels_saved():
    cfg = SimpleNamespace(device="cpu", encoding="rate", steps=3, seed=67, max_eval_batches=2)
    data = [(torch.full((n, 1, 2, 3), .3), "private target") for n in (2, 1, 3)]
    model = PackedResNet((1,), widths=(1,), in_channels=1, num_classes=2,
                         small_stem=True, backend="reference").eval()
    report = diag._diagnose(cfg, model, data)
    gen = torch.Generator().manual_seed(cfg.seed + 4)
    digest = hashlib.sha256()
    for x, _ in data[:2]:
        sequence = torch.stack([torch.rand(x.shape, generator=gen) < x for _ in range(cfg.steps)])
        digest.update(PackedSpikes.from_bool(sequence).payload.numpy().tobytes())
    assert report["payload_sha256"] == digest.hexdigest()
    assert report["samples"] == 3 and report["batches"] == 2
    assert "private target" not in json.dumps(report, allow_nan=False)
