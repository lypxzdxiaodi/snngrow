# SPDX-License-Identifier: Apache-2.0
"""Check the BN counterfactuals on small CPU examples."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from snngrow.experimental import PackedConv2d, PackedConvBNNeuron, PackedIFCell, PackedSpikes
from tools import analyze_bn_thresholds as probe


def test_counts_use_element_denominator_and_resolve_threshold_ties():
    a = probe._delta(torch.tensor([-1e-6, 0., .3]), torch.tensor([1e-6, -.01, .3]), True)
    b = probe._delta(torch.tensor([-1.]), torch.tensor([.2]), True)
    result = probe._report({"pair": probe._combine([a, b])})["pair"]
    assert result["elements"] == 4 and result["flips"] == 3
    assert result["silent_to_firing"] == 2 and result["firing_to_silent"] == 1
    assert result["near_flips"] == 2 and result["near_pct"] == pytest.approx(200 / 3)
    assert result["flips_per_million"] == 750000
    assert result["max_abs_error"] == pytest.approx(1.2)
    assert result["mean_abs_error"] == pytest.approx((2e-6 + .01 + 1.2) / 4)
    equal = probe._delta(torch.ones(3), torch.ones(3), True)
    assert probe._report({"pair": equal})["pair"]["near_pct"] is None


def test_common_previous_voltage_excludes_a_reset_cascade():
    inputs = dict(dense_native=torch.tensor([[.999999], [.2]]),
                  other=torch.tensor([[1.000001], [.2]]))
    cell = PackedIFCell()
    levels = probe._levels(inputs, cell)
    assert int(((levels["dense_native"] >= 0) != (levels["other"] >= 0)).sum()) == 1
    ref = probe._fire(inputs["dense_native"], cell)
    alt = probe._fire(inputs["other"], cell)
    assert int((ref != alt).sum()) == 2


@torch.no_grad()
def test_fixed_statistics_isolate_current_shift_and_keep_add_counts():
    unit = PackedConvBNNeuron(PackedConv2d(1, 1, 1, bias=False, backend="reference"),
                              nn.BatchNorm2d(1), PackedIFCell())
    unit.conv.weight.fill_(1.)
    unit.add_backend = "separate"
    bits = PackedSpikes.from_bool(torch.tensor([0, 1, 0, 1], dtype=torch.bool).view(2, 1, 1, 1, 2))
    terms = (bits, bits)
    dense = probe._dense(terms)
    assert dense.max() == 2
    with patch.object(probe, "sum_current", return_value=(dense + .25, False)):
        values, stats, active = probe._variants(unit, terms, False)
    assert active == "packed_folded"
    assert probe._report(stats)["conv_current"]["mean_abs_error"] == .25
    # The constant shift disappears when recomputing BN statistics. It
    # remains observable if both paths use the original mean and invstd.
    torch.testing.assert_close(values["dense_centered"], values["packed_centered"])
    torch.testing.assert_close(values["dense_fp64"], values["packed_fp64"])
    assert (values["packed_shared"] - values["dense_centered"]).abs().min() > .2


@pytest.mark.parametrize("sew,neuron,bn", [
    (None, "if", "fused"), (None, "plif", "torch"),
    ("ADD", "plif", "fused"), ("IAND", "if", "torch"),
])
def test_saved_spike_reconstruction_and_buffer_preservation(sew, neuron, bn):
    model = probe.PackedResNet((2, 1), widths=(2, 3), num_classes=5, neuron=neuron, sew=sew,
                               in_channels=1, small_stem=True, bn_mode=bn, backend="reference").eval()
    original = {k: t.clone() for k, t in model.state_dict().items()}
    cfg = SimpleNamespace(seed=321, device="cpu", encoding="rate", steps=3, max_eval_batches=2)
    loader = [(torch.full((n, 1, 5, 7), .37), "private") for n in (2, 1, 3)]
    digest = hashlib.sha256()
    generator = torch.Generator().manual_seed(cfg.seed + 4)
    for x, _ in loader[:2]:
        digest.update(probe.train_cifar._encode(cfg, x, generator).payload.numpy().tobytes())
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = probe._analyze(cfg, model, loader)
    finally:
        torch.set_num_threads(previous)
    assert report["payload_sha256"] == digest.hexdigest()
    assert report["samples"] == 3 and report["first_spike"]["samples"] == 3
    assert report["optimizer_steps"] == 0 and not report["threshold_changed"]
    assert report["overall"]["saved_reconstruction_bits"]["differing"] == 0
    assert set(probe._CONTRASTS) <= report["overall"].keys()
    assert len(report["layers"]) == (7 if sew is None else 8)
    if sew is None:
        assert report["layers"]["layer2.0.second.cell"]["active_bn"] == "packed_native"
        assert report["layers"]["layer1.0.second.cell"]["active_bn"] == "packed_native"
    else:
        assert "layer2.0.downsample.cell" in report["layers"]
    assert report["layers"]["stem.cell"]["active_bn"] == (
        "packed_native" if bn == "torch" else "packed_folded")
    assert "private" not in json.dumps(report, allow_nan=False)
    assert all(not m.training and not m._forward_hooks and not m._forward_pre_hooks
               for m in model.modules())
    torch.testing.assert_close(original, model.state_dict(), atol=0., rtol=0.)
