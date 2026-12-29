# SPDX-License-Identifier: Apache-2.0
"""CPU tests of first-event ordering, paired summaries and validation isolation."""
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedSpikes
from tools import trace_amp_divergence as trace


def test_first_flip_with_non_byte_aligned_samples_and_threshold_ties():
    va = torch.zeros(3, 3, 9)
    vb = va.clone()
    va[0, 0, 7] = 1.
    vb[0, 0, 7] = .875
    vb[0, 0, 8] = 1.5
    vb[1, 0, 0] = 1.125
    vb[2, 1, 3] = 1.
    pair = [(PackedSpikes.from_bool(v >= 1.), v) for v in (va, vb)]
    t, ma, mb, flips = trace._first(*pair, 1.)
    assert t.tolist() == [0, 2, -1]
    assert ma[:2].tolist() == [0., -1.]
    assert mb[:2].tolist() == [-.125, 0.]
    assert flips.tolist() == [3, 1, 0]
    with pytest.raises(ValueError, match="inconsistent"):
        trace._first(pair[0], (pair[1][0], vb[..., :5]), 1.)


def test_control_reports_both_directions_and_nonspiking_head_differences():
    rows = torch.tensor([[1, 2, 0, 0, 0., -.0005, 5, 7],
                         [1, 1, 0, 1, -.001, .005, 2, 0],
                         [2, 1, -1, -1, -.1, -.1, 0, 0]])
    control = torch.tensor([[1, 1, 1, 1, .2, -.125, 0, 2],
                            [1, 2, 1, 0, -.1, .125, 0, 1],
                            [2, 1, -1, -1, -.1, -.1, 0, 0]])
    args = torch.tensor([1, 2, 1]), ("stem.cell", "branch"), 2
    report = trace._summary(rows, control, *args)
    assert report["paired"] == dict(disagreement_removed=1, disagreement_introduced=1,
                                    disagreement_persisted=1)
    assert report["native"]["correct"] == {"fp16": 1, "bf16": 1}
    assert report["native"]["all"]["first_by_layer_step"] == {"stem.cell": [1, 1]}
    assert report["native"]["all"]["both_within_1e_3"] == 1
    assert report["native"]["disagree"]["no_flip"] == 1
    assert report["native"]["agree"]["stem_flip_sites"] == 2
    assert report["fp32_stem"]["all"]["first_by_layer_step"] == {"branch": [1, 1]}
    with pytest.raises(RuntimeError, match="inconsistent spikes"):
        trace._summary(rows, rows, *args)
    rows[0, 5] = .1
    with pytest.raises(ValueError, match="voltages"):
        trace._summary(rows, control, *args)


def test_reject_test_data_and_empty_histories(tmp_path):
    with pytest.raises(ValueError, match="validation split"):
        trace._evaluate(SimpleNamespace(test=True), None, None)
    with pytest.raises(ValueError, match="complete"):
        trace.compare(tmp_path, "cifar10", 2026, "fp16")


def test_layer_execution_order_precedes_time_and_does_not_force_a_flip(monkeypatch):
    def trace_pair(model, x, dtype, promote, verify):
        # Sample zero flips at t=1 of the stem and t=0 of the next layer.
        # Sample one only changes at the readout.
        records = {}
        for name, t in (("stem.cell", 1), ("branch", 0)):
            v = torch.zeros((2, 2, 3))
            if dtype == torch.float16:
                v[t, 0, 1] = 1.
            records[name] = (PackedSpikes.from_bool(v >= 1.), v, 1.)
        return records, torch.tensor([1, 0 if dtype == torch.float16 else 1])

    monkeypatch.setattr(trace, "_trace", trace_pair)
    order, result = trace._paired(None, None, False, False)
    assert order == ("stem.cell", "branch")
    assert result[0].tolist() == [1., 1., 0., 1., 0., -1., 1., 1.]
    assert result[1, :4].tolist() == [0., 1., -1., -1.]


def test_shared_encoding_with_partial_final_batch(monkeypatch):
    cfg = SimpleNamespace(test=False, fake=False, val_size=3, device="cpu", steps=2,
                          seed=1, validation_seed=2026, batch_size=2)
    batches = [(torch.randn(n, 3), torch.zeros(n, dtype=torch.long)) for n in (2, 1)]
    encoded, passes = [], []

    def encode(config, images, rng):
        encoded.append(PackedSpikes.from_bool(images > 0))
        return encoded[-1]

    def paired(model, x, promote, verify):
        passes.append((x, promote, verify))
        rows = torch.tensor([[0., 0., -1., -1., .2, .2, 0., 0.]])
        return ("stem.cell",), rows.expand(x.shape[0], -1)

    monkeypatch.setattr(trace.cifar, "_loader", lambda *args: batches)
    monkeypatch.setattr(trace.cifar, "_encode", encode)
    monkeypatch.setattr(trace, "_paired", paired)
    result = trace._evaluate(cfg, None, None)
    assert len(encoded) == 2
    assert passes == [(x, mode, i == 0) for i, x in enumerate(encoded) for mode in (False, True)]
    assert result["native"]["all"]["no_flip"] == 3
    assert result["native"]["disagree"]["samples"] == 0
    cfg.val_size = 4
    with pytest.raises(ValueError, match="incomplete validation"):
        trace._evaluate(cfg, None, None)
