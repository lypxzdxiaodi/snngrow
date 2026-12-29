# SPDX-License-Identifier: Apache-2.0
"""CPU checks for paired test predictions and native score verification."""
import json
from types import SimpleNamespace

import pytest
import torch

from tools import compare_amp_predictions as audit


def _fixture():
    labels = torch.tensor([0, 1, 2, 3, 4])
    first = torch.tensor([0, 1, 3, 0, 1])
    second = torch.tensor([0, 0, 2, 1, 1])

    def top5(index):
        return (index[:, None] + torch.arange(5)) % 5

    predictions = {("fp16", "fp16"): top5(first), ("bf16", "bf16"): top5(second),
                   ("fp16", "bf16"): top5(first), ("bf16", "fp16"): top5(labels)}
    pair = {a: dict(test=dict(top1=40., top5=100.), best_epoch=92, data="/private/path")
            for a in audit.AMPS}
    return labels, predictions, pair


def test_disagreements_include_different_wrong_classes_without_exporting_predictions():
    result = audit._scores(*_fixture(), samples=5)
    assert result["native"] == dict(disagree=3, agreement_pct=40., both_correct=1,
                                    only_left=1, only_right=1, both_wrong=2, changed_both_wrong=1)
    assert result["fixed_weights"]["fp16"]["agreement_pct"] == 100.
    assert result["fixed_weights"]["bf16"]["only_left"] == 3
    assert result["fixed_inference"]["fp16"]["only_right"] == 3
    assert result["accuracy"]["bf16_as_fp16"]["top1"] == 100.
    assert "/private/" not in json.dumps(result)
    assert "predictions" not in result and "labels" not in result


@pytest.mark.parametrize("amp,metric", [("fp16", "top1"), ("bf16", "top5")])
def test_require_full_split_and_reproduction(amp, metric):
    labels, predictions, pair = _fixture()
    with pytest.raises(ValueError, match="complete test split"):
        audit._scores(labels, predictions, pair)
    pair[amp]["test"][metric] -= 1.
    with pytest.raises(ValueError, match=f"{amp} native {metric} mismatch"):
        audit._scores(labels, predictions, pair, samples=5)


def test_one_spike_draw_per_batch_and_topk_ties(monkeypatch):
    config = SimpleNamespace(device="cpu", validation_seed=2026, seed=2027)
    models = {"fp16": 1, "bf16": 2}
    seen, calls = [], []

    def encode(a, images, rng):
        packed = object()
        seen.append(packed)
        return packed

    def forward(a, model, packed):
        calls.append((model, packed))
        return torch.ones(1, 10)

    monkeypatch.setattr(audit.cifar, "_encode", encode)
    monkeypatch.setattr(audit.cifar, "_forward", forward)
    loader = [(torch.rand(1, 3), torch.tensor([i])) for i in (2, 1)]
    labels, predictions = audit._predict(config, models, loader)
    assert labels.tolist() == [2, 1]
    assert len(seen) == 2
    assert calls == [(model, packed) for packed in seen for model in (1, 1, 2, 2)]
    for values in predictions.values():
        torch.testing.assert_close(values, torch.ones(2, 10).topk(5, dim=1).indices)
    monkeypatch.setattr(audit.cifar, "_forward", lambda *args: torch.full((1, 10), float("nan")))
    with pytest.raises(ValueError, match="nonfinite"):
        audit._predict(config, models, loader)


def test_reject_incomplete_runs_without_gpu(tmp_path):
    with pytest.raises(ValueError, match="two complete"):
        audit.compare(tmp_path, "cifar10", 2026)
