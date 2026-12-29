# SPDX-License-Identifier: Apache-2.0
"""CPU protocol checks. No dataset downloads, optional backends or training jobs."""
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tools import compare_cifar as compare
from tools import train_cifar


def test_scores_and_sample_weighted_throughput():
    logits = torch.arange(6., 0, -1).repeat(3, 1)
    reference = logits.clone()
    reference[1, 1] += 2
    result = compare._scores(logits, torch.tensor([0, 1, 5]), reference)
    assert result == pytest.approx(dict(top1=100 / 3, top5=200 / 3, prediction_agreement_pct=200 / 3,
                                        mean_abs_logits=2 / 18, max_abs_logits=2))
    timing = compare._timing([5, 10], [32, 16], 3)
    assert timing["images_per_second"] == 200000 and timing["peak_added_bytes"] == 32
    with pytest.raises(FloatingPointError):
        compare._scores(logits * float("inf"), torch.tensor([0, 1, 5]), reference)


def test_shared_bits_seed_and_balanced_order():
    config = SimpleNamespace(device="cpu", seed=127, validation_seed=126, steps=3, max_eval_batches=5, encoding="rate")
    models = dict.fromkeys(("packed", "torch", "sj_torch", "sj_cupy"))
    loader = [(torch.full((n, 3, 4, 4), .37), torch.arange(n)) for n in (2, 2, 2, 2, 1)]
    rng = torch.Generator().manual_seed(config.validation_seed + 4)
    digest = hashlib.sha256()
    for x, _ in loader:
        digest.update(train_cifar.encode_rate(x, config.steps, rng).payload.numpy().tobytes())

    def forward(name, model, packed, dense):
        assert packed.unpack().equal(dense.bool())
        return dense.sum((0, 2, 3, 4))[:, None] * torch.arange(10.)[None]

    with patch.object(compare, "_forward", side_effect=forward), \
            patch.object(compare, "_measure", side_effect=lambda fn: (fn(), 5., 16)):
        result = compare._compare(config, models, loader, False)
    assert result["samples"] == 9 and result["payload_sha256"] == digest.hexdigest()
    for slot in zip(*result["order"][:4]):
        assert set(slot) == set(models)
    for row in result["eval"].values():
        assert row["max_abs_logits"] == 0 and row["prediction_agreement_pct"] == 100
        assert len(row["batch_us"]) == 5
    assert not result["eval"]["sj_cupy"]["eval_atgf_observed"]
    assert result["cupy_training_probe"] is None


class MockATGF(torch.autograd.Function):
    __module__ = "spikingjelly.test_double"

    @staticmethod
    def forward(ctx, x):
        return x + 1

    @staticmethod
    def backward(ctx, grad):
        return grad


def test_cupy_detection_and_probe_restores_bn():
    before = sys.getprofile()
    with compare._observe_atgf() as observed, torch.no_grad():
        MockATGF.apply(torch.ones(1))
    assert observed == {"MockATGF": 1} and sys.getprofile() is before
    model = torch.nn.Module()
    model.conv1 = torch.nn.Linear(3, 5)
    model.bn = torch.nn.BatchNorm1d(5)
    model.eval()
    state = {key: value.clone() for key, value in model.state_dict().items()}

    def forward(net, method, data):
        assert net.training and method == "sj_cupy"
        x = net.bn(net.conv1(data.flatten(0, 1)))
        return MockATGF.apply(x.unflatten(0, data.shape[:2]))

    functional = Mock()
    module = SimpleNamespace(functional=functional)
    with patch.dict(sys.modules, {"spikingjelly.activation_based": module}), \
            patch.object(compare, "run", side_effect=forward), torch.no_grad():
        report = compare._cupy_training_probe(model, torch.randn(3, 4, 3), torch.arange(4))
    assert report["samples"] == 2 and report["atgf_calls"] == {"MockATGF": 1}
    assert not model.training and report["optimizer_steps"] == 0
    functional.reset_net.assert_called_once_with(model)
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)


def test_resume_protocol_and_checkpoint_protection(tmp_path):
    a, _ = train_cifar._arguments(["--device", "cpu", "--dataset", "cifar100",
                                   "--val-size", "1000", "--bn-mode", "torch"])
    config = {key: getattr(a, key) for key in train_cifar._CONFIG}
    config["data"] = str(tmp_path)
    checkpoint = tmp_path / "best.pt"
    flags = ["--resume", str(checkpoint), "--output", str(tmp_path / "result.json")]
    with patch.object(torch.cuda, "is_available", return_value=True):
        torch.save(dict(format="snngrow-cifar-v1", config=config), checkpoint)
        _, saved, _ = compare._arguments(flags)
        assert not saved.test and saved.val_size == 1000 and saved.dataset == "cifar100"
        assert saved.device == "cuda" and saved.amp == "off" and saved.bn_mode == "torch"
        assert saved.batch_size == 8 and saved.max_eval_batches == 16 and not saved.download
        _, other, _ = compare._arguments([*flags, "--test", "--bn-mode", "fused"])
        assert other.test and other.bn_mode == "fused"
        _, ordered, _ = compare._arguments([*flags, "--add-backend", "ordered"])
        assert ordered.add_backend == "ordered"
        with pytest.raises(SystemExit):
            compare._arguments([*flags, "--output", str(checkpoint)])
        for changes in (dict(profile="small"), dict(fake=True, val_size=0),
                        dict(model="sew_resnet18", cnf="OR")):
            torch.save(dict(format="snngrow-cifar-v1", config={**config, **changes}), checkpoint)
            with pytest.raises(SystemExit):
                compare._arguments(flags)
