# SPDX-License-Identifier: Apache-2.0
"""Small CPU probes. No checkpoints, images or downloads required."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedResNet
from tools import analyze_cifar_gradients as probe
from tools.resnet_reference import _current


def test_gradient_statistics_use_global_dot_and_cover_zero_norms():
    ref = {"stem.conv.weight": torch.tensor([3., 4.]), "fc.weight": torch.zeros(2),
           "layer1.0.second.cell.w": torch.tensor(0.)}
    alt = {"stem.conv.weight": torch.tensor([-3., -4.]), "fc.weight": torch.tensor([5., 0.]),
           "layer1.0.second.cell.w": torch.tensor(0.)}
    result = probe._gradients(ref, alt)
    assert result["stem"]["cosine"] == -1 and result["stem.conv.weight"]["relative_l2"] == 2
    assert result["all"]["cosine"] == pytest.approx(-2 ** -.5)
    assert result["all"]["relative_l2"] == pytest.approx(5 ** .5)
    assert result["plif_w"]["cosine"] is None and result["fc.weight"]["relative_l2"] is None
    assert result["fc"]["delta_l2"] == 5
    with pytest.raises(ValueError, match="parameter sets"):
        probe._gradients(ref, {})
    alt["fc.weight"][0] = float("nan")
    with pytest.raises(FloatingPointError):
        probe._gradients(ref, alt)


def test_association_needs_variation_and_multiple_batches():
    assert probe._correlation([0, 1, 2], [1, .5, 0]) == pytest.approx(-1.)
    assert probe._correlation([0, 1, 2], [None, 0, 1]) is None
    assert probe._correlation([1, 1, 1], [1, 2, 3]) is None
    assert probe._stats([None, None])["mean"] is None


@pytest.mark.parametrize("sew,neuron,bn", [(None, "if", "fused"), ("ADD", "plif", "torch")])
def test_cpu_probe_uses_identical_encoding_and_preserves_training_state(sew, neuron, bn):
    config = SimpleNamespace(device="cpu", seed=422, encoding="rate", steps=2, max_eval_batches=2)
    model = PackedResNet((1, 1), widths=(1, 2), in_channels=1, num_classes=3, sew=sew,
                         neuron=neuron, small_stem=True, memory_efficient="auto",
                         backend="reference", bn_mode=bn).eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    data = [(torch.full((n, 1, 3, 5), .4), torch.arange(n)) for n in (2, 1, 2)]
    g = torch.Generator().manual_seed(config.seed + 4)
    digest = hashlib.sha256()
    for x, _ in data[:2]:
        digest.update(probe.train_cifar._encode(config, x, g).payload.numpy().tobytes())
    report = probe._analyze(config, model, data)
    assert not report["direct_reference"] and report["reference_convolution"] == "F.conv2d"
    assert report["samples"] == 3 and report["batches"] == 2
    assert report["payload_sha256"] == digest.hexdigest()
    assert report["optimizer_steps"] == 0
    assert all(p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules()) and model.memory_efficient == "auto"
    torch.testing.assert_close(state, model.state_dict(), atol=0., rtol=0.)
    for name in ("train_bn", "frozen_bn"):
        section = report[name]
        assert len(section["batches"]) == 2
        for method in ("saved", "replay"):
            pair = section["pairs"][method + "_vs_torch"]
            assert pair["first_spike"]["samples"] == 3
            assert {"all", "stem", "layer1", "layer2", "fc"} <= pair["gradients"].keys()
            assert pair["gradients"]["fc.weight"]["delta_l2"]["defined"] == 2
        assert section["pairs"]["replay_vs_saved"]["max_abs_logits"] == 0.
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("kernel,stride,padding", [(3, 1, 1), (3, 2, 1), (1, 2, 0)])
def test_direct_current_preserves_dense_convolution_and_gradients(kernel, stride, padding, monkeypatch):
    torch.manual_seed(271)
    conv = torch.nn.Conv2d(3, 4, kernel, stride=stride, padding=padding, bias=False)
    unit = SimpleNamespace(conv=conv, bn=torch.nn.Identity())
    x = torch.randn(2, 2, 3, 5, 7, requires_grad=True)
    ref = _current(x, unit)
    grad = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, (x, conv.weight), grad)
    monkeypatch.setattr(torch.nn.functional, "conv2d", lambda *a, **kw: pytest.fail("conv2d"))
    actual = _current(x, unit, direct=True)
    got = torch.autograd.grad(actual, (x, conv.weight), grad)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(got, expected)


def test_direct_reference_preserves_packed_branches():
    torch.manual_seed(712)
    cfg = SimpleNamespace(device="cpu", seed=713, encoding="rate", steps=2, max_eval_batches=1)
    model = PackedResNet((1, 1), widths=(1, 2), in_channels=1, num_classes=3,
                         sew="ADD", neuron="plif", small_stem=True, backend="reference")
    state = {name: t.clone() for name, t in model.state_dict().items()}
    data = [(torch.rand(2, 1, 3, 5), torch.tensor([0, 1]))]
    old = probe._analyze(cfg, model, data)
    new = probe._analyze(cfg, model, data, direct_reference=True)
    assert new["direct_reference"] and new["reference_convolution"] == "F.unfold + torch.matmul"
    assert new["payload_sha256"] == old["payload_sha256"]
    assert new["layer_order"] == old["layer_order"]
    for mode in ("train_bn", "frozen_bn"):
        assert new[mode]["pairs"]["replay_vs_saved"] == old[mode]["pairs"]["replay_vs_saved"]
    torch.testing.assert_close(model.state_dict(), state, atol=0., rtol=0.)
    json.dumps(new, allow_nan=False)


def test_probe_restores_bn_even_on_failure():
    net = PackedResNet((1,), widths=(1,), memory_efficient=False).eval()
    with pytest.raises(RuntimeError, match="interrupt"):
        with probe._condition(net, False, True):
            net.stem.bn.running_mean.fill_(42.)
            net.stem.bn.num_batches_tracked.add_(1)
            assert net.training and net.stem.memory_efficient
            raise RuntimeError("interrupt")
    assert net.stem.bn.running_mean.item() == 0.
    assert net.stem.bn.num_batches_tracked.item() == 0
    assert not net.training and not net.stem.memory_efficient


def test_metrics_trend_and_mismatched_history():
    cfg = SimpleNamespace(dataset="cifar10", model="spiking_resnet18", profile="full", val_size=5000)
    rows = [dict(dataset=cfg.dataset, model=cfg.model, profile=cfg.profile, epoch=i,
                 train=dict(loss=8 - i, top1=10 * i), eval=dict(loss=5 - i / 2, top1=8 * i),
                 fake=False, limited=False, eval_split="validation", private="omitted")
            for i in range(1, 7)]
    report = probe._trend(rows, cfg, 4)
    assert report["epochs_after_checkpoint"] == 2 and report["last_epoch"] == 6
    assert report["eval_top1"]["tail_slope_per_epoch"] == 8.
    assert report["train_loss"]["delta"] == -5.
    assert report["best_eval_epoch"] == 6 and report["final_top1_gap_pp"] == 12
    assert "omitted" not in json.dumps(report)
    assert probe._trend(rows[:1], cfg, 1)["train_loss"]["tail_slope_per_epoch"] is None
    with pytest.raises(ValueError, match="consecutive"):
        probe._trend([rows[0], rows[2]], cfg, 1)
    with pytest.raises(ValueError, match="full checkpoint"):
        probe._trend([dict(rows[0], limited=True)], cfg, 1)
