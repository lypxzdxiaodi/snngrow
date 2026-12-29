# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import PackedResNet
from tools.benchmark_sew_training import _aggregate, _compare_step, _model, main


def _probe():
    return (torch.tensor([[.5, -.5]]), 1., {"weight": torch.tensor([0., 1.])},
            {"mean": torch.tensor([1.]), "count": torch.tensor(1)})


def test_ordered_probe_checks_all_bits():
    ref, actual = _probe(), _probe()
    assert _compare_step(ref, actual, exact=True)["bitwise"]
    actual[2]["weight"][0] = -0.
    assert not _compare_step(ref, actual, exact=False)["bitwise"]
    with pytest.raises(AssertionError):
        _compare_step(ref, actual, exact=True)
    actual[2]["weight"][0] = 2.
    assert _compare_step(ref, actual, exact=False)["gradients"]["relative_l2"] == 2


def test_training_window_keeps_pauses_in_energy_only():
    rows = [dict(forward=3., backward=6., update=1., loss=1., correct=5, n=8, active=.01),
            dict(forward=2., backward=7., update=1., loss=.5, correct=7, n=8, active=.01)]
    result = _aggregate(rows, .2, 8000, 2**20, True)
    assert result["active_images_s"] == 800
    assert result["mJ_per_image"] == 500
    assert result["active_fraction"] == pytest.approx(.1)
    assert result["top1"] == 75.


@pytest.mark.parametrize("flags", [
    ["--pairs", "1"], ["--duty", ".8"], ["--steps", "0"], ["--steps", "65"],
    ["--lr", "nan"], ["--device-index", "-1"], ["--pairs", "-2"],
])
def test_invalid_training_options_before_gpu(flags):
    with pytest.raises(SystemExit):
        main(["--resume", "checkpoint.pt", "--data", "data", "--output", "report.json", *flags])


def test_model_isolation_and_projection_route():
    base = PackedResNet(layers=(2, 1), widths=(4, 8), in_channels=3, small_stem=True,
                        num_classes=10, sew="ADD", neuron="if", backend="reference",
                        add_backend="ordered", bn_mode="torch").eval()
    for name in ("ordered", "counted", "prior", "torch"):
        model = _model(base, name)
        assert model.training and not base.training
        if name != "torch":
            branch = model.layer2[0].first
            assert not branch.memory_efficient
            assert branch.add_backend == ("counted" if name == "counted" else "ordered")
        assert base.layer2[0].first.add_backend == "ordered"
        assert model.fc.weight.data_ptr() != base.fc.weight.data_ptr()
        assert torch.equal(model.fc.weight, base.fc.weight)
        model.stem.bn.running_mean.fill_(1.)
        assert not base.stem.bn.running_mean.count_nonzero()
