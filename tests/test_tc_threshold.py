# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the training-mode Tensor Core threshold probe."""
import copy
import json

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from snngrow.experimental.resnet import _can_chain
from tools import probe_tc_threshold as probe


def test_training_capture_keeps_add_chain_and_all_projection_cells():
    model = PackedResNet(widths=(1, 2, 3, 4), num_classes=2, small_stem=True, sew="ADD",
                         backend="auto", memory_efficient=False, bn_mode="torch").train()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    spikes = PackedSpikes.from_bool(torch.ones(2, 1, 3, 8, 8, dtype=torch.bool))
    dense = probe._dense(copy.deepcopy(model), spikes.unpack().float())
    observed = []

    def check_chain(module, args):
        stages = [getattr(model, f"layer{i}") for i in range(1, 5)]
        observed.append(_can_chain(stages) and torch.is_grad_enabled())

    with model.stem.bn.register_forward_pre_hook(check_chain):
        candidate = probe._packed(model, spikes)
    assert observed == [True]
    report = probe._compare(dense, candidate, torch.zeros(1, dtype=torch.long))
    names = [r["cell"] for r in report["layers"]]
    assert len(names) == 20
    assert names[5:8] == ["layer2.0.first.cell", "layer2.0.second.cell", "layer2.0.downsample.cell"]
    assert report["first_flip"] is None and report["flips"] == 0
    assert report["logits_max_abs"] == 0 and report["prediction_changes"] == 0
    assert all("_torch_bn" not in vars(unit) for unit in model.modules())
    assert all(m.num_batches_tracked.item() == 1 for m in model.modules()
               if isinstance(m, torch.nn.BatchNorm2d))


def test_counts_logical_bits_ties_and_first_in_packed_order():
    x = torch.tensor([[True, False, False], [True, True, False]])
    y = x.clone()
    y[1, 0] = False
    dense = {"shortcut": (~x, x, True), "second": (x, x, True)}
    packed = {"second": PackedSpikes.from_bool(y), "shortcut": PackedSpikes.from_bool(x)}
    reference = torch.tensor([[1., 0.], [0., 2.]])
    candidate = torch.tensor([[1., 0.], [3., 2.]])
    result = probe._compare((reference, dense), (candidate, packed), torch.tensor([0, 1]))
    assert result["first_flip"] == "second"
    assert result["bits"] == 12 and result["flips"] == 7
    assert result["layers"][0]["flips_by_step"] == [0, 1]
    assert result["torch_spikes"] == 6 and result["packed_spikes"] == 5
    assert result["flips_at_ties"] == 4
    assert result["prediction_changes"] == 1
    assert result["torch_correct"] == 2 and result["packed_correct"] == 1
    assert result["logits_max_abs"] == 3 and result["logits_mean_abs"] == .75
    json.dumps(result, allow_nan=False)
    with pytest.raises(RuntimeError, match="neuron names"):
        probe._compare((reference, dense), (candidate, {}), torch.tensor([0, 1]))
    with pytest.raises(FloatingPointError):
        probe._compare((reference, dense), (candidate * float("nan"), packed), torch.tensor([0, 1]))
