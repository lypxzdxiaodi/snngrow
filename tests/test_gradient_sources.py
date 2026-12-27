# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedResNet
from tools import analyze_gradient_sources as probe


def test_forced_reset_uses_teacher_bits_and_dense_derivative():
    # The first charge is above threshold but the teacher stays silent.
    # The second charge crosses threshold only if that reset was suppressed.
    current = torch.tensor([1.25, .25], requires_grad=True)
    teacher = torch.tensor([False, True])
    observed = []
    events = probe._forced(current, SimpleNamespace(v_threshold=1.),
                           lambda cell, events, level: observed.append(level), teacher)
    torch.testing.assert_close(events, teacher.float())
    torch.testing.assert_close(observed[0], torch.tensor([.25, .5]))
    grad, = torch.autograd.grad(events[1], current)
    s = torch.tensor([1., 2.]).sigmoid()
    d = 4 * s * (1 - s)
    torch.testing.assert_close(grad, torch.stack([(1 - 1.25 * d[0]) * d[1], d[1]]))
    with pytest.raises(ValueError, match="matching shapes"):
        probe._forced(current, None, None, teacher[:1])


@pytest.mark.parametrize("sew,neuron,direct", [(None, "plif", False), ("ADD", "if", True),
                                               ("ADD", "if", "bmm")])
def test_gradient_source_probe_preserves_model_and_checks_all_cells(sew, neuron, direct):
    config = SimpleNamespace(device="cpu", seed=422, encoding="rate", steps=2, max_eval_batches=1)
    model = PackedResNet((1, 1), widths=(1, 2), in_channels=1, num_classes=3, sew=sew,
                         neuron=neuron, small_stem=True, backend="reference", bn_mode="stats").eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    data = [(torch.full((2, 1, 3, 5), .4), torch.tensor([0, 1]))]
    report = probe._analyze(config, model, data, direct_reference=direct)
    assert report["samples"] == 2 and report["optimizer_steps"] == 0
    assert report["reference"] == ("unfold and bmm" if direct == "bmm" else
                                   "unfold and matmul" if direct else "F.conv2d")
    # Stem and two first-stage cells, two second-stage cells and optional SEW projection.
    assert report["decisions"] == 4 * (3 * 3 * 5 + (2 + int(bool(sew))) * 2 * 2 * 3)
    assert report["free"]["different_before"] == report["free"]["different_after"]
    assert report["forced"]["different_after"] == 0
    assert report["pairs"]["packed_vs_forced"]["max_abs_logits"] < 1e-6
    if not report["free"]["different_after"]:
        assert report["pairs"]["forced_vs_free"]["max_abs_logits"] == 0
    assert all(p.grad is None for p in model.parameters())
    assert all(not m.training for m in model.modules())
    torch.testing.assert_close(state, model.state_dict(), atol=0., rtol=0.)
    json.dumps(report, allow_nan=False)
