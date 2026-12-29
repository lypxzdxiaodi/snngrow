# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import PackedSpikes, conv2d_reference
from tools import trace_amp_divergence as trace


@pytest.mark.parametrize("scope", ["none", "subset", "all"])
def test_selected_trajectories_follow_c_h_w_order_without_unpacking(scope, monkeypatch):
    gen = torch.Generator().manual_seed(12)
    x = PackedSpikes.from_bool(torch.rand((4, 3, 3, 3, 5), generator=gen) < .75)
    w = torch.randn((5, 3, 3, 3), generator=gen)
    expected = conv2d_reference(x, w, padding=1)
    current = torch.randn(expected.shape, generator=gen)
    original = current.clone()
    mask = torch.full(original.shape[1:], scope == "all")
    if scope == "subset":
        mask[:, ::2, ::2, ::2] = True
    monkeypatch.setattr(PackedSpikes, "unpack", lambda *_: pytest.fail("dense unpack"))
    trace._repair(x, w, current, mask)
    assert torch.equal(current, torch.where(mask, expected, original))


def test_margin_hits_include_equality_and_last_step():
    v = torch.tensor([[[1.125, 1.25, 0.]], [[1.5, .875, .25]]])
    assert trace._near(v, 1., .125).tolist() == [[True, True, False]]
    for margin in (-.1, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="margin"):
            trace._near(v, 1., margin)


def test_selective_counts_are_independent_of_the_fp32_control():
    native = torch.tensor([[1., 2., 0., 0., -.001, .002, 4., 1.],
                           [2., 2., 0., 0., .001, -.005, 7., 0.]])
    control = torch.tensor([[1., 1., -1., -1., 0., 0., 0., 0.],
                            [2., 2., -1., -1., 0., 0., 0., 0.]])
    selective = native.clone()
    selective[1, 1] = 1
    result = trace._summary(native, control, torch.tensor([1, 2]), ("stem.cell",), 2, selective)
    assert result["selective_paired"] == dict(disagreement_removed=0, disagreement_introduced=1,
                                              disagreement_persisted=1)
    assert result["paired"]["disagreement_removed"] == 1
    assert result["selective_stem"]["correct"] == {"fp16": 2, "bf16": 0}
    assert result["selective_stem"]["all"]["stem_flip_sites"] == 11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires packed CUDA")
@pytest.mark.parametrize("neuron", ["if", "plif"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_wide_band_replays_entire_stem_with_fp32_reset_history(neuron, dtype):
    pytest.importorskip("snngrow_backend")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA BF16")
    gen = torch.Generator(device="cuda").manual_seed(1024)
    model = trace.resnet.PackedResNet(
        layers=(1,), widths=(8,), num_classes=10, neuron=neuron, small_stem=True,
        backend="cuda", bn_mode="torch", device="cuda").eval()
    x = PackedSpikes.from_bool(torch.rand((4, 2, 3, 16, 16), generator=gen, device="cuda") < .7)
    expected, _ = trace._trace(model, x, dtype, True, True)
    policy = trace._Selective(1e6)
    actual, _ = trace._trace(model, x, dtype, policy, True)
    amp = "fp16" if dtype == torch.float16 else "bf16"
    assert policy.counts[amp] == dict(selected=4096, total=4096)
    for name, (spikes, voltage, _) in actual.items():
        assert torch.equal(spikes.payload, expected[name][0].payload)
        assert torch.equal(voltage, expected[name][1])
