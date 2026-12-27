# SPDX-License-Identifier: Apache-2.0
"""Check independent dense reference transformations and their gradients."""
import pytest
import torch
from torch.nn import functional as F

from tools.resnet_reference import ordered_dense_conv2d


@pytest.mark.parametrize("streams", [1, 2, 3, 5])
@pytest.mark.parametrize("kernel,stride", [(3, (1, 1)), (3, (2, 2)), (1, (2, 2))])
def test_interleaving_preserves_counts_and_derivatives(streams, kernel, stride):
    # Include every threshold and zero. Powers of two make both summations exact.
    x = ((torch.arange(2 * 3 * 7 * 8).view(2, 3, 7, 8) % (streams + 1)).float()
         .requires_grad_())
    w = (((torch.arange(4 * 3 * kernel * kernel).view(4, 3, kernel, kernel) % 7) - 3)
         .float().div(8).requires_grad_())
    pad = (kernel // 2,) * 2
    expected = F.conv2d(x, w, stride=stride, padding=pad)
    actual = ordered_dense_conv2d(x, w, stride, pad, streams)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.arange(actual.numel()).reshape_as(actual).remainder(7).float()
    for a, b in zip(torch.autograd.grad(actual, (x, w), dy),
                    torch.autograd.grad(expected, (x, w), dy)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_invalid_geometry():
    x = torch.ones(1, 1, 4, 4)
    w = torch.ones(1, 1, 3, 3)
    with pytest.raises(ValueError, match="positive integer"):
        ordered_dense_conv2d(x, w, (1, 1), (1, 1), 0)
    with pytest.raises(ValueError, match="FP32"):
        ordered_dense_conv2d(x.double(), w, (1, 1), (1, 1))


@pytest.mark.parametrize("backend,expected", [("ordered", 3), ("counted", 1)])
def test_stream_plan_resets_on_shortcut_projection(backend, expected):
    from snngrow.experimental import PackedResNet
    from tools.resnet_reference import _stream_counts

    model = PackedResNet((2, 2), widths=(3, 6), small_stem=True, num_classes=4,
                         sew="ADD", add_backend=backend)
    counts = _stream_counts(model)
    assert counts["stem.conv"] == counts["layer1.0.first.conv"] == 1
    assert counts["layer2.0.first.conv"] == counts["layer2.0.downsample.conv"] == expected
    assert counts["layer2.1.first.conv"] == (2 if expected == 3 else 1)
    assert counts["layer2.1.second.conv"] == 1


def test_compiler_restored_on_exception(monkeypatch):
    import sys
    from types import SimpleNamespace
    from tools.compare_cifar_thresholds import _compiler

    config = SimpleNamespace(cuda_compiler_options=("--old-flag",))
    monkeypatch.setitem(sys.modules, "spikingjelly", SimpleNamespace(configure=config))
    with pytest.raises(RuntimeError, match="intentional"):
        with _compiler(True):
            assert config.cuda_compiler_options == ("--fmad=false",)
            raise RuntimeError("intentional")
    assert config.cuda_compiler_options == ("--old-flag",)


@pytest.mark.parametrize("sew,neuron", [("ADD", "if"), (None, "plif")])
def test_dense_references_have_independent_neurons(sew, neuron):
    from snngrow.experimental import PackedResNet
    from tools.resnet_reference import ordered_current, torch_resnet

    model = PackedResNet((2, 2), widths=(4, 8), small_stem=True, num_classes=4,
                         neuron=neuron, sew=sew).eval()
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "weight") and m.weight is not None and m.weight.ndim == 4:
                w = torch.arange(m.weight.numel()).reshape_as(m.weight)
                m.weight.copy_((w % 9 - 3).float() / 16)
    x = (torch.arange(3 * 2 * 3 * 8 * 8).view(3, 2, 3, 8, 8) % 3 > 0).float()
    traces = [{}, {}]
    for trace, direct in zip(traces, [False, ordered_current(model)]):
        torch_resnet(model, x, direct=direct,
                     observer=lambda m, y, v: trace.update({m: y.detach()}))
    assert traces[0] and traces[0].keys() == traces[1].keys()
    for cell in traces[0]:
        assert torch.equal(traces[0][cell], traces[1][cell])


@pytest.mark.parametrize("field,value", [("flips", 1), ("max_abs_bn", 1e-6), ("max_abs_logits", 1e-7),
                                         ("grad_l2", None), ("grad_l2", float("nan")),
                                         ("grad_l2", 2e-5)])
def test_strict_check_covers_every_aligned_backend(field, value):
    from tools.compare_cifar_thresholds import _check

    row = {"batch": 23, "native": {"torch": {"flips": 100}},
           "ordered": {k: dict(flips=0, max_abs_bn=0, max_abs_logits=0, grad_l2=1e-5)
                       for k in ("torch", "sj_torch", "sj_cupy")}}
    _check([row], 1e-5)
    row["ordered"]["sj_cupy"][field] = value
    with pytest.raises(AssertionError, match="23 / sj_cupy"):
        _check([row], 1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed CUDA required")
@pytest.mark.parametrize("backend", ["ordered", "counted"])
def test_layout_on_cuda_keeps_three_bitstreams(backend):
    pytest.importorskip("snngrow_backend")
    from snngrow.experimental import PackedConv2d, PackedSpikes, packed_terms_conv2d

    conv = PackedConv2d(16, 16, 3, padding=1, stride=2, bias=False, backend="cuda", device="cuda")
    with torch.no_grad():
        conv.weight.copy_((torch.arange(conv.weight.numel(), device="cuda").view_as(conv.weight)
                           % 11 - 5).float() / 32)
    rng = torch.Generator(device="cuda").manual_seed(17)
    masks = [torch.rand(4, 16, 8, 8, device="cuda", generator=rng) < p for p in (.2, .8, .95)]
    streams = [PackedSpikes.from_bool(x) for x in masks]
    y = packed_terms_conv2d(streams, conv, add_backend=backend)
    ref = ordered_dense_conv2d(sum(x.float() for x in masks), conv.weight, (2, 2), (1, 1),
                               1 if backend == "counted" else 3)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    dy = torch.ones_like(y)
    grad = torch.autograd.grad(y, conv.weight, dy)
    dense = torch.autograd.grad(ref, conv.weight, dy)
    torch.testing.assert_close(grad, dense, rtol=0, atol=0)
