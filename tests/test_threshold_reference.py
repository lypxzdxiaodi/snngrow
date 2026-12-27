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
            with _compiler(False, enable_fma=True):
                assert config.cuda_compiler_options == ("--fmad=true",)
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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rounded_forward_keeps_master_gradient(dtype):
    from tools.resnet_reference import _GateWeight
    from tools.compare_cifar_thresholds import _gradients

    w = torch.tensor([1.0001234, -1.2345, 2.123456], requires_grad=True)
    x = torch.tensor([0.123456, -2.100032, 0.999999], requires_grad=True)
    rounded = _GateWeight.apply(w, dtype)
    assert rounded.equal(w.detach().to(dtype).float()) and not rounded.equal(w)
    grads = _gradients((rounded * x).sum(), {"w": w, "x": x}, 128.)
    assert grads["x"].equal(rounded)
    assert grads["w"].equal(x) and not grads["w"].equal(x.to(dtype).float())


def test_deep_sew_stream_plan():
    from snngrow.experimental import PackedResNet
    from tools.resnet_reference import _stream_counts
    model = PackedResNet((3, 4, 6, 3), widths=(4, 8, 16, 32), small_stem=True, num_classes=4,
                         sew="ADD", add_backend="ordered")
    plan = _stream_counts(model)
    assert [plan[f"layer{k}.0.downsample.conv"] for k in (2, 3, 4)] == [4, 5, 7]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["ordered", "counted"])
def test_mixed_reference_retains_gate_precision(dtype, mode):
    pytest.importorskip("snngrow_backend")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    from snngrow.experimental import PackedConv2d, PackedSpikes, packed_terms_conv2d
    from tools.compare_cifar_thresholds import _gradients
    conv = PackedConv2d(32, 8, 3, stride=2, padding=1, bias=False, backend="cuda", device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(13)
    masks = [torch.rand(5, 32, 16, 16, generator=rng, device="cuda") < p for p in (.8, .9, .1)]
    streams = [PackedSpikes.from_bool(x) for x in masks]
    with torch.autocast("cuda", dtype=dtype):
        actual = packed_terms_conv2d(streams, conv, add_backend=mode)
        ref = ordered_dense_conv2d(sum(x.float() for x in masks), conv.weight, (2, 2), (1, 1),
                                   1 if mode == "counted" else 3)
        assert torch.is_autocast_enabled()
        assert actual.dtype == ref.dtype == torch.float32
        assert F.conv2d(masks[0].float(), conv.weight).dtype == dtype
    torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
    # Quantized coefficients make the spatial reduction exact. A plain
    # backward through a reduced-precision cast would overflow here.
    dy = torch.randint(1, 8, actual.shape, device="cuda", generator=rng).float()
    grads = [_gradients((y * dy).sum(), dict(conv.named_parameters()), 128.)
             for y in (actual, ref)]
    assert grads[0]["weight"].abs().max() * 128 > torch.finfo(torch.float16).max
    torch.testing.assert_close(grads[0]["weight"], grads[1]["weight"], rtol=0, atol=0)


@pytest.mark.parametrize("k,s,h,t", [(3, 2, 16, 5), (1, 2, 8, 7), (3, 1, 4, 3)])
def test_split_products_keep_values_and_derivatives(k, s, h, t):
    from tools.resnet_reference import _warp_split

    x = torch.arange(2 * 32 * h * h).view(2, 32, h, h).remainder(t + 1).float().requires_grad_()
    co = 64 if k == 1 else 4  # Exercise BMM and the narrow fallback.
    w = ((torch.arange(co * 32 * k * k).reshape(co, 32, k, k) % 9 - 4) / 16).requires_grad_()
    stride, pad = (s, s), (k // 2, k // 2)
    assert _warp_split(x, w, t, stride, pad)
    y = ordered_dense_conv2d(x, w, stride, pad, t)
    ref = F.conv2d(x, w, stride=stride, padding=pad)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    dy = torch.arange(y.numel()).reshape_as(y).remainder(5).float()
    for a, b in zip(torch.autograd.grad(y, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed CUDA required")
@pytest.mark.parametrize("k,s,h,t", [(3, 2, 16, 5), (1, 2, 8, 7), (3, 1, 4, 3)])
def test_ordered_warp_split_matches_cuda(k, s, h, t):
    pytest.importorskip("snngrow_backend")
    from snngrow.experimental import PackedConv2d, PackedSpikes, packed_terms_conv2d

    conv = PackedConv2d(32, 8, k, stride=s, padding=k // 2, bias=False,
                        backend="cuda", device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(1013)
    masks = [torch.rand(32, 32, h, h, generator=rng, device="cuda") < .55 for _ in range(t)]
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            conv.weight.uniform_(-.25, .25, generator=rng)
            terms = [PackedSpikes.from_bool(x) for x in masks]
            y = packed_terms_conv2d(terms, conv, add_backend="ordered")
            ref = ordered_dense_conv2d(sum(m.float() for m in masks), conv.weight, (s, s),
                                       (k // 2, k // 2), t)
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_bf16_neuron_adapter_scoped_to_base_nodes(monkeypatch):
    import sys
    from types import SimpleNamespace
    from tools.compare_cifar_thresholds import _sj_events

    class Cell(torch.nn.Identity):
        pass

    monkeypatch.setitem(sys.modules, "spikingjelly.activation_based",
                        SimpleNamespace(neuron=SimpleNamespace(BaseNode=Cell)))
    model = torch.nn.Sequential(torch.nn.Identity(), Cell())
    observed = []
    x = torch.ones(2, dtype=torch.bfloat16)

    def observe(node, events, level):
        observed.append((node, events.dtype))

    with pytest.raises(RuntimeError, match="probe failure"):
        with _sj_events(model, observe, fp32_cells=True):
            assert model[0](x).dtype == torch.bfloat16
            assert model(x).dtype == torch.float32
            raise RuntimeError("probe failure")
    assert model(x).dtype == torch.bfloat16
    assert observed == [(model[1], torch.float32)]
    with _sj_events(model, observe, fp32_cells=False):
        assert model(x).dtype == torch.bfloat16
    assert observed[-1] == (model[1], torch.bfloat16)


def test_factor_controls_preserve_native_and_ordered():
    from tools.compare_cifar_thresholds import _cases

    base = list(_cases(False, False, True, True))
    assert base == [("native", None, False, False), ("ordered", "ordered", True, False)]
    fp32 = list(_cases(False, True, False, False))
    assert fp32[:-1] == list(_cases(True, False, False, False))
    assert fp32[-1] == ("ordered_fma", "ordered", False, True)
    assert fp32[:2] == base
    mixed = list(_cases(False, True, True, False))
    assert mixed[:len(fp32)] == fp32
    assert {k for k, *_ in mixed[len(fp32):]} == {
        "cells", "bn_cells", "master", "cast", "matched", "matched_fastmath"}
    multi = list(_cases(False, True, True, True))
    assert multi[len(mixed):] == [("single", "single", True, False),
                                  ("multi", "multi", True, False)]


def test_factor_bn_observer_restores_on_error():
    from tools.compare_cifar_thresholds import _bn_inputs

    bn = torch.nn.BatchNorm2d(3).eval()
    x = torch.ones(2, 3, 4, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stop probe"):
        with _bn_inputs(bn, promote=True) as observed:
            assert bn(x).dtype == torch.float32
            assert observed == {"torch.float32"}
            raise RuntimeError("stop probe")
    with _bn_inputs(bn, promote=False) as observed:
        assert bn(x).dtype == torch.bfloat16
        assert observed == {"torch.bfloat16"}


def test_isolated_parameter_family_errors():
    from tools.compare_cifar_thresholds import _gradient_roles

    ref = {"stem.conv.weight": torch.tensor([3.]), "layer1.1.first.conv.weight": torch.tensor([4.]),
           "stem.bn.weight": torch.ones(2), "layer1.0.second.cell.w": torch.tensor(0.),
           "fc.bias": torch.ones(1)}
    other = dict(ref, **{"stem.conv.weight": torch.tensor([4.])})
    assert _gradient_roles(ref, other) == {"conv": .2, "bn": 0., "cell": None, "fc": 0.}
    with pytest.raises(ValueError, match="unexpected"):
        _gradient_roles({"new.weight": torch.ones(1)}, {})


@pytest.mark.parametrize("streams", [1, 3])
def test_reduction_selected_by_stream_count(streams, monkeypatch):
    from tools import resnet_reference as ref

    calls = []
    ordered = ref._ordered_fp32

    def trace(*args):
        calls.append(args[-1])
        return ordered(*args)

    monkeypatch.setattr(ref, "_ordered_fp32", trace)
    x = torch.ones(2, 3, 5, 5) * streams
    w = torch.full((4, 3, 3, 3), .25)
    for policy in ("master", "cast", "matched", "single", "multi", "ordered"):
        calls.clear()
        y = ref.ordered_dense_conv2d(x, w, (1, 1), (1, 1), streams, policy=policy)
        assert y.equal(F.conv2d(x, w, padding=1))
        active = ("single" if streams == 1 else "multi", "ordered")
        assert calls == ([streams] if policy in active else [])
    with pytest.raises(ValueError, match="policy"):
        ref.ordered_dense_conv2d(x, w, (1, 1), (1, 1), streams, policy="unknown")


def test_sj_reference_policy_is_local_and_restored():
    from tools.resnet_reference import _OrderedSJConv, sj_convolution_policy

    source = torch.nn.Conv2d(3, 4, 1, bias=False)
    source.step_mode = "m"
    first, second = (_OrderedSJConv(source, 3) for _ in range(2))
    with pytest.raises(RuntimeError, match="stop probe"):
        with sj_convolution_policy(first, "matched"):
            assert first.policy == "matched" and second.policy == "ordered"
            with sj_convolution_policy(first, "cast"):
                assert first.policy == "cast"
            assert first.policy == "matched"
            raise RuntimeError("stop probe")
    assert first.policy == "ordered"
    with pytest.raises(ValueError, match="ordered SJ"):
        with sj_convolution_policy(source, "master"):
            pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_master_cast_and_matched_have_distinct_rounding(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    x = torch.ones(1, 1, 1, 1, device="cuda", requires_grad=True)
    w = torch.full_like(x, 1.123456, requires_grad=True)
    dy = torch.full_like(x, .123456)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for policy in ("master", "cast", "matched"):
            with torch.autocast("cuda", dtype=dtype):
                y = ordered_dense_conv2d(x, w, (1, 1), (0, 0), policy=policy)
                assert torch.is_autocast_enabled() and y.dtype == torch.float32
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            forward_weight = w if policy == "master" else w.to(dtype).float()
            assert y.equal(forward_weight) and dx.equal(dy * forward_weight)
            assert dw.equal(dy.to(dtype).float() if policy == "cast" else dy)


def test_cast_vs_matched_uses_matched_denominator():
    from tools.compare_cifar_thresholds import _cast_delta

    logits, bn = torch.ones(1, 2), {"running_mean": torch.ones(1)}
    left = logits, 1., {"stem.conv.weight": torch.tensor([3.])}, bn
    right = logits, 1., {"stem.conv.weight": torch.tensor([4.])}, bn
    delta = _cast_delta(left, right)
    assert delta["max_abs_bn"] == delta["max_abs_logits"] == delta["loss_delta"] == 0
    assert delta["grad_l2"] == delta["grad_l2_by_role"]["conv"] == 1. / 3.


def test_strict_plif_repeat_and_loss_checks():
    from tools.compare_cifar_thresholds import _check

    case = dict(flips=0, max_abs_bn=0, max_abs_logits=0, loss_delta=0, grad_l2=1e-7)
    row = {"batch": 11, "ordered": {k: case.copy() for k in ("torch", "sj_torch", "sj_cupy")}}
    row["ordered"]["sj_cupy"]["repeat"] = case.copy()
    # The stock SJ atomic sum may vary. Only the fixed reduction is gated
    # on bitwise repeatability, and both passes must meet alignment bounds.
    row["ordered"]["sj_cupy"]["repeat_cell_grad"] = {"identical": False}
    fixed = dict(case, repeat=case.copy(), repeat_cell_grad={"identical": True})
    row["fixed_decay"] = {"sj_cupy": fixed}
    _check([row], 1e-5)
    fixed["repeat_cell_grad"]["identical"] = False
    with pytest.raises(AssertionError, match="scalar gradients"):
        _check([row], 1e-5)
    fixed["repeat_cell_grad"]["identical"] = True
    fixed["repeat"]["loss_delta"] = .001
    with pytest.raises(AssertionError, match="fixed_decay"):
        _check([row], 1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CuPy PLIF requires CUDA")
def test_sj_plif_partial_reduction_is_local():
    pytest.importorskip("cupy")
    neuron = pytest.importorskip("spikingjelly.activation_based.neuron")
    from tools.resnet_reference import sj_fixed_decay

    cell = neuron.ParametricLIFNode(step_mode="m", backend="cupy").cuda()
    rng = torch.Generator(device="cuda").manual_seed(421)
    x = torch.randn(4, 3, 1027, generator=rng, device="cuda").requires_grad_()
    ds = torch.randn(*x.shape, generator=rng, device="cuda")

    def apply():
        cell.reset()
        y = cell(x)
        return torch.autograd.grad(y, (x, cell.w), ds)

    baseline = apply()
    previous = cell.backward_kernel
    with sj_fixed_decay(cell):
        first = apply()
        second = apply()
    assert cell.backward_kernel is previous
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first[0], baseline[0], rtol=0, atol=0)
    torch.testing.assert_close(first[1], baseline[1], rtol=2e-5, atol=2e-5)
    with pytest.raises(RuntimeError, match="injected"):
        with sj_fixed_decay(cell):
            raise RuntimeError("injected")
    assert cell.backward_kernel is previous


def test_fp32_readout_cpu_api_and_old_schedule():
    from snngrow.experimental import FP32Readout
    from snngrow.experimental.schedule import _signature
    from snngrow.training import Trainer, create_model

    base = create_model(profile="tiny")
    master = create_model(profile="tiny", fp32_readout=True)
    master.load_state_dict(base.state_dict(), strict=True)
    assert type(base.fc) is torch.nn.Linear and isinstance(master.fc, FP32Readout)
    assert _signature(master) == _signature(base) + ["fp32_readout"]
    x = torch.randn(2, 3, master.fc.in_features, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = master.fc(x)
        assert base.fc(x).dtype == torch.bfloat16
    assert y.dtype == torch.float32 and torch.equal(y, base.fc(x))
    with pytest.raises(TypeError, match="numeric rates"):
        master.fc(x.bool())
    with pytest.raises(TypeError, match="FP32 parameters"):
        FP32Readout(3, 1).half()(torch.zeros(5, 3))
    with pytest.raises(TypeError, match="must be a bool"):
        create_model(profile="tiny", fp32_readout="false")
    with pytest.raises(ValueError, match="conflicts"):
        Trainer(model=master, fp32_readout=False)


def test_fp32_readout_resume(tmp_path):
    pytest.importorskip("torchvision")
    from snngrow.training import CIFARData, Trainer, create_model
    from tools import train_cifar

    data = CIFARData(fake=True, val_size=8, steps=1, batch_size=2, device="cpu")
    model = create_model(profile="tiny", fp32_readout=True)
    trainer = Trainer(model=model, data=data, epochs=2, max_train_batches=1,
                      max_eval_batches=1)
    trainer.fit(output=tmp_path, stop_after=1)
    checkpoint = tmp_path / "last.pt"
    with pytest.raises(ValueError, match="mismatch for --fp32-readout"):
        Trainer(fp32_readout=False).fit(resume=checkpoint)
    cfg, state = train_cifar._arguments(["--resume", str(checkpoint)])
    assert cfg.fp32_readout and state["config"].pop("fp32_readout")
    legacy = tmp_path / "legacy.pt"
    torch.save(state, legacy)
    cfg, _ = train_cifar._arguments(["--resume", str(legacy)])
    assert not cfg.fp32_readout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp32_readout_scaled_backward(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    from snngrow.experimental import FP32Readout
    from tools.compare_cifar_thresholds import _readout_deltas

    head = FP32Readout(19, 11, device="cuda")
    x = torch.rand(3, 8, 19, device="cuda", requires_grad=True)
    labels = torch.arange(8, device="cuda")
    result = _readout_deltas(head, x, labels, dtype, 128)
    assert result["fp32"]["exact"] and result["fp32"]["grad_l2"] == 0
    assert not result["autocast"]["exact"]
    assert result["autocast"]["grad_l2_by_role"]["rates"] > 0
    assert x.grad is None and head.weight.grad is None
    with torch.autocast("cuda", dtype=dtype):
        y = head(x)
        assert y.dtype == torch.float32
        assert F.linear(x, head.weight).dtype == dtype
    # A scaled derivative larger than the maximum finite FP16 value must
    # reach the classifier without a cast of dOutput.
    (y.sum() * 131072).backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(head.weight.grad).all()
    assert torch.equal(head.bias.grad, torch.full_like(head.bias, 24 * 131072))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed CUDA required")
@pytest.mark.parametrize("streams", [1, 2])
def test_ordered_stage_two_current_sm86(streams):
    if (torch.cuda.get_device_capability() != (8, 6)
            or torch.backends.cudnn.version() != 90100):
        pytest.skip("SM86 / cuDNN 9.1 regression")
    pytest.importorskip("snngrow_backend")
    from snngrow.experimental import PackedConv2d, PackedSpikes, packed_terms_conv2d

    rng = torch.Generator(device="cuda").manual_seed(1016)
    masks = [torch.rand(64, 128, 16, 16, generator=rng, device="cuda") < .63
             for _ in range(streams)]
    conv = PackedConv2d(128, 128, 3, padding=1, bias=False, backend="cuda").cuda()
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, deterministic=True,
                                                    benchmark=False, allow_tf32=False):
        conv.weight.uniform_(-.23, .23, generator=rng)
        terms = [PackedSpikes.from_bool(x) for x in masks]
        y = conv(terms[0]) if streams == 1 else packed_terms_conv2d(
            terms, conv, add_backend="ordered")
        ref = ordered_dense_conv2d(sum(m.float() for m in masks), conv.weight,
                                   (1, 1), (1, 1), streams)
        torch.testing.assert_close(y, ref, rtol=0, atol=0)


def test_dense_gate_original_shape_groups_and_bias(monkeypatch):
    from snngrow.experimental import dense_gate_conv2d
    from tools import resnet_reference as ref

    x = torch.randn(3, 4, 8, 7)
    w = torch.randn(8, 2, 3, 3)
    b = torch.randn(8)
    expected = F.conv2d(x, w, b, stride=2, padding=2, dilation=2, groups=2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = dense_gate_conv2d(x, w, b, stride=2, padding=2, dilation=2, groups=2)
    assert torch.equal(actual, expected)
    with pytest.raises(TypeError, match="FP32"):
        dense_gate_conv2d(x.bool(), w)

    def reject(*args, **kwargs):
        raise AssertionError("native layout must not evaluate an ordered reduction")

    monkeypatch.setattr(ref, "_ordered_fp32", reject)
    y = ordered_dense_conv2d(x[:, :2], w, (1, 1), (1, 1), 3, policy="matched")
    assert torch.equal(y, F.conv2d(x[:, :2], w, padding=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dense_gate_native_amp_bn_and_backward(dtype):
    from snngrow.experimental import dense_gate_conv2d

    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    x = torch.ones(2, 1, 3, 3, device="cuda", requires_grad=True)
    w = torch.full((1, 1, 1, 1), 1.1234567, device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    bn = torch.nn.BatchNorm2d(1).cuda()
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        with torch.autocast("cuda", dtype=dtype):
            y = dense_gate_conv2d(x, w, b)
            assert y.dtype == bn(y).dtype == torch.float32
            assert torch.equal(y, w.to(dtype).float().expand_as(y))
            assert F.conv2d(x, w).dtype == dtype
        # A reduced-precision dOutput or dWeight would overflow or round.
        dy = torch.full_like(y, 131073.)
        dx, dw, db = torch.autograd.grad(y, (x, w, b), dy)
    assert torch.equal(dx, dy * w.detach().to(dtype).float())
    assert dw.item() == db.item() == dy.numel() * 131073.


@pytest.mark.parametrize("width,kernel,enabled", [(16, 3, False), (8, 3, True), (16, 1, True), (32, 3, True)])
def test_small_probe_scopes_cudnn_to_selected_calls(monkeypatch, width, kernel, enabled):
    from tools import resnet_reference as ref
    seen = []

    def observe(x, w, **kwargs):
        seen.append(torch.backends.cudnn.enabled)
        return F.conv2d(x, w, **kwargs)

    monkeypatch.setattr(ref, "dense_gate_conv2d", observe)
    x = torch.ones(1, 1, width, width, requires_grad=True)
    w = torch.ones(1, 1, kernel, kernel, requires_grad=True)
    with torch.backends.cudnn.flags(enabled=True):
        for policy in ("probe16", "probe8_16", "matched"):
            y = ordered_dense_conv2d(x, w, 1, kernel // 2, policy=policy)
            assert torch.backends.cudnn.enabled
            torch.autograd.grad(y.sum(), (x, w))
    assert seen == [enabled, kernel != 3 or width not in (8, 16), True]


@pytest.mark.parametrize("stride,padding,dilation", [(1, 1, 1), (2, 0, 2),
                                                       ((1, 2), (2, 1), (2, 1))])
def test_padded_dense_gate_border_derivatives(stride, padding, dilation):
    from snngrow.experimental import dense_gate_conv2d

    # Include positive counts, zero, corner pixels and every derivative.
    x = (torch.arange(3 * 4 * 9 * 8) % 4).float().view(3, 4, 9, 8).requires_grad_()
    w = (((torch.arange(8 * 2 * 3 * 3) % 7) - 3).float().view(8, 2, 3, 3) / 8).requires_grad_()
    b = torch.arange(8, dtype=torch.float32, requires_grad=True)
    args = x, w, b, stride, padding, dilation, 2
    ref = F.conv2d(*args)
    out = dense_gate_conv2d(*args, pad_kernel_row=True)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    dy = (torch.arange(out.numel()) % 3).reshape_as(out).float()
    for actual, expected in zip(torch.autograd.grad(out, (x, w, b), dy),
                                torch.autograd.grad(ref, (x, w, b), dy)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(TypeError, match="pad_kernel_row"):
        dense_gate_conv2d(x, w, pad_kernel_row="yes")
    with pytest.raises(ValueError, match="numeric padding"):
        dense_gate_conv2d(x, w, padding="same", pad_kernel_row=True)


@pytest.mark.parametrize("side,k,s,padded", [(8, 3, 1, True), (16, 3, 1, True),
                                               (16, 3, 2, False), (8, 1, 1, False),
                                               (32, 3, 1, False), (4, 3, 1, True)])
def test_cudnn_padding_policy_only_expands_selected_inputs(monkeypatch, side, k, s, padded):
    from tools import resnet_reference as ref
    calls = []
    conv = F.conv2d

    def record(x, w, *args, **kwargs):
        calls.append((x.shape[-2:], w.shape[-2:], torch.backends.cudnn.enabled))
        return conv(x, w, *args, **kwargs)

    def reject(*args, **kwargs):
        raise AssertionError("must not use ordered reductions or unary input decomposition")

    monkeypatch.setattr(F, "conv2d", record)
    monkeypatch.setattr(ref, "_ordered_fp32", reject)
    monkeypatch.setattr(ref, "_unary", reject)
    x, w = torch.ones(2, 2, side, side) * 3, torch.ones(3, 2, k, k)
    with torch.backends.cudnn.flags(enabled=True):
        y = ordered_dense_conv2d(x, w, (s, s), (k // 2,) * 2, 3, policy="pad_row")
    assert calls == [((side + padded, side), (k + padded, k), True)]
    assert torch.equal(y, conv(x, w, stride=s, padding=k // 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("side,dtype", [(16, torch.float16), (8, torch.bfloat16)])
def test_cuda_padded_dense_gate_dispatch_and_amp(side, dtype):
    from snngrow.experimental import dense_gate_conv2d

    if not torch.backends.cudnn.is_available():
        pytest.skip("cuDNN unavailable")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    x = torch.ones(2, 8, side, side, device="cuda", requires_grad=True)
    w = torch.full((8, 8, 3, 3), .234567, device="cuda", requires_grad=True)
    with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=False):
        with torch.autograd.profiler.profile(use_cuda=False) as trace:
            with torch.autocast("cuda", dtype=dtype):
                out = dense_gate_conv2d(x, w, padding=1, pad_kernel_row=True)
                assert torch.is_autocast_enabled() and out.dtype == torch.float32
        assert any(e.name == "aten::cudnn_convolution" for e in trace.function_events)
        expected = F.conv2d(x, w.to(dtype).float(), padding=1)
        torch.testing.assert_close(out, expected, rtol=2e-6, atol=2e-6)
        dx, dw = torch.autograd.grad(out.sum() * 65536, (x, w))
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
        assert dw[0, 0, 1, 1].item() == 65536 * 2 * side**2


def test_local_alignment_gate_requires_finite_results_and_evidence():
    from tools.compare_cifar_thresholds import check_local_alignment

    base = dict(flips=0, max_abs_logits=0., loss_delta=0., max_abs_bn=1.e-7, grad_l2=1.e-6)
    row = {"batch": 1, "cudnn_pad_row": {"torch": base.copy(), "sj_torch": base.copy()},
           "local_plif": {"sj_cupy": dict(base, rounded_cells=17)}}
    check_local_alignment([row], 1.e-5)
    with pytest.raises(AssertionError, match="torch"):
        check_local_alignment([row], 1.e-5, max_bn_abs=0)
    with pytest.raises(ValueError):
        check_local_alignment([], 1.e-5)
    with pytest.raises(ValueError):
        check_local_alignment([row], float("nan"))
    for key, value in (("grad_l2", None), ("grad_l2", float("nan")), ("grad_l2", .1),
                       ("max_abs_logits", .01), ("flips", 1), ("loss_delta", .001),
                       ("max_abs_bn", float("inf"))):
        row["local_plif"]["sj_cupy"] = dict(base, rounded_cells=17, **{key: value})
        with pytest.raises(AssertionError, match="sj_cupy"):
            check_local_alignment([row], 1.e-5)
    row["local_plif"]["sj_cupy"] = dict(base, rounded_cells=0)
    with pytest.raises(ValueError, match="evidence"):
        check_local_alignment([row], 1.e-5)
    row["local_plif"]["sj_cupy"]["reused_if"] = True
    check_local_alignment([row], 1.e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CuPy PLIF requires CUDA")
@pytest.mark.parametrize("reset", [None, 0., .25])
@pytest.mark.parametrize("decay_input", [True, False])
def test_local_cupy_plif_charge_and_scope(reset, decay_input):
    pytest.importorskip("cupy")
    neuron = pytest.importorskip("spikingjelly.activation_based.neuron")
    from spikingjelly import configure
    from snngrow.experimental.amp import rounded_cupy_plif

    cell = neuron.ParametricLIFNode(init_tau=3., v_reset=reset, decay_input=decay_input,
                                  step_mode="m", backend="cupy").cuda()
    other = neuron.ParametricLIFNode(step_mode="m", backend="cupy").cuda()
    previous, flags = cell.forward_kernel, configure.cuda_compiler_options
    v = torch.linspace(.03, .96, steps=2048, device="cuda")
    leak = v - (reset or 0.)
    k = cell.w.detach().sigmoid()
    # Near-threshold inputs expose a contraction in the charge multiply.
    current = ((1. - v) / k + leak if decay_input else 1. - v + leak * k)
    expected = v + ((current - leak) * k if decay_input else current - leak * k)
    current = current.unsqueeze(0).requires_grad_()
    cell.v = v.clone()
    with rounded_cupy_plif(cell, require_all=True) as names:
        assert names == ("",)
        outer = cell.forward_kernel
        assert outer is not previous and other.forward_kernel is None
        with rounded_cupy_plif(cell):
            assert cell.forward_kernel is not outer
        assert cell.forward_kernel is outer
        y = cell(current)
        assert torch.equal(y[0], (expected >= 1.).float())
        assert configure.cuda_compiler_options is flags
    assert cell.forward_kernel is previous
    # The original backward kernel remains valid after the context exits.
    y.sum().backward()
    assert torch.isfinite(current.grad).all() and torch.isfinite(cell.w.grad)
    with pytest.raises(RuntimeError, match="not all"):
        with rounded_cupy_plif(cell, require_all=True):
            pass
    assert cell.forward_kernel is previous
    with pytest.raises(ValueError, match="FP32 input"):
        with rounded_cupy_plif(cell):
            cell(current.half())
    assert cell.forward_kernel is previous and configure.cuda_compiler_options is flags
    with pytest.raises(ValueError, match="at least one"):
        with rounded_cupy_plif(torch.nn.Identity(), require_all=True):
            pass
