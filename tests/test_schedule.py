# SPDX-License-Identifier: Apache-2.0
import copy
import json

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.schedule import _choose, apply_schedule


cuda = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                          reason="packed CUDA required")


def test_budget_and_relative_tie_break():
    rows = [dict(median_us=t, peak_bytes=m) for t, m in ((100, 90), (102, 80), (110, 10))]
    assert _choose(rows, None) == (rows[1], True)
    assert _choose(rows, 80) == (rows[1], True)
    assert _choose(rows, 79) == (rows[2], True)
    assert _choose(rows, 0) == (rows[2], False)


def test_cold_start_and_manual_controls():
    for kw in (dict(memory_efficient=0), dict(add_backend="bad"), dict(bn_mode="bad")):
        with pytest.raises(ValueError):
            PackedResNet(**kw)
    net = PackedResNet((1, 1), widths=(16, 32), small_stem=True, sew="ADD",
                       memory_efficient="auto", add_backend="separate")
    x = PackedSpikes.from_bool(torch.zeros(4, 2, 3, 32, 32, dtype=torch.bool))
    apply_schedule(net, x)
    assert net.stem.memory_efficient and net.layer1[0].first.memory_efficient
    assert not net.layer2[0].first.memory_efficient
    assert net.layer2[0].first.add_backend == "separate"
    with pytest.raises(RuntimeError, match="training-mode CUDA"):
        net.calibrate_(x)
    with pytest.raises(ValueError, match="model"):
        net.restore_schedule_({})


def model():
    return PackedResNet((2, 1), widths=(5, 8), num_classes=5, small_stem=True,
                        sew="ADD", neuron="plif", memory_efficient="auto",
                        device="cuda", backend="cuda")


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_calibration_does_not_train_and_restores(dtype):
    net = model()
    net.fc.weight.grad = torch.ones_like(net.fc.weight)
    before = copy.deepcopy(net.state_dict())
    x = torch.rand(3, 1, 3, 7, 5, device="cuda") < .2
    packed = PackedSpikes.from_bool(x)
    state = torch.get_rng_state(), torch.cuda.get_rng_state()
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        report = net.calibrate_(packed, repeats=2, memory_budget_bytes=0)
        assert report["precision"] == str(dtype)
        assert not report["fits_budget"]
        assert report["chosen"]["peak_bytes"] == min(r["peak_bytes"] for r in report["candidates"])
        # Exact policy excludes the separate-convolution reduction.
        assert len(report["candidates"]) == 2
        assert all(c["add"] == "auto" for c in report["candidates"])
        assert report["rate"] == pytest.approx(x.float().mean().item())
        assert all(len(r["samples_us"]) == 2 for r in report["candidates"])
        assert torch.all(net.fc.weight.grad == 1) and net.stem.conv.weight.grad is None
        torch.testing.assert_close(net.state_dict(), before, rtol=0, atol=0)
        torch.testing.assert_close((torch.get_rng_state(), torch.cuda.get_rng_state()), state)
        assert net.clear_schedule_() is net and not net._plans
        net.restore_schedule_(json.loads(json.dumps(report)))
        out = net(packed)
        assert net._active_schedule == (tuple(x.shape), report["chosen"]["memory"],
                                        report["chosen"]["add"])
        with pytest.raises(ValueError):
            net.restore_schedule_({**report, "gpu": "different gpu"})
        # Switching the policy between forward and backward cannot affect replay.
        net.clear_schedule_()
    out.sum().backward()
    assert torch.isfinite(net.stem.conv.weight.grad).all()
    assert net.stem.bn.num_batches_tracked.item() == 1


@cuda
def test_calibrated_fullgraph():
    torch.manual_seed(1055)
    base = model()
    bits = torch.rand(2, 2, 3, 9, 7, device="cuda") < .2
    base.calibrate_(bits, repeats=1)
    other = copy.deepcopy(base)
    ref = base(bits)
    actual = torch.compile(other, fullgraph=True, backend="aot_eager")(bits)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), tuple(other.parameters())),
                               torch.autograd.grad(ref.sum(), tuple(base.parameters())),
                               rtol=5e-4, atol=5e-5)


@cuda
def test_plif_bn_threshold_parity():
    # A unit in layer1.0 sits within a float32 ulp of 0.77 on this fixture.
    # Compare full logits and VJPs without loosening the threshold tolerance.
    from tools.benchmark_resnet import inputs, check
    cudnn, matmul = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        net, x, dy = inputs(18, "ADD", "plif", 4, 4, 32, 966, True,
                            rate=.45, bn_mode="torch")
        errors = check(net, x, dy, methods=("saved", "replay", "separate_saved"))
        assert errors["replay"]["parameters_and_input"] == 83
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = cudnn, matmul


@cuda
@pytest.mark.parametrize("sew", [None, "ADD"])
def test_torch_bn_repeated_vjp(sew):
    net = PackedResNet((2,), widths=(4,), num_classes=5, small_stem=True,
                       bn_mode="torch", sew=sew, device="cuda")
    bits = torch.rand(2, 1, 3, 8, 8, device="cuda") < .3
    loss = net(bits).square().mean()
    first = torch.autograd.grad(loss, tuple(net.parameters()), retain_graph=True)
    again = torch.autograd.grad(loss, tuple(net.parameters()))
    torch.testing.assert_close(first, again)
    assert all(int(m.num_batches_tracked) == 1 for m in net.modules()
               if isinstance(m, torch.nn.BatchNorm2d))
