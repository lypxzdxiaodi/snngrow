# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset

from snngrow.experimental import PackedResNet, PackedSpikes
from tools import probe_amp_convergence as probe


def _args(output):
    return ["--resume", "model.pt", "--amp", "fp16", "--output", str(output)]


@pytest.mark.parametrize("extra", [["--seeds", "1", "1"], ["--updates", "1"],
                                    ["--backends", "torch"], ["--backends", "packed", "packed"], ["--lr", "nan"],
                                    ["--momentum", "1"], ["--val-offset", "-1"]])
def test_probe_options(tmp_path, extra):
    with pytest.raises(SystemExit):
        probe._options(_args(tmp_path / "out.json") + extra)


def test_packed_only(tmp_path):
    a = probe._options(_args(tmp_path / "only.json") + ["--backends", "packed"])
    assert not a.compare


def test_probe_refuses_existing_output(tmp_path):
    path = tmp_path / "out.json"
    path.write_text("keep")
    with pytest.raises(SystemExit):
        probe._options(_args(path))
    assert path.read_text() == "keep"


def test_paired_sampling_and_rng_isolation():
    cfg = SimpleNamespace(encoding="rate", steps=3, device="cpu", batch_size=3,
                          validation_seed=64, seed=12)
    data = TensorDataset(torch.rand(12, 3, 5, 5), torch.arange(12))
    before = torch.get_rng_state()
    batches, digest = probe._batches(cfg, data, 3, seed=33)
    assert all(isinstance(x, PackedSpikes) for x, y in batches)
    assert len(torch.cat([y for _, y in batches]).unique()) == 9
    assert probe._batches(cfg, data, 3, seed=33)[1] == digest
    assert probe._batches(cfg, data, 3, seed=44)[1] != digest
    assert probe._batches(cfg, data, 3)[1] == probe._batches(cfg, data, 3)[1]
    assert torch.equal(before, torch.get_rng_state())
    with pytest.raises(ValueError, match="split"):
        probe._batches(cfg, data, 5, seed=44)


def test_sgd_momentum_is_real_and_nonfinite_grads_are_rejected():
    p = torch.nn.Parameter(torch.tensor([1., 2.]))
    opt = torch.optim.SGD([p], lr=.5, momentum=.5)
    grad = torch.tensor([.25, -.25])
    first, _, n = probe._update(opt, {"w": p}, {"w": grad})
    second, _, m = probe._update(opt, {"w": p}, {"w": grad})
    assert n > 0 and m > n and torch.equal(second["w"], 1.5 * first["w"])
    assert p.grad is None
    old = p.detach().clone()
    with pytest.raises(FloatingPointError):
        probe._update(opt, {"w": p}, {"w": grad * float("nan")})
    assert torch.equal(old, p)
    with pytest.raises(FloatingPointError):
        probe._score(torch.tensor([[float("inf"), 0.]]), torch.tensor([1]))


def test_parameter_mapping_checks_every_tensor():
    ref = {"stem.conv.weight": torch.ones(1)}
    actual = {probe.sj_key(k): t for k, t in ref.items()}
    assert probe._as_packed(actual, ref, "sj_torch") == ref
    with pytest.raises(ValueError, match="mismatch"):
        probe._as_packed(dict(actual, extra=torch.ones(1)), ref, "sj_cupy")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="packed AMP requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_two_updates_are_independent_and_leave_starting_state_untouched(dtype):
    pytest.importorskip("snngrow_backend")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    model = PackedResNet((1, 1), widths=(8, 16), small_stem=True, num_classes=4,
                         backend="cuda", bn_mode="torch", memory_efficient=False).cuda()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = SimpleNamespace(neuron="if")
    opts = SimpleNamespace(compare=["torch"], lr=.005, momentum=.9, check_last=True)
    data = [(PackedSpikes.from_bool(torch.rand(2, 3, 3, 8, 8, device="cuda") < .5),
             torch.arange(3, device="cuda")) for _ in range(3)]
    baseline = probe._evaluate(probe.copy.deepcopy(model), before, data[-1:], dtype)
    result = probe._trajectory(opts, cfg, model, data[:2], data[-1:], baseline, dtype,
                               128 if dtype == torch.float16 else 1)
    assert len(result["history"]) == 2
    assert result["shared_last"]["torch"]["gradient_l2"] >= 0
    for step in result["history"]:
        assert step["methods"]["packed"]["update_norm"] > 0
        assert step["methods"]["torch"]["gradient_l2"] >= 0
    for row in result["final"].values():
        assert row["weight_change_norm"] > 0
        assert row["validation"]["samples"] == 3
        assert row["train"]["samples"] == 6
    for k, t in model.state_dict().items():
        assert torch.equal(before[k], t)
