# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests. Use tools.benchmark_sew_single for actual CUDA replay."""
import pytest
import torch

from snngrow.experimental import PackedBasicBlock, PackedSpikes
from tools import benchmark_sew_single as single


def _unit(**kwargs):
    return PackedBasicBlock(64, 128, 2, sew="ADD", add_backend="ordered",
                            backend="reference", **kwargs).first.eval()


def _terms(n=1, on=False):
    shape = (2, n, 64, 32, 32)
    data = torch.full((2 * n * 8192,), 255 if on else 0, dtype=torch.uint8)
    return tuple(PackedSpikes(data, shape) for _ in range(3))


def test_single_reads_new_payloads_and_forwards_params(monkeypatch):
    unit = _unit(v_reset=None, v_threshold=1.5)
    unit.bn_mode = "torch"
    module = single._SingleProjection(unit).eval()
    seen = []

    def bind(case):
        seen.append(case)
        return lambda: case["packed"][1][:8192].clone()

    monkeypatch.setattr(single, "single_runner", bind)
    with torch.no_grad():
        first, state = module(_terms())
        second, _ = module(_terms(on=True))
    assert state is None
    assert first.shape == second.shape == (2, 1, 128, 16, 16)
    assert not first.payload.any() and second.payload.eq(255).all()
    assert len(seen) == 2 and seen[0]["shape"] == (2, 64, 32, 32)
    assert seen[1]["weight"] is unit.conv.weight
    assert seen[1]["bn"]["running_mean"] is unit.bn.running_mean
    assert seen[1]["cell"] == dict(v_threshold=1.5, v_reset=None)


def test_single_rejects_unsupported_paths():
    plif = _unit(neuron="plif")
    plif.bn_mode = "torch"
    with pytest.raises(ValueError, match="ordered"):
        single._SingleProjection(plif)
    unit = _unit()
    unit.bn_mode = "torch"
    module = single._SingleProjection(unit).eval()
    terms = _terms()
    with torch.enable_grad(), pytest.raises(RuntimeError, match="frozen"):
        module(terms)
    with torch.no_grad():
        with pytest.raises(ValueError, match="three"):
            module(terms[:2])
        with pytest.raises(ValueError, match="matching"):
            module((terms[0], terms[1], _terms(n=2)[2]))
        with pytest.raises(RuntimeError, match="frozen"):
            module.train()(terms)


def test_bitwise_check_reports_flipped_spikes_and_stale_logits():
    bits = torch.tensor([0, 255], dtype=torch.uint8)
    logits = torch.tensor([[0., 3.]])
    pair = (bits, logits)
    single._check(pair, (bits.clone(), logits.clone()), "ok")
    with pytest.raises(AssertionError, match="batch 1 projection flipped 2 of 16 bits"):
        single._check(pair, (bits ^ 1, logits), "batch 1")
    with pytest.raises(AssertionError, match="logits"):
        single._check(pair, (bits, torch.tensor([[-0., 3.]])), "stale")
    with pytest.raises(AssertionError, match="non-finite"):
        single._check(pair, (bits, logits * torch.nan), "bad")


def test_cli_requires_multiple_batches_and_balanced_rounds(tmp_path):
    base = ["--resume", "dummy.pt", "--data", ".", "--output", str(tmp_path / "x.json"),
            "--device-index", "0"]
    for extra in (["--batches", "1"], ["--rounds", "3"], ["--rounds", "2"]):
        with pytest.raises(SystemExit):
            single.main(base + extra)
