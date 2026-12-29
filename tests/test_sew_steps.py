# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedSpikes
from tools.benchmark_sew_steps import (_input, _memory, _optimizer, _restore, _snapshot,
                                       _verify, main)


def test_device_staging_keeps_packed_input():
    events = torch.arange(64).reshape(2, 32) % 3 == 0
    x = PackedSpikes.from_bool(events)
    labels = torch.arange(2)
    packed, tag = _input((x, labels), "ordered", "cpu")
    dense, _ = _input((x, labels), "torch", "cpu")
    assert packed.storage_nbytes == 8
    assert torch.equal(packed.unpack().float(), dense)
    assert torch.equal(tag, labels)


@pytest.mark.parametrize("momentum", [0., .9])
def test_restore_preserves_captured_addresses_and_resets_sgd(momentum):
    base = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
    model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.BatchNorm1d(2))
    cfg = SimpleNamespace(momentum=momentum, weight_decay=.01)
    opt = _optimizer(model, cfg, .1)
    _restore(model, base, opt)
    x = torch.randn(4, 4)
    pointers = [t.data_ptr() for t in model.state_dict().values()]
    pointers += [s["momentum_buffer"].data_ptr() for s in opt.state.values()]

    def step():
        opt.zero_grad(set_to_none=True)
        y = model(x)
        loss = y.square().mean()
        loss.backward()
        opt.step()
        return _snapshot(model, y, loss)

    before = step()
    _restore(model, base, opt)
    assert pointers == ([t.data_ptr() for t in model.state_dict().values()] +
                        [s["momentum_buffer"].data_ptr() for s in opt.state.values()])
    after = step()
    _verify(before, after)
    after[2]["0.weight"].add_(1.)
    with pytest.raises(AssertionError):
        _verify(before, after)


def test_single_batch_memory_boundaries():
    result = _memory(2 << 20, 3 << 20, 6 << 20, 8 << 20)
    assert result["eager_peak_MiB"] == 6
    assert result["eager_working_MiB"] == 3
    assert result["eager_total_MiB"] == 4
    assert result["capture_peak_MiB"] == 8
    with pytest.raises(ValueError):
        _memory(0, 2, 1, 3)


@pytest.mark.parametrize("flags", [
    ["--pairs", "1"], ["--steps", "0"], ["--duty", "nan"],
    ["--lr", "-.1"], ["--device-index", "-1"], ["--steps", "65"],
])
def test_options_fail_before_nvml(flags):
    with pytest.raises(SystemExit):
        main(["--resume", "saved.pt", "--data", "data", "--output", "out.json", *flags])
