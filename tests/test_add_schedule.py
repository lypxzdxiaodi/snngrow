# SPDX-License-Identifier: Apache-2.0
import copy
import json

import pytest
import torch

from snngrow.experimental import PackedResNet, PackedSpikes
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.schedule import (_configure, _first_flip, _guard_routes,
                                           _packed_trace, apply_schedule)


def _model(device):
    return PackedResNet((2, 1), widths=(32, 64), num_classes=3, small_stem=True,
                        sew="ADD", memory_efficient=False, bn_mode="stats", device=device)


def test_firing_guard_restores_only_the_offending_route():
    net = _model("cpu")
    names = ("layer1.1.first", "layer2.0.first")
    first, later = (net.get_submodule(n) for n in names)
    shape = (1, 1, 3, 8, 8)

    def step():
        # Inject one changed threshold decision in an earlier block.
        for unit in (first, later):
            flipped = unit is first and first.add_backend == "counted"
            spike = PackedSpikes.from_bool(torch.tensor([flipped]))
            for hook in unit._forward_hooks.values():
                hook(unit, (), (spike, None))

    ref = _packed_trace(net, step)
    _configure(net, shape, "saved", names)
    assert _first_flip(ref, _packed_trace(net, step)) is first
    changes = []
    kept = _guard_routes(net, shape, "saved", names, [(step, ref)], changes)
    assert changes == [dict(memory="saved", batch=0, first=names[0], removed=[names[0]])]
    assert kept == (names[1],)
    assert first.add_backend == "auto" and later.add_backend == "counted"
    assert _first_flip(ref, _packed_trace(net, step)) is None

    # Removing the last route to fix batch 1 now reveals a mismatch in
    # batch 0, which must be checked again despite its initial agreement.
    def emit(unit):
        spike = PackedSpikes.from_bool(torch.tensor([True]))
        for hook in unit._forward_hooks.values():
            hook(unit, (), (spike, None))

    def earlier():
        step()
        if first.add_backend == later.add_backend:
            # The first batch agrees when either both or neither switch.
            for hook in first._forward_hooks.values():
                hook(first, (), (PackedSpikes.from_bool(torch.tensor([False])), None))

    def other():
        earlier()
        if later.add_backend == "counted":
            emit(later)

    changes = []
    assert not _guard_routes(net, shape, "saved", names, [(earlier, ref), (other, ref)], changes)
    assert [r["batch"] for r in changes] == [1, 0]
    with pytest.raises(RuntimeError, match="different firing"):
        _first_flip(ref, {})
    assert all(not u._forward_hooks for u in net.modules())


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                    reason="packed CUDA required")
def test_aligned_layer_profile_roundtrip_and_shape_isolation():
    torch.manual_seed(491)
    net = _model("cuda")
    x = PackedSpikes.from_bool(torch.rand(2, 2, 3, 8, 8, device="cuda") < .6)
    state = copy.deepcopy(net.state_dict())
    with pytest.raises(ValueError, match="guard samples"):
        net.calibrate_(x, guard_samples=[torch.zeros(1, 2, 3, 8, 8, device="cuda", dtype=torch.bool)])
    extra = torch.rand(*x.shape, device="cuda") < .05
    report = json.loads(json.dumps(net.calibrate_(x, repeats=1, guard_samples=[extra]),
                                   allow_nan=False))
    assert report["guard_batches"] == 2
    torch.testing.assert_close(net.state_dict(), state, atol=0, rtol=0)
    assert not any(p.grad is not None for p in net.parameters())
    assert set(report["add_profiles"]) == {
        "layer1.1.first", "layer2.0.first", "layer2.0.downsample"}
    for row in report["add_profiles"].values():
        assert len(row["rates"]) in (2, 3)
        assert all(0 <= p <= 1 for p in row["rates"])
        assert min(row["median_us"].values()) > 0
    # Exercise per-layer restoration independent of timing noise.
    assert report["version"] == 2 and report["numeric_policy"] == "exact"
    assert all("counted" not in p["median_us"] for p in report["add_profiles"].values())
    report["chosen"].update(add="auto", ordered_layers=["layer1.1.first"])
    net.clear_schedule_().restore_schedule_(report)
    apply_schedule(net, x)
    assert net.layer1[1].first.add_backend == "ordered"
    report["chosen"]["counted_layers"] = ["layer1.1.first"]
    with pytest.raises(ValueError, match="invalid exact"):
        net.restore_schedule_(report)
    # Explicitly requested v1 policy and old checkpoints are still readable.
    legacy = net.calibrate_(x, repeats=1, numeric_policy="guarded")
    assert legacy["version"] == 1
    report = json.loads(json.dumps(legacy))
    report.pop("numeric_policy")
    report["chosen"].update(add="auto", counted_layers=["layer1.1.first"])
    net.clear_schedule_().restore_schedule_(report)
    apply_schedule(net, x)
    assert net.layer1[1].first.add_backend == "counted"
    assert net.layer2[0].first.add_backend == "auto"
    apply_schedule(net, PackedSpikes.from_bool(torch.rand(1, 2, 3, 8, 8, device="cuda") < .5))
    assert net.layer1[1].first.add_backend == "auto"
    for bad in (["fc"], ["unknown"], ["layer2.0.first"] * 2, "all"):
        report["chosen"]["counted_layers"] = bad
        with pytest.raises(ValueError, match="counted layers"):
            net.restore_schedule_(report)
