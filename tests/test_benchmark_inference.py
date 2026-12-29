# SPDX-License-Identifier: Apache-2.0
"""Inference reporting protocol without GPU, CIFAR or optional SJ imports."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from snngrow.experimental import PackedResNet
from tools import benchmark_inference as bench
from tools import compare_cifar


def test_snapshot_subtracts_unique_allocator_blocks():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(5))
    model.register_buffer("view", model.weight.detach()[1:])
    model.register_buffer("mean", torch.ones(6))
    segments = [dict(address=t.data_ptr(), blocks=[dict(state="active_allocated", size=512)])
                for t in (model.weight, model.mean)]
    snap = bench._snapshot(model, segments)
    assert snap == dict(snapshot_storage_bytes=44, snapshot_allocated_bytes=1024,
                        snapshot_blocks_identified=True)
    before = dict(allocated_bytes=100, reserved_bytes=4096, private_pool_reserved_bytes=512)
    after = dict(allocated_bytes=1200, reserved_bytes=8192, private_pool_reserved_bytes=2560)
    result = bench._residency(before, after, snap)
    assert result["added_allocated_bytes"] == 1100 and result["added_reserved_bytes"] == 4096
    assert result["extra_allocated_bytes"] == 76 and result["extra_reserved_estimate_bytes"] == 3072
    assert result["private_pool_added_bytes"] == 2048
    after["private_pool_reserved_bytes"] = None
    assert bench._residency(before, after, snap)["private_pool_added_bytes"] is None


@pytest.mark.parametrize("include_id", [False, True])
def test_memory_releases_cache_and_filters_other_devices(include_id):
    segments = [dict(device=0, total_size=1000, segment_pool_id=(0, 0)),
                dict(device=0, total_size=3000, segment_pool_id=(1, 0)),
                dict(device=1, total_size=4000, segment_pool_id=(2, 0))]
    if not include_id:
        for segment in segments:
            del segment["segment_pool_id"]
    with patch.object(torch, "cuda") as cuda:
        cuda.current_device.return_value = 0
        cuda.memory_allocated.return_value = 100
        cuda.memory_reserved.return_value = 4000
        cuda.memory_snapshot.return_value = segments
        values, local = bench._memory()
        assert cuda.synchronize.call_count == 2
        cuda.empty_cache.assert_called_once_with()
    assert local == segments[:2]
    assert values["private_pool_reserved_bytes"] == (3000 if include_id else None)


def test_four_packed_modes_compare_all_batches_and_omit_tail():
    class Loader(list):
        dataset = range(15)

    config = SimpleNamespace(device="cpu", seed=127, steps=3, max_eval_batches=8,
                             batch_size=2, encoding="rate")
    loader = Loader((torch.full((2, 3, 4, 4), float(i == 6)), torch.zeros(2, dtype=torch.long))
                    for i in range(7))
    loader.append((torch.zeros(1, 3, 4, 4), torch.zeros(1, dtype=torch.long)))
    models = dict.fromkeys(("packed", "torch", "sj_torch", "sj_cupy"))
    models["packed"] = PackedResNet((1,), widths=(1,), small_stem=True)

    def forward(name, model, packed, dense):
        assert packed.shape == (3, 2, 3, 4, 4)
        result = torch.zeros((2, 10))
        result[:, 0] = 2 if name == "packed" else 1
        return result

    class Runner:
        def __init__(self, *, graph, fuse):
            self.graph, self.fuse = graph, fuse

        def prepare(self, model, example):
            assert not torch.is_grad_enabled()
            self.info = dict(graph=self.graph, fuse=self.fuse, extra_allocated_bytes=36)

        def __call__(self, x):
            logits = forward("packed", None, x, None)
            if self.graph and not self.fuse and x.unpack().all():
                logits[:, 1] = 3.
            return logits

    with patch.object(bench, "_Runner", Runner), patch.object(compare_cifar, "_forward", forward), \
            patch.object(compare_cifar, "_measure", side_effect=lambda call: (call(), 10., 123)):
        result = bench._evaluate(config, models, loader, False)
    assert result["samples"] == 14 and result["excluded_tail_samples"] == 1
    assert result["batches"] == 7 and len(result["eval"]) == 7
    for slot in zip(*result["order"]):
        assert set(slot) == set(result["eval"])
    for name in ("packed_graph", "packed_fuse", "packed_graph_fuse"):
        row = result["eval"][name]
        assert "resident_plus_peak_allocated_bytes" not in row
        assert row["non_model_active_plus_call_peak_bytes"] == 159
        assert row["vs_packed"]["max_abs_logits"] == (3 if name == "packed_graph" else 0)
    graph = result["eval"]["packed_graph"]["vs_packed"]
    assert graph["prediction_agreement_pct"] == pytest.approx(600 / 7)
    assert graph["mean_abs_logits"] == pytest.approx(6 / 140)
    assert result["eval"]["packed_fuse"]["max_abs_logits"] == 1
    assert result["dispatch"]["cold_dispatch"] and not result["dispatch"]["calibration_applied"]
    assert "inactive blocks" in result["resident_note"]


@pytest.mark.parametrize("fused", [False, True])
@torch.no_grad()
def test_cold_dispatch_reports_observed_add_and_removes_hooks(fused):
    import snngrow.experimental.resnet as resnet

    net = PackedResNet((2,), widths=(1,), in_channels=1, num_classes=2,
                       backend="reference", sew="ADD", small_stem=True,
                       memory_efficient="auto", add_backend="auto").eval()
    spikes = torch.ones(1, 1, 1, 2, 3, dtype=torch.bool)
    net._plans[(tuple(spikes.shape), "cpu", "torch.float32")] = ("saved", "separate")
    original = resnet.sum_current

    def apply(terms, conv, mode):
        if fused:
            # Fused execution reads the weights without calling conv.forward.
            return torch.zeros(terms[0].shape), True
        return original(terms, conv, mode)

    with patch.object(resnet, "sum_current", apply), bench._cold_dispatch(net, True) as info:
        net(spikes)
        assert not net._plans
        assert info["cold_dispatch"] and info["checkpoint_calibration_present"]
        assert not info["calibration_applied"] and not info["training_replay"]
        assert info["memory_policy"] == "selective" and info["add_backend"] == "auto"
        assert info["add_layers"] == {
            "layer1.1.first": dict(terms=2, backend="auto", mode="fused" if fused else "separate")}
        assert all(not m._forward_pre_hooks and not m._forward_hooks for m in net.modules())


def test_cold_dispatch_cleans_up_after_warmup_error():
    net = PackedResNet((1,), widths=(1,), sew="ADD")
    with pytest.raises(RuntimeError, match="warmup"):
        with bench._cold_dispatch(net, False):
            raise RuntimeError("warmup failed")
    assert all(not m._forward_pre_hooks and not m._forward_hooks for m in net.modules())


def test_cli_uses_checkpoint_checks_and_fixed_batch_defaults():
    flags = ["--resume", "best.pt", "--test", "--output", "report.json"]
    saved = {"calibration": {"chosen": {"add": "separate"}}}
    with patch.object(compare_cifar, "_arguments", return_value=(1, 2, saved)) as parse, \
            patch.object(compare_cifar, "_run") as execute:
        bench.main(flags)
        parse.assert_called_once_with(flags, description=bench.__doc__, batch_size=16, batches=32)
        execute.assert_called_once()
        assert execute.call_args.args[:3] == (1, 2, saved)
        callback = execute.call_args.args[3]
        assert callback.func is bench._evaluate
        assert callback.keywords == {"checkpoint_calibration_present": True}
