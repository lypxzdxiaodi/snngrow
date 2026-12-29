# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedConv2d
from tools.probe_sew_threshold import (_channel_replay, _filter_count, _near,
                                       _repack, _replay,
                                       _summarize, _unified, _work, main)


def test_screen_includes_equality_and_reset_without_updating_running_stats():
    bn = torch.nn.BatchNorm2d(1)
    unit = SimpleNamespace(bn=bn, cell=SimpleNamespace(v_threshold=1.))
    # Batch-normalized charge is exactly 0.5 each step. At step two
    # equality fires and resets the potential, so step three is outside.
    x = torch.ones((6, 1, 1, 1), requires_grad=True)
    with torch.no_grad():
        bn.weight.zero_()
        bn.bias.fill_(.5)
    saved = {k: v.clone() for k, v in bn.named_buffers()}
    assert _near(x, unit, 3, 1e-7) == 2
    assert _near(x, unit, 1, 1e-7) == 0
    for k, v in bn.named_buffers():
        assert torch.equal(saved[k], v)


def test_unary_repack_preserves_multiplicity_and_one_gradient_edge():
    x = torch.tensor([0., 1., 2., 3.], requires_grad=True)
    planes = _repack(x, 3)
    assert torch.equal(sum(p.unpack().float() for p in planes), x)
    assert planes[0]._carrier is x
    assert all(p._carrier is None for p in planes[1:])


def test_discrepancy_summary_respects_native_execution_order():
    stats = {"b": [2, 1], "a": [0, 1], "c": [0, 0]}
    row = _summarize(("a", "b", "c"), stats)
    assert row["first"] == "a" and row["total"] == 4
    assert row["by_cell"] == {"a": [0, 1], "b": [2, 1]}
    assert _summarize(("c",), {"c": [0]})["first"] is None
    with pytest.raises(ValueError):
        _summarize(("a",), {})


@pytest.mark.parametrize("flags", [
    ["--margin", "0"], ["--margin", "nan"], ["--margin", ".1", ".1"],
    ["--batches", "0"], ["--device-index", "-1"], ["--audit-channels"], ["--packed-grad"],
])
def test_invalid_settings_rejected_before_nvml(flags):
    with pytest.raises(SystemExit):
        main(["--resume", "best.pt", "--data", "data", "--device-index", "0",
              "--output", "diagnosis.json", *flags])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("streams", [1, 3])
def test_packed_replay_gradient_for_numeric_input_counts(streams):
    pytest.importorskip("snngrow_backend")
    conv = PackedConv2d(32, 16, 3, padding=1, bias=False, backend="cuda", device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(928)
    x = torch.randint(streams + 1, (4, 32, 8, 8), device="cuda", generator=gen).float()
    x.requires_grad_()
    # Unit weights and cotangents keep the exact gradient representable.
    with torch.no_grad():
        conv.weight.fill_(1)
    y = _replay(x, conv, streams)
    ref = torch.nn.functional.conv2d(x, conv.weight, padding=1)
    assert torch.equal(y, ref)
    for a, b in zip(torch.autograd.grad(y.sum(), (x, conv.weight)),
                    torch.autograd.grad(ref.sum(), (x, conv.weight))):
        assert torch.equal(a, b)


def test_near_channels_count_all_samples_and_time_steps():
    bn = torch.nn.BatchNorm2d(3)
    with torch.no_grad():
        bn.weight.zero_()
        bn.bias.copy_(torch.tensor([.5, .1, 1.]))
    unit = SimpleNamespace(bn=bn, cell=SimpleNamespace(v_threshold=1.))
    x = torch.ones((8, 3, 2, 3))
    hits = _near(x, unit, 4, 1e-7, channels=True)
    assert hits.tolist() == [24, 0, 48]
    assert _near(x, unit, 4, 1e-7) == hits.sum().item()


def test_channel_work_counts_bias_free_stride_two_geometry():
    x = torch.empty(8, 17, 8, 8)
    w = torch.empty(17, 12, 3, 3)
    slot = 8 * 8 * 8 * 12 * 3 * 3
    assert _work(x, w, 3) == dict(channels=17, replay_channels=3,
                                   dense_macs=17 * slot, replay_macs=3 * slot)


@pytest.mark.parametrize("device,streams", [("cpu", 1), ("cuda", 1), ("cuda", 2), ("cuda", 3)])
def test_selected_filter_order_and_disjoint_gradients(streams, device):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        pytest.importorskip("snngrow_backend")
    conv = PackedConv2d(8, 16, 3, padding=1, bias=False, device=device)
    gen = torch.Generator(device=device).manual_seed(929)
    x = torch.randint(streams + 1, (4, 8, 8, 8), device=device, generator=gen).float()
    x.requires_grad_()
    with torch.no_grad():
        conv.weight.copy_(torch.randint(-2, 3, conv.weight.shape, generator=gen, device=device))
    ref = torch.nn.functional.conv2d(x, conv.weight, padding=1)
    ids = torch.tensor([1, 4, 13], device=device)
    # Deliberately perturb the dense branch to verify only the chosen
    # channels are overwritten and no gradient is counted twice.
    got = _channel_replay(x, conv, streams, ref + 1., ids, audit=True)
    exact = ref + 1.
    exact[:, ids] = ref[:, ids]
    assert torch.equal(got, exact)
    g = torch.randint(-1, 2, got.shape, generator=gen, device=device).float()
    actual = torch.autograd.grad(got, (x, conv.weight), g, retain_graph=True)
    expected = torch.autograd.grad(ref, (x, conv.weight), g)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)


def test_small_multi_stream_aligns_without_replaying_full_layer():
    x = torch.empty(4, 512, 4, 4)
    assert [_filter_count(x, 3, n) for n in (0, 1, 3, 4, 5)] == [0, 4, 4, 4, 8]
    assert _filter_count(x, 1, 3) == 3
    assert _filter_count(torch.empty(4, 64, 16, 16), 2, 3) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("streams", [1, 3])
@pytest.mark.parametrize("selected", [[], [1, 3, 8]])
def test_unified_vjp_matches_packed_backward_with_and_without_replay(streams, selected):
    pytest.importorskip("snngrow_backend")
    gen = torch.Generator(device="cuda").manual_seed(929)
    conv = PackedConv2d(32, 16, 3, padding=1, bias=False, backend="cuda", device="cuda")
    x = torch.randint(streams + 1, (8, 32, 8, 8), device="cuda", generator=gen).float()
    x.requires_grad_()
    ids = torch.tensor(selected, dtype=torch.int64, device="cuda")
    ref = _replay(x, conv, streams)
    dense = torch.nn.functional.conv2d(x, conv.weight, padding=1)
    got = _unified(x, conv, streams, dense, ids, audit=True)
    expected = dense.detach().index_copy(1, ids, ref.detach().index_select(1, ids))
    assert torch.equal(got, expected)
    g = torch.randn(got.shape, device="cuda", generator=gen)
    left = torch.autograd.grad(got, (x, conv.weight), g)
    right = torch.autograd.grad(ref, (x, conv.weight), g)
    for a, b in zip(left, right):
        assert torch.equal(a, b)
