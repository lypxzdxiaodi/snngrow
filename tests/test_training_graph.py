# SPDX-License-Identifier: Apache-2.0
import copy
import gc
import weakref

import pytest
import torch
from torch.nn.functional import cross_entropy

from snngrow.experimental import PackedResNet, PackedSpikes, PackedTrainingGraph, packed_sigmoid
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.training_graph import _pool_hint, _pool_key, _slab_bytes

gpu = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                         reason="packed training graph requires CUDA")


def network(device="cuda", **kwargs):
    return PackedResNet((2, 1), widths=(8, 16), small_stem=True, num_classes=7,
                        device=device, v_threshold=.52, **kwargs).train()


def batch(device="cuda", n=4):
    data = torch.rand(3, n, 3, 8, 8, device=device) < .33
    return PackedSpikes.from_bool(data), torch.randint(7, (n,), device=device)


def test_graph_validation():
    model = network("cpu")
    x, y = batch("cpu")
    with pytest.raises(TypeError, match="PackedSpikes"):
        PackedTrainingGraph(model, x.unpack(), y)
    with pytest.raises(ValueError, match="detached"):
        PackedTrainingGraph(model, packed_sigmoid(torch.randn(x.shape, requires_grad=True)), y)
    with pytest.raises(ValueError, match="int64"):
        PackedTrainingGraph(model, x, y.int())
    with pytest.raises(ValueError, match="amp_dtype"):
        PackedTrainingGraph(model, x, y, amp_dtype=torch.float16)
    with pytest.raises(TypeError, match="compact_pool"):
        PackedTrainingGraph(model, x, y, compact_pool=1)
    with pytest.raises(ValueError, match="CUDA"):
        PackedTrainingGraph(model, x, y)


def test_only_dense_direct_sgd_can_skip_trial_update_recordings():
    from snngrow.experimental.training_graph import _direct_sgd

    dense = torch.empty(2, 3)
    assert _direct_sgd((dense, dense[0]))
    assert not _direct_sgd((dense, dense.T))
    assert not _direct_sgd((torch._neg_view(dense),))


def test_compact_pool_respects_allocator_split_limit():
    mib = 1 << 20
    assert _slab_bytes(0, 64 * mib) == 0
    assert _slab_bytes(22 * mib + 1, -1) == 24 * mib
    assert _slab_bytes(7 * mib, 64 * mib) == 0
    assert _slab_bytes(22 * mib + 1, 64 * mib) == 24 * mib
    assert _slab_bytes(22 * mib + 1, 24 * mib) == 0


def test_compact_refinements_use_large_pool_and_respect_local_bounds():
    from snngrow.experimental.training_graph import _refine_sizes, _pool_sizes

    mib = 1 << 20
    estimate = 106 * mib
    coarse = set(_pool_sizes(estimate, -1))
    sizes = _refine_sizes(estimate, -1, 208 * mib, 10 * mib)
    assert sizes[0] == 174 * mib
    assert 0 < len(sizes) <= 2 and not coarse.intersection(sizes)
    for size in sizes:
        assert size % (2 * mib) == 0 and size + 10 * mib < 208 * mib
        grant = dict(profile="local", seed_bytes=size, baseline_bytes=238 * mib)
        assert _pool_hint(grant, "local", estimate, -1) == (estimate, size, 238 * mib)
        assert _pool_hint(grant, "local", estimate, size) is None
        assert _pool_hint(grant, "local", estimate // 2, -1) is None
    assert _refine_sizes(estimate, -1, 20 * mib, 16 * mib) == []
    assert all(s < 150 * mib for s in _refine_sizes(estimate, 150 * mib, 208 * mib, 10 * mib))


def test_pool_hint_must_be_a_local_candidate():
    mib = 1 << 20
    estimate = 64 * mib
    hint = dict(profile="good", seed_bytes=48 * mib, baseline_bytes=96 * mib)
    assert _pool_hint(hint, "good", estimate, -1) == (estimate, 48 * mib, 96 * mib)
    assert _pool_hint(hint, "good", estimate, 48 * mib) is None
    for invalid in (None, {}, dict(hint, profile="other"), dict(hint, seed_bytes=47 * mib),
                    dict(hint, seed_bytes=1024 * mib), dict(hint, baseline_bytes=1),
                    dict(hint, seed_bytes=True), dict(hint, seed_bytes=-1)):
        assert _pool_hint(invalid, "good", estimate, -1) is None


def test_pool_key_distinguishes_execution_and_ignores_weights():
    model = network("cpu", sew="ADD", bn_mode="stats")
    shape = (3, 8, 3, 64, 64)

    def key(net=model, shape=shape, amp=None, groups=(), limit=-1):
        return _pool_key(net, shape, amp, groups, limit)

    base = key()
    assert base == key(network("cpu", sew="ADD", bn_mode="stats"))
    assert base != key(shape=(3, 4, 3, 64, 64))
    assert base != key(amp=torch.bfloat16)
    assert base != key(groups=(((0, 1), .9, .0005),))
    assert base != key(limit=64 << 20)
    for kwargs in (dict(memory_efficient=False), dict(neuron="plif"),
                   dict(add_backend="counted"), dict(detach_reset=True)):
        assert base != key(network("cpu", sew="ADD", bn_mode="stats", **kwargs))
    assert base != key(network("cpu", sew="ADD", bn_mode="torch"))
    model.layer1[1].first.memory_efficient = False
    assert base != key()


@gpu
@pytest.mark.parametrize("sew,cell,mode,memory", [
    ("ADD", "if", "torch", True), ("ADD", "if", "fused", False),
    (None, "plif", "torch", False), (None, "plif", "fused", True)])
@pytest.mark.parametrize("amp", [None, torch.bfloat16])
def test_graph_steps_replace_gradients_and_advance_bn_once(sew, cell, mode, memory, amp, monkeypatch):
    if amp and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    torch.manual_seed(28)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = network(sew=sew, neuron=cell, bn_mode=mode, memory_efficient=memory)
        eager = copy.deepcopy(model)
        opts = [torch.optim.SGD(m.parameters(), lr=.001, momentum=.9, weight_decay=.0005)
                for m in (eager, model)]
        model.fc.bias.grad = torch.ones_like(model.fc.bias)
        monkeypatch.setattr(PackedSpikes, "unpack", lambda *a: pytest.fail("dense unpack"))
        graph = PackedTrainingGraph(model, *batch(), amp_dtype=amp)
        assert not graph.captures_optimizer and graph.steps == 0
        assert torch.equal(model.fc.bias.grad, torch.ones_like(model.fc.bias))
        for actual, expected in zip(model.buffers(), eager.buffers()):
            assert torch.equal(actual, expected)
        old = []
        addresses = None
        for i in range(4):
            x, y = batch()
            for opt in opts:
                opt.param_groups[0]["lr"] = .001 / (i + 1)
            opts[0].zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp is not None, dtype=amp, cache_enabled=False):
                ref = eager(x)
                ref_loss = cross_entropy(ref, y)
            ref_loss.backward()
            if i % 2 == 1:
                opts[1].zero_grad(set_to_none=True)
            loss, logits = graph(x, y)
            assert not loss.requires_grad and not logits.requires_grad
            old.append((loss, logits, ref_loss.detach(), ref.detach()))
            current = [p.grad.data_ptr() for p in model.parameters()]
            if addresses is not None:
                assert current == addresses
            addresses = current
            for actual, expected in zip(model.parameters(), eager.parameters()):
                torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=1e-6)
            for opt in opts:
                opt.step()
            for k, value in model.state_dict().items():
                torch.testing.assert_close(value, eager.state_dict()[k])
            assert model.stem.bn.num_batches_tracked.item() == i + 1
            assert graph.steps == i + 1
        for loss, logits, ref_loss, ref in old:
            torch.testing.assert_close(loss, ref_loss)
            torch.testing.assert_close(logits, ref)
        assert graph.reuse_stats["conv_calls"] > 0
        assert graph.reuse_stats["gradient_bytes"] == sum(
            p.numel() * p.element_size() for p in model.parameters())


@gpu
def test_graph_rejects_stale_model_and_wrong_stream():
    model = network()
    x, y = batch()
    with pytest.raises(ValueError, match="train"):
        PackedTrainingGraph(model.eval(), x, y)
    graph = PackedTrainingGraph(model.train(), x, y)
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="stream"):
            graph(x, y)
    with pytest.raises(ValueError, match="shape"):
        graph(*batch(n=3))
    model.stem.bn.eval()
    with pytest.raises(RuntimeError, match="training mode"):
        graph(x, y)
    model.train()
    old_fc = model.fc
    model.fc = copy.deepcopy(model.fc)
    with pytest.raises(RuntimeError, match="storage"):
        graph(x, y)
    model.fc = old_fc
    model.fc.bias = torch.nn.Parameter(model.fc.bias.detach().clone())
    with pytest.raises(RuntimeError, match="storage"):
        graph(x, y)


def _sgd(model, momentum=.9):
    params = list(model.parameters())
    return torch.optim.SGD([dict(params=params[:-1], weight_decay=.0005),
                            dict(params=params[-1:], momentum=0.)],
                           lr=.004, momentum=momentum, foreach=True)


def _eager(model, optimizer, x, y, amp=None):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=amp is not None, dtype=amp, cache_enabled=False):
        logits = model(x)
        loss = cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    return loss.detach(), logits.detach()


@gpu
@pytest.mark.parametrize("capture_sgd", [False, True])
def test_compact_pool_numerics_and_release(capture_sgd):
    PackedTrainingGraph.clear_pool_cache()
    torch.manual_seed(130)
    with torch.cuda.stream(torch.cuda.Stream()), torch.backends.cudnn.flags(
            benchmark=False, deterministic=True, allow_tf32=False):
        model = network(sew="ADD", neuron="if", memory_efficient=False)
        ref = copy.deepcopy(model)
        opt, ref_opt = _sgd(model), _sgd(ref)
        batches = [(PackedSpikes.from_bool(torch.rand(3, 8, 3, 64, 64, device="cuda") < .33),
                    torch.randint(7, (8,), device="cuda")) for _ in range(2)]
        graph = PackedTrainingGraph(model, *batches[0], compact_pool=True,
                                    optimizer=opt if capture_sgd else None)
        stats = graph.reuse_stats
        assert stats["sgd_captures"] == int(capture_sgd)
        assert stats["deferred_momentum_bytes"] == (
            sum(p.nbytes for p in opt.param_groups[0]["params"]) if capture_sgd else 0)
        if torch.cuda.get_allocator_backend() == "native":
            assert stats["pool_seed_source"] in ("sampled", "warmup_peak")
            assert not stats["pool_cache_hit"]
            if stats["pool_trials"]:
                assert stats["skipped_gc"]
                assert stats["pool_search_us"] >= 0
                assert all(size >= min(dict(stats["pool_trials"]).values())
                           for size in stats["pool_pruned_bytes"])
                assert stats["capture_records"] in (len(stats["pool_trials"]), len(stats["pool_trials"]) + 1)
                sizes = dict(stats["pool_trials"])
                assert 0 in sizes and sizes[stats["pool_seed_bytes"]] == min(sizes.values())
                assert len(stats["refined_seeds_bytes"]) <= 2
                assert set(stats["refined_seeds_bytes"]).issubset(sizes)
                assert min(sizes.values()) <= stats["coarse_reserved_bytes"]
                assert stats["capture_reserved_bytes"] == min(sizes.values())
                assert stats["capture_small_pool_bytes"] <= stats["capture_reserved_bytes"]
                segments = torch.cuda.memory_snapshot()
                if segments and "segment_pool_id" in segments[0]:
                    pool = graph._graph.pool()
                    actual = sum(s["total_size"] for s in segments
                                 if s["segment_pool_id"] == pool)
                    assert actual == stats["capture_reserved_bytes"]
            assert stats["capture_reserved_bytes"] >= stats["pool_seed_bytes"]
        else:
            assert stats["pool_seed_bytes"] == 0
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
        assert not opt.state
        for x, y in batches:
            expected = _eager(ref, ref_opt, x, y)
            opt.zero_grad(set_to_none=True)
            actual = graph(x, y)
            if not capture_sgd:
                opt.step()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(model.state_dict(), ref.state_dict())
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict())
            for p, r in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, r.grad)
        plan = graph.pool_plan
        borrowed = [weakref.ref(p.grad) for p in model.parameters()]
        owner = weakref.ref(graph)
        opt.zero_grad(set_to_none=True)
        del graph
        gc.collect()
        assert owner() is None and not any(ref() is not None for ref in borrowed)
        if stats["pool_trials"]:
            # A fresh model and optimizer must not reuse the old graph, buffers
            # or pointers. All that should survive is the winning size.
            model = copy.deepcopy(ref)
            opt = _sgd(model)
            opt.load_state_dict(copy.deepcopy(ref_opt.state_dict()))
            again = PackedTrainingGraph(model, *batches[0], compact_pool=True,
                                        optimizer=opt if capture_sgd else None)
            assert again.reuse_stats["sgd_captures"] == int(capture_sgd)
            assert again.reuse_stats["deferred_momentum_bytes"] == 0
            assert again.reuse_stats["pool_cache_hit"]
            assert not again.reuse_stats["pool_cache_rejected"]
            assert again.reuse_stats["capture_records"] == 1
            assert again.reuse_stats["pool_seed_bytes"] == stats["pool_seed_bytes"]
            assert not again.reuse_stats["pool_trials"]
            assert again.reuse_stats["pool_search_us"] == 0
            assert again.pool_plan == plan
            torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
            expected = _eager(ref, ref_opt, *batches[0])
            actual = again(*batches[0])
            if not capture_sgd:
                opt.step()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(model.state_dict(), ref.state_dict())
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict())
        PackedTrainingGraph.clear_pool_cache()


@gpu
@pytest.mark.parametrize("resume,amp", [(False, None), (True, torch.bfloat16)])
def test_graph_sgd_resume_variable_lr_and_eager_tail(resume, amp, monkeypatch):
    if amp and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    torch.manual_seed(52)
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        ref = network(sew="ADD", neuron="if", memory_efficient=True)
        ref_opt = _sgd(ref)
        if resume:
            _eager(ref, ref_opt, *batch(), amp)
        model = copy.deepcopy(ref)
        opt = _sgd(model)
        opt.load_state_dict(copy.deepcopy(ref_opt.state_dict()))
        model.fc.bias.grad = torch.ones_like(model.fc.bias)
        monkeypatch.setattr(PackedSpikes, "unpack", lambda *a: pytest.fail("dense unpack"))
        graph = PackedTrainingGraph(model, *batch(), optimizer=opt, amp_dtype=amp)
        assert graph.captures_optimizer and graph.steps == 0
        assert graph.reuse_stats["shared_optimizer_pool"]
        torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
        assert torch.equal(model.fc.bias.grad, torch.ones_like(model.fc.bias))
        for i, n in enumerate((4, 4, 2, 4, 4)):
            if i == 4:
                # Restore into already captured objects. Momentum storage changes.
                model.load_state_dict(ref.state_dict())
                opt.load_state_dict(copy.deepcopy(ref_opt.state_dict()))
            x, y = batch(n=n)
            for group in ref_opt.param_groups:
                group["lr"] = .003 / (i + 1)
            for group in opt.param_groups:
                group["lr"] = (torch.tensor(.003 / (i + 1), device="cuda")
                               if i == 1 else .003 / (i + 1))
            expected = _eager(ref, ref_opt, x, y, amp)
            opt.zero_grad(set_to_none=True)
            actual = graph(x, y) if n == 4 else _eager(model, opt, x, y, amp)
            torch.testing.assert_close(actual, expected)
            assert graph.steps == i + 1 - int(i >= 2)
            assert model.stem.bn.num_batches_tracked.item() == i + 1 + int(resume)
            for p, r in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, r.grad)
                torch.testing.assert_close(opt.state.get(p), ref_opt.state.get(r))
            torch.testing.assert_close(model.state_dict(), ref.state_dict())


@gpu
def test_compact_sgd_eager_first_populates_deferred_buffers(monkeypatch):
    import snngrow.experimental.training_graph as module

    # Simulate a layout requiring an SGD copy in each trial. Exercise the
    # conservative branch without changing training numerics.
    monkeypatch.setattr(module, "_direct_sgd", lambda grads: False)
    model = network(sew="ADD", memory_efficient=True)
    ref = copy.deepcopy(model)
    opt, ref_opt = _sgd(model), _sgd(ref)
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        x, y = batch(n=4)
        graph = PackedTrainingGraph(model, x, y, compact_pool=True, optimizer=opt)
        assert graph.reuse_stats["sgd_captures"] == graph.reuse_stats["capture_records"]
        assert not opt.state
        small = batch(n=2)
        _eager(model, opt, *small)
        _eager(ref, ref_opt, *small)
        expected = _eager(ref, ref_opt, x, y)
        actual = graph(x, y)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.state_dict(), ref.state_dict())
        torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict())


@gpu
def test_cold_process_compact_hint_rebinds_and_preserves_state():
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("native allocator required")
    PackedTrainingGraph.clear_pool_cache()
    net = network(sew="ADD", memory_efficient=False)
    x = PackedSpikes.from_bool(torch.rand(3, 8, 3, 64, 64, device="cuda") < .33)
    y = torch.randint(7, (8,), device="cuda")
    first = PackedTrainingGraph(net, x, y, compact_pool=True)
    if first.pool_plan is None:
        pytest.skip("insufficient free memory for a compact plan")
    # Size 0 is a valid candidate independent of variations in the warmup.
    plan = dict(first.pool_plan, seed_bytes=0)
    ref_loss, ref_logits = first(x, y)
    clone = network(sew="ADD", memory_efficient=False)
    clone.load_state_dict(net.state_dict())
    before = clone.stem.bn.num_batches_tracked.item()
    del first
    PackedTrainingGraph.clear_pool_cache()
    again = PackedTrainingGraph(clone, x, y, compact_pool=True, pool_plan=plan)
    assert again.reuse_stats["pool_seed_source"] == "checkpoint"
    assert again.reuse_stats["capture_records"] == 1
    assert again.reuse_stats["pool_cache_hit"]
    torch.testing.assert_close(again(x, y), (ref_loss, ref_logits))
    assert clone.stem.bn.num_batches_tracked.item() == before + 1


@gpu
def test_low_headroom_and_same_scalar_after_tensor_lr(monkeypatch):
    # Never force a pool search when a shared device lacks headroom.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: (0, 0))
    model = network(sew="ADD", memory_efficient=False)
    ref = copy.deepcopy(model)
    opt, control = _sgd(model), _sgd(ref)
    batch_data = (PackedSpikes.from_bool(torch.rand(3, 8, 3, 64, 64, device="cuda") < .33),
                  torch.randint(7, (8,), device="cuda"))
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        graph = PackedTrainingGraph(model, *batch_data, compact_pool=True, optimizer=opt)
        assert not graph.reuse_stats["skipped_gc"]
        assert graph.reuse_stats["capture_records"] == 1
        rate = graph._sgd.rates[0]
        version = rate._version
        for i, value in enumerate((.004, .002, .004)):
            control.param_groups[0]["lr"] = value
            opt.param_groups[0]["lr"] = torch.tensor(value, device="cuda") if i == 1 else value
            expected = _eager(ref, control, *batch_data)
            actual = graph(*batch_data)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(model.state_dict(), ref.state_dict())
            if not i:
                assert rate._version == version


@gpu
def test_graph_sgd_validation_and_failed_step():
    model = network()
    x, y = batch()
    for opt in (torch.optim.Adam(model.parameters()), _sgd(model.fc),
                torch.optim.SGD(model.parameters(), momentum=.9, nesterov=True)):
        with pytest.raises((ValueError, TypeError), match="SGD"):
            PackedTrainingGraph(model, x, y, optimizer=opt)
    opt = _sgd(model)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=.5)
    graph = PackedTrainingGraph(model, x, y, optimizer=opt)
    opt.param_groups[0]["momentum"] = .5
    with pytest.raises(RuntimeError, match="SGD"):
        graph(x, y)
    assert not opt.state and model.stem.bn.num_batches_tracked.item() == 0
    opt.param_groups[0]["momentum"] = .9
    graph(x, y)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        scheduler.step()
    assert opt.param_groups[0]["lr"] == scheduler.base_lrs[0] * .5
    with torch.no_grad():
        model.fc.bias.fill_(float("nan"))
    state = copy.deepcopy(opt.state_dict())
    params = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(FloatingPointError, match="loss"):
        graph(x, y)
    assert graph.steps == 1
    torch.testing.assert_close(opt.state_dict(), state, atol=0, rtol=0)
    torch.testing.assert_close(list(model.parameters()), params, equal_nan=True, atol=0, rtol=0)


@gpu
@pytest.mark.parametrize("momentum,decay", [(0., 0.), (.9, 0.), (.9, .0005)])
def test_cuda_sgd_rounding_and_views(momentum, decay):
    # A different rounding order can change threshold decisions several
    # steps later even when first-step gradients agree exactly.
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(518)
        p = torch.randn(8193, device="cuda")
        ref = torch.nn.Parameter(p.clone())
        opt = torch.optim.SGD([ref], lr=.05, momentum=momentum, weight_decay=decay,
                              foreach=True)
        v = torch.zeros_like(p) if momentum else None
        rate = p.new_empty(())
        op = cuda_extension().graph_sgd_cuda
        for lr in (.05, .013, .002):
            opt.param_groups[0]["lr"] = lr
            ref.grad = g = torch.randn_like(p)
            opt.step()
            op(p, g, v, rate.fill_(lr), momentum, decay)
            torch.testing.assert_close(p, ref, rtol=0, atol=0)
            if v is not None:
                torch.testing.assert_close(v, opt.state[ref]["momentum_buffer"], rtol=0, atol=0)
        with pytest.raises(RuntimeError):
            op(p, p, v, rate, momentum, decay)
        with pytest.raises(RuntimeError):
            op(p, g[::2], v, rate, momentum, decay)
        with pytest.raises(RuntimeError):
            op(p, g, v, p[:2], momentum, decay)


@gpu
@pytest.mark.parametrize("sew,cell,mode", [
    ("ADD", "if", "torch"), (None, "if", "stats"),
    ("ADD", "plif", "stats"), (None, "plif", "torch")])
@pytest.mark.parametrize("amp", [None, torch.bfloat16])
@pytest.mark.parametrize("cudnn", [False, True])
def test_compact_native_bn_preserves_trajectory_and_gradients(sew, cell, mode, amp, cudnn, monkeypatch):
    from snngrow.experimental.replay import _CACHE_CURRENT
    if amp and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    torch.manual_seed(113)
    with torch.cuda.stream(torch.cuda.Stream()), torch.backends.cudnn.flags(
            enabled=cudnn, benchmark=False, deterministic=True, allow_tf32=False):
        model = network(sew=sew, neuron=cell, bn_mode=mode, memory_efficient=False)
        eager = copy.deepcopy(model)
        opt, ref_opt = _sgd(model), _sgd(eager)
        monkeypatch.setattr(PackedSpikes, "unpack", lambda *a: pytest.fail("dense unpack"))
        graph = PackedTrainingGraph(model, *batch(), amp_dtype=amp, compact_pool=True, optimizer=opt)
        assert _CACHE_CURRENT.get() is None
        stats = graph.reuse_stats
        assert stats["current_cache_layers"] > 0
        factor = 2 if cell == "plif" else 1
        assert stats["released_trajectory_bytes"] == factor * stats["cached_current_bytes"] > 0
        for _ in range(3):
            x, y = batch()
            ref_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp is not None, dtype=amp, cache_enabled=False):
                logits = eager(x)
                loss = cross_entropy(logits, y)
            loss.backward()
            ref_opt.step()
            result = graph(x, y)
            torch.testing.assert_close(result, (loss, logits), atol=0, rtol=0)
            for p, q in zip(model.parameters(), eager.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
            torch.testing.assert_close(model.state_dict(), eager.state_dict(), atol=0, rtol=0)
            torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), atol=0, rtol=0)


@gpu
def test_compact_current_cache_is_scoped_and_respects_custom_bn():
    from snngrow.experimental.replay import _CACHE_CURRENT

    class ShiftedBN(torch.nn.BatchNorm2d):
        def forward(self, x):
            return super().forward(x) + .1

    model = network(sew="ADD", neuron="if", bn_mode="torch", memory_efficient=False)
    model.stem.bn = ShiftedBN(8, device="cuda")
    x, y = batch()
    count = sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        graph = PackedTrainingGraph(model, x, y, compact_pool=True)
        assert graph.reuse_stats["current_cache_layers"] == count - 1
        eager = copy.deepcopy(model)
        expected = _eager(eager, _sgd(eager), x, y)
        torch.testing.assert_close(graph(x, y), expected, atol=0, rtol=0)
        for p, q in zip(model.parameters(), eager.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)

        def fail(*args):
            raise RuntimeError("interrupted warmup")

        handle = model.stem.register_forward_hook(fail)
        try:
            with pytest.raises(RuntimeError, match="interrupted warmup"):
                PackedTrainingGraph(model, x, y, compact_pool=True)
        finally:
            handle.remove()
        assert _CACHE_CURRENT.get() is None
