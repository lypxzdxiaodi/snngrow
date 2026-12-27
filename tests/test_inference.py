# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from snngrow.experimental import PackedInference, PackedResNet, PackedSpikes, packed_sigmoid
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.inference import _EvalProjection, _snapshot

gpu = pytest.mark.skipif(not torch.cuda.is_available() or not hasattr(cuda_extension(), "packed_eval_cuda"),
                         reason="packed CUDA evaluation required")


def make(device="cuda", **kw):
    return PackedResNet((2, 1), widths=(5, 8), small_stem=True, num_classes=7,
                        device=device, memory_efficient="auto", v_threshold=.41, **kw).eval()


def test_validate_snapshot():
    m = make("cpu")
    x = PackedSpikes.from_bool(torch.zeros(1, 1, 3, 8, 8, dtype=torch.bool))
    with pytest.raises(ValueError, match="CUDA"):
        PackedInference(m, x)
    with pytest.raises(TypeError, match="PackedSpikes"):
        PackedInference(m, torch.ones(1))
    with pytest.raises(TypeError, match="compact"):
        PackedInference(m, x, compact=1)
    with pytest.raises(ValueError, match="eval"):
        PackedInference(m.train(), x)


@torch.no_grad()
def test_compact_snapshot_filters_are_aligned_disjoint_and_independent():
    # The odd width exercises alignment padding between slices, and four
    # 3x3 filters put the model just above the 10 MiB packing threshold.
    model = PackedResNet((2,), widths=(273,), num_classes=3, small_stem=True).eval()
    frozen = _snapshot(model, True)
    weights = [p for p in frozen.parameters() if p.ndim == 4]
    assert len({p.untyped_storage().data_ptr() for p in weights}) == 1
    end = 0
    for p in weights:
        assert p.is_contiguous() and p.storage_offset() % 64 == 0
        assert p.storage_offset() >= end
        end = p.storage_offset() + p.numel()
    for name, p in frozen.named_parameters():
        source = model.get_parameter(name)
        assert not p.requires_grad and p.data_ptr() != source.data_ptr()
        assert torch.equal(p, source)
    model.layer1[0].first.conv.weight.zero_()
    assert torch.count_nonzero(frozen.layer1[0].first.conv.weight)


@gpu
@torch.no_grad()
def test_compact_projection_matches_legacy_graph_and_owns_snapshot():
    if not hasattr(cuda_extension(), "packed_eval_projection_cuda"):
        pytest.skip("projection kernel unavailable")
    torch.manual_seed(709)
    net = make(neuron="plif", bn_mode="fused", v_reset=None, decay_input=False)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-.3, .3)
            m.running_var.uniform_(.4, 1.5)
            m.weight.uniform_(.7, 1.3)
            m.bias.uniform_(-.3, .3)
    inputs = [PackedSpikes.from_bool(torch.rand(4, 2, 3, 15, 15, device="cuda") < rate)
              for rate in (.07, .63)]
    reference = [net(x) for x in inputs]
    legacy = PackedInference(net, inputs[0], compact=False)
    compact = PackedInference(net, inputs[0])
    assert compact.fused_projection and not legacy.fused_projection
    assert isinstance(compact.model.layer2[0], _EvalProjection)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in compact.model.modules())
    for t in (*net.parameters(), *net.buffers()):
        t.zero_()
    del net
    for index in (1, 0, 1):
        for run in (compact, legacy):
            torch.testing.assert_close(run(inputs[index]), reference[index], atol=0., rtol=0.)


def test_shared_stream_serializes_graph_submissions(monkeypatch):
    # Simulate a default stream shared by two host threads. Keep the first
    # replay paused until the second call has actually tried to acquire it.
    entered, waiting = Event(), Event()
    lock = Lock()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        def __exit__(self, *args):
            lock.release()

    shape = (1, 1, 1, 1, 8)
    a = PackedSpikes.from_bool(torch.zeros(shape, dtype=torch.bool))
    b = PackedSpikes.from_bool(torch.ones(shape, dtype=torch.bool))
    runner = object.__new__(PackedInference)
    runner._stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: runner._stream)
    runner.shape, runner.device, runner.output_shape = shape, a.device, (1, 1)
    runner._input = PackedSpikes(a.payload, shape)
    runner._logits = torch.zeros(runner.output_shape)
    runner._replay_lock = ObservedLock()

    def replay():
        assert lock.locked()
        entered.set()
        assert waiting.wait(5.)
        runner._logits.fill_(runner._input._data.item())

    runner._graph = SimpleNamespace(replay=replay)
    buf = torch.empty_like(runner._logits)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner, a)
        assert entered.wait(5.)
        second = pool.submit(runner, b, out=buf)
        assert second.result(timeout=10.) is buf
        assert first.result(timeout=10.).item() == 0.
        assert buf.item() == 255.


@gpu
@pytest.mark.parametrize("sew,neuron,bn", [
    (None, "if", "torch"), ("ADD", "if", "torch"), ("ADD", "plif", "torch"),
    ("ADD", "plif", "fused"), (None, "plif", "fused"), ("IAND", "if", "fused"),
    ("AND", "plif", "torch"), ("OR", "if", "torch")])
@pytest.mark.parametrize("graph,fuse", [(False, True), (True, False), (True, True)])
@torch.no_grad()
def test_snapshot_matches_eager_with_changing_input(monkeypatch, sew, neuron, bn, graph, fuse):
    def reject(*_):
        pytest.fail("unexpected dense spike unpack")

    monkeypatch.setattr(PackedSpikes, "unpack", reject)
    torch.manual_seed(864)
    net = make(sew=sew, neuron=neuron, bn_mode=bn, init_tau=2.3)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(std=.2)
            m.running_var.uniform_(.5, 1.5)
            m.weight.uniform_(.8, 1.1)
            m.bias.uniform_(-.1, .1)
    xs = [PackedSpikes.from_bool(torch.rand(4, 1, 3, 9, 7, device="cuda") < p)
          for p in (.15, .95, .47)]
    before = [t.clone() for t in net.buffers()]
    runner = PackedInference(net, xs[0], graph=graph, fuse=fuse)
    assert runner.captured == graph
    expected = [net(x) for x in xs]
    torch.testing.assert_close(list(net.buffers()), before)
    net.fc.bias.add_(1.)
    net.train()
    persistent = runner(xs[0])
    buf = torch.empty_like(expected[1])
    for i in (1, 2, 0, 1):
        out = runner(xs[i], out=buf)
        assert out is buf
        torch.testing.assert_close(out, expected[i], rtol=0, atol=0)
    torch.testing.assert_close(persistent, expected[0], rtol=0, atol=0)


@gpu
def test_stream_and_storage_guards():
    net = make(sew="ADD")
    shape = (2, 2, 3, 8, 8)
    x = PackedSpikes.from_bool(torch.ones(shape, device="cuda", dtype=torch.bool))
    bad = packed_sigmoid(torch.ones(shape, device="cuda", requires_grad=True))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        with torch.inference_mode():
            runner = PackedInference(net, x)
        with pytest.raises(ValueError, match="detach"):
            runner(bad)
        with pytest.raises(ValueError, match="shape"):
            runner(PackedSpikes.from_bool(torch.ones(1, *shape[1:], device="cuda", dtype=torch.bool)))
        with pytest.raises(ValueError, match="out"):
            runner(x, out=torch.empty(2, 7, device="cpu"))
        with pytest.raises(ValueError, match="out"):
            runner(x, out=torch.empty(7, 2, device="cuda").t())
        buf = torch.empty(2, 7, device="cuda")
        runner(x, out=buf)
        side.synchronize()
        used = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(8):
            runner(x, out=buf)
        side.synchronize()
        assert torch.cuda.max_memory_allocated() == used
    with pytest.raises(RuntimeError, match="stream"):
        runner(x)


@gpu
@torch.no_grad()
@pytest.mark.parametrize("graph", [False, True])
def test_frozen_add_profile_matches_new_batches(graph):
    x = PackedSpikes.from_bool(torch.rand(4, 4, 3, 32, 32, device="cuda") < .8)
    model = PackedResNet((2, 1), widths=(32, 64), small_stem=True, num_classes=7,
                         device="cuda", sew="ADD", memory_efficient="auto").eval()
    base = PackedInference(model, x, graph=graph)
    runner = PackedInference(model, x, graph=graph, tune_add=True)
    assert not base.add_profile and runner.add_profile
    assert not model._plans and model._active_schedule is None
    for name, row in runner.add_profile.items():
        assert row["bitwise_equal"]
        assert row["alternative"] == "ordered"
        assert model.get_submodule(name).add_backend == "auto"
        timing = row["median_us"]
        assert row["use_alternative"] == (timing["ordered"] < .97 * timing["auto"])
    for rate in (0., .01, .8, 1.):
        test = PackedSpikes.from_bool(torch.rand(x.shape, device=x.device) < rate)
        torch.testing.assert_close(runner(test), base(test), rtol=0, atol=0)


@gpu
@torch.no_grad()
def test_inference_tuning_preserves_explicit_routes():
    model = make(sew="ADD", add_backend="ordered")
    x = PackedSpikes.from_bool(torch.rand(1, 2, 3, 16, 16, device="cuda") < .5)
    assert not PackedInference(model, x, graph=False, tune_add=True).add_profile
    with pytest.raises(TypeError, match="tune_add"):
        PackedInference(model, x, tune_add=1)
