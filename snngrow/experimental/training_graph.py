# SPDX-License-Identifier: Apache-2.0
"""Capture a packed classification step with optional momentum SGD."""
import hashlib
import math
from collections import OrderedDict
from contextlib import contextmanager
from numbers import Real
from threading import Lock
from time import perf_counter_ns

import torch
from torch import nn
from torch.nn import functional as F

from ._backend import cuda_extension
from .conv import PackedConv2d
from .packed import PackedSpikes
from .resnet import PackedResNet
from .replay import _CACHE_CURRENT


def _check_batch(x, y):
    if not isinstance(x, PackedSpikes):
        raise TypeError("expected PackedSpikes")
    if len(x.shape) != 5 or min(x.shape) < 1 or x.requires_grad:
        raise ValueError("expected detached, nonempty [T,N,C,H,W] spikes")
    if (not isinstance(y, torch.Tensor) or y.device != x.device or y.dtype != torch.long
            or y.shape != (x.shape[1],)):
        raise ValueError("expected int64 [N] labels on the spike device")


def _storage(t):
    return t.data_ptr(), t.shape, t.stride(), t.dtype, t.requires_grad


def _slab_bytes(live_bytes, max_split):
    # The native large pool normally grows in units of 2 MiB for large
    # requests and reserves 20 MiB for medium requests.
    unit = 2 << 20
    size = ((live_bytes + unit - 1) // unit) * unit
    # PyTorch 2.5 exposes the default unlimited size_t as signed -1.
    return size if size >= 10 << 20 and (max_split == -1 or size < max_split) else 0


# This cache never owns tensors, streams, models or graph objects. A given
# execution plan may reuse an allocator size, never another graph's storage.
_POOL_PLANS = OrderedDict()
_POOL_LOCK = Lock()


def _pool_key(model, shape, amp, groups, limit):
    # Called after warmup: an auto schedule has already configured each
    # block, including its local replay and multi-stream policy.
    scalars = (bool, int, float, str, type(None))

    def options(m):
        return tuple((k, v) for k, v in sorted(vars(m).items())
                     if not k.startswith("_") and (type(v) in scalars or
                         (type(v) is tuple and all(type(x) in scalars for x in v))))

    modules = tuple((name, type(m).__module__, type(m).__qualname__, options(m))
                    for name, m in model.named_modules())
    layout = tuple((name, t.shape, t.stride(), t.dtype) for name, t in
                   (*model.named_parameters(), *model.named_buffers()))
    cudnn = torch.backends.cudnn
    return (next(model.parameters()).device, tuple(shape), amp, modules, layout, groups,
            "native", limit, cudnn.enabled, cudnn.allow_tf32, cudnn.deterministic,
            cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32,
            torch.are_deterministic_algorithms_enabled())


def _profile_id(key):
    # Checkpoint only a configuration fingerprint. No graph, device pointer
    # or allocator object is portable across processes.
    runtime = (str(torch.__version__), torch.version.cuda, torch.backends.cudnn.version(),
               torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
               torch.cuda.get_allocator_backend())
    # Version 2 changes which activation buffers cross layer boundaries.
    return hashlib.sha256(repr((2, runtime, key)).encode()).hexdigest()


def _pool_sizes(estimate, limit):
    return dict.fromkeys(_slab_bytes(int(estimate * ratio), limit)
                         for ratio in (0, .5, .75, 1., 1.0625, 1.125, 1.25))


def _extra_sizes(estimate, limit):
    # One eighth of the local warmup estimate per bin. A saved size must
    # still be reproducible locally and never exceed twice that estimate.
    coarse = _pool_sizes(estimate, limit)
    return {size for i in range(5, 17)
            if (size := _slab_bytes(estimate * i // 8, limit)) not in coarse}


def _refine_sizes(estimate, limit, reserved, small):
    # A large slab cannot absorb small-pool allocations. Target 7/8 of
    # the measured large footprint, leaving room for fragmentation.
    # Only the actual allocator result can improve the incumbent.
    large = reserved - small
    target = large * 7 // 8
    eligible = (s for s in _extra_sizes(estimate, limit) if s < large)
    return sorted(eligible, key=lambda s: (abs(s - target), s))[:2]


def _resident_pool(graph, device):
    # Process-wide cumulative reservations may include non-graph work or
    # temporary segments. Prefer actual segments still owned by this pool.
    # Older PyTorch snapshots have no segment owner information.
    if torch.cuda.get_allocator_backend() != "native":
        return None
    owner = graph.pool()
    if owner == (0, 0):
        return None
    segments = [s for s in torch.cuda.memory_snapshot()
                if s["device"] == device.index and s.get("segment_pool_id") == owner]
    if not segments:
        return None
    return (sum(s["total_size"] for s in segments),
            sum(s["total_size"] for s in segments if s["segment_type"] == "small"))


def _pool_hint(hint, fingerprint, estimate, limit):
    # Never let a checkpoint request an arbitrary allocation. Require a
    # candidate from the local search grid, including split limits.
    if not isinstance(hint, dict) or hint.get("profile") != fingerprint or not estimate:
        return None
    seed, baseline = hint.get("seed_bytes"), hint.get("baseline_bytes")
    if (type(seed) is not int or type(baseline) is not int or baseline <= 0
            or seed > baseline or (seed not in _pool_sizes(estimate, limit)
                                   and seed not in _extra_sizes(estimate, limit))):
        return None
    return estimate, seed, baseline


@contextmanager
def _recapture(graph, stream, pool=None):
    # torch.cuda.graph performs a full Python GC and synchronizes the device
    # on entry. A compact search with enough headroom prepares once before
    # recording on the same stream, with no replay or optimizer work
    # between them. Keep the default global CUDA capture error checks.
    with torch.cuda.stream(stream):
        graph.capture_begin(pool=pool)
        try:
            yield
        finally:
            graph.capture_end()


def _scalar(value, key):
    if not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"SGD {key} must be a finite nonnegative number")
    return float(value)


def _group_spec(group):
    if any(group.get(k) for k in ("nesterov", "maximize", "differentiable", "fused", "dampening")):
        raise ValueError("captured SGD supports ordinary momentum and weight decay only")
    return (tuple(map(id, group["params"])), _scalar(group["momentum"], "momentum"),
            _scalar(group["weight_decay"], "weight_decay"))


def _alias(t):
    # Capture records in-place kernels without executing them. Give the recording
    # its own version counter and bump the owner's counter only on actual replay.
    return t.new_empty(0).set_(t)


def _direct_sgd(gradients):
    # graph_sgd_cuda updates parameters and momentum in place. Only a
    # gradient layout conversion can allocate from the shared graph pool.
    return all(g.is_contiguous() and not g.is_neg() for g in gradients)


class _CapturedSGD:
    """Fixed buffer addresses for replay, with ordinary SGD state_dict semantics."""

    @torch.no_grad()
    def __init__(self, optimizer, params):
        if type(optimizer) is not torch.optim.SGD:
            raise TypeError("optimizer must be a torch.optim.SGD instance")
        self.optimizer = optimizer
        if not hasattr(cuda_extension(), "graph_sgd_cuda"):
            raise RuntimeError("rebuild the packed extension for graph SGD")
        self.specs = tuple(map(_group_spec, optimizer.param_groups))
        indices = {id(p): i for i, p in enumerate(params)}
        if sorted(k for ids, _, _ in self.specs for k in ids) != sorted(indices):
            raise ValueError("SGD must cover every model parameter exactly once")
        self.groups = []
        self.buffers = {}
        self.rates = []
        self._missing = []
        self.deferred_bytes = 0
        self._scalar_rates = [None] * len(self.specs)
        for ids, momentum, decay in self.specs:
            lr = params[0].new_empty(())
            self.rates.append(lr)
            entries = []
            for key in ids:
                i = indices[key]
                p = params[i]
                if not p.is_contiguous() or p.is_neg():
                    raise ValueError("captured SGD requires contiguous parameters")
                buf = None
                if momentum:
                    # With zero dampening, a zero previous buffer gives SGD's
                    # first step. Publish it only after a successful update.
                    current = self._read_buffer(p)
                    if current is None:
                        self._missing.append((entries, len(entries), p))
                        self.deferred_bytes += p.nbytes
                    else:
                        self.buffers[p] = (current, _storage(current))
                        buf = _alias(current)
                entries.append((i, _alias(p), buf))
            self.groups.append((entries, lr, momentum, decay))
        self.prepare()

    @torch.no_grad()
    def bind(self):
        # Capturing a kernel records its addresses without reading values.
        # Prepare initializes each new buffer before replay, including when
        # an eager tail created momentum in between capture and first use.
        for entries, index, p in self._missing:
            target = torch.empty_like(p)
            self.buffers[p] = (target, _storage(target))
            i, alias, _ = entries[index]
            entries[index] = i, alias, _alias(target)
        self._missing.clear()

    def _read_buffer(self, p):
        buf = self.optimizer.state.get(p, {}).get("momentum_buffer")
        if buf is not None and (not isinstance(buf, torch.Tensor) or buf.device != p.device
                                or buf.dtype != p.dtype or buf.shape != p.shape
                                or buf.layout != torch.strided or buf.requires_grad
                                or not buf.is_contiguous() or buf.is_neg()):
            raise ValueError("invalid SGD momentum buffer")
        return buf

    @torch.no_grad()
    def prepare(self):
        groups = self.optimizer.param_groups
        if tuple(map(_group_spec, groups)) != self.specs:
            raise RuntimeError("SGD configuration changed, rebuild the graph")
        for index, (rate, group) in enumerate(zip(self.rates, groups)):
            value = group["lr"]
            if isinstance(value, torch.Tensor):
                if (value.numel() != 1 or value.requires_grad or not value.is_floating_point()
                        or value.device != rate.device):
                    raise ValueError("SGD lr tensor must be a detached scalar on the model device")
                rate.copy_(value.reshape(()))
                self._scalar_rates[index] = None
            else:
                value = _scalar(value, "lr")
                if self._scalar_rates[index] != value:
                    rate.fill_(value)
                    self._scalar_rates[index] = value
        # An eager tail can populate state before the first graph call. A
        # checkpoint restore can replace the entire optimizer state later on.
        pending = []
        for p, (target, binding) in self.buffers.items():
            if _storage(target) != binding:
                raise RuntimeError("SGD buffer storage changed, rebuild the graph")
            source = self._read_buffer(p)
            if source is not target:
                if source is None:
                    target.zero_()
                else:
                    target.copy_(source)
                pending.append((p, target))
        return pending

    def finite(self, loss):
        valid = torch.isfinite(loss)
        for rate in self.rates:
            valid.logical_and_(torch.isfinite(rate) & (rate >= 0))
        return valid

    @torch.no_grad()
    def warmup(self):
        # Prime the optimizer kernels on disposable storage.
        b = self.rates[0].new_zeros(32)
        self.finite(b[0])
        g = torch.ones_like(b)
        cuda_extension().graph_sgd_cuda(b, g, torch.zeros_like(b), self.rates[0], .9, .0005)

    @torch.no_grad()
    def record(self, gradients):
        for entries, lr, momentum, decay in self.groups:
            for i, p, buf in entries:
                g = gradients[i].resolve_neg().contiguous()
                cuda_extension().graph_sgd_cuda(p, g, buf, lr, momentum, decay)

    def publish(self, pending, params):
        for p, buf in pending:
            self.optimizer.state[p]["momentum_buffer"] = buf
        # The scheduler wraps step(), which CUDA replay bypasses. Notify
        # its call-order check only after a successful captured update.
        if hasattr(self.optimizer.step, "_wrapped_by_lr_sched"):
            self.optimizer._opt_called = True
        torch.autograd.graph.increment_version((*params, *(b for b, _ in self.buffers.values())))


class _ClassifierAdapter(nn.Module):
    """Internal entry point for graph-safe, registered CIFAR classifiers."""

    in_channels = 3


class PackedTrainingGraph:
    """Single-stream packed ResNet training with FP32 parameters and optional BF16 AMP.

    Construct on a representative batch after calibration. Each call returns
    detached (loss, logits), updates running statistics once and REPLACES
    parameter gradients. By default, call optimizer.step() on the same stream
    after each invocation. Pass optimizer=SGD(...) to capture that update too.
    This variant synchronizes to check the loss and LR before applying SGD.
    A failed check leaves parameters, momentum and steps unchanged. Forward
    statistics and gradients still reflect the attempted batch. Optimizer
    hooks are bypassed. Gradients borrow graph storage until the next call.
    No gradient accumulation, hooks, distributed training or input gradients.
    Keep the model, buffers, tensor layouts and layer options fixed. In-place
    optimizer updates and SGD learning-rate changes are supported. Rebuild
    after changing other hyperparameters or model configuration.

    compact_pool=True measures several native allocator segment sizes at
    capture time and retains only the selected graph. This trades longer
    setup for lower reserved memory. A cold search can try two additional
    sizes based on the large segments in the best initial capture. When
    segment ownership is available, reuse_stats["pool_snapshot"] is true
    and capture_reserved_bytes counts resident segments in this graph pool.
    Otherwise it estimates them from cumulative allocator reservations.
    Saved native BN blocks retain the
    convolution result and regenerate the temporal trajectory in backward,
    without a second convolution or running-stat update. Replay does not
    recalibrate. An equivalent graph built in the same process can reuse
    the selected segment size.
    Its pool_plan can also be passed to a new process as a bounded hint.
    Every capture binds fresh model and optimizer storage. Updates with
    contiguous gradients are recorded once after layout search. Missing
    momentum buffers are allocated only when the SGD graph needs them.
    """

    @staticmethod
    def clear_pool_cache():
        """Forget compact-pool sizes without touching live graphs or GPU memory."""
        with _POOL_LOCK:
            _POOL_PLANS.clear()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def __init__(self, model, example, labels, *, amp_dtype=None, optimizer=None, compact_pool=False,
                 pool_plan=None):
        if not isinstance(model, (PackedResNet, _ClassifierAdapter)):
            raise TypeError("expected PackedResNet or registered classifier adapter")
        _check_batch(example, labels)
        if amp_dtype not in (None, torch.bfloat16):
            raise ValueError("amp_dtype must be None or torch.bfloat16")
        if type(compact_pool) is not bool:
            raise TypeError("compact_pool must be bool")
        self.compact_pool = compact_pool
        self.device, self.shape = example.device, example.shape
        self.amp_dtype = amp_dtype
        if self.device.type != "cuda" or self.shape[2] != model.in_channels:
            raise ValueError("expected CUDA input matching model channels")
        self._modules = tuple(model.modules())
        if not all(m.training for m in self._modules):
            raise ValueError("call train() on the entire model first")
        if any(isinstance(m, nn.BatchNorm2d) and m.momentum is None for m in self._modules):
            raise ValueError("use constant BN momentum for capture")
        if any(getattr(m, "backend", None) == "reference" for m in self._modules):
            raise ValueError("use the native packed CUDA backend")
        if cuda_extension() is None:
            raise RuntimeError("build the packed CUDA extension")
        self.model = model
        self._children = [(m, name, child) for m in self._modules
                          for name, child in m.named_children()]
        self._params = tuple(model.parameters())
        self._buffers = tuple(model.buffers())
        if not all(p.requires_grad for p in self._params):
            raise ValueError("all parameters must require gradients")
        if any(t.device != self.device or t.is_floating_point() and t.dtype != torch.float32
               for t in (*self._params, *self._buffers)):
            raise ValueError("expected FP32 model on the spike device")
        self._bindings = [(m, name, t, _storage(t)) for m in self._modules
                          for name, t in (*m.named_parameters(recurse=False),
                                          *m.named_buffers(recurse=False))]
        self._lock = Lock()
        self.captures_optimizer = optimizer is not None
        self.steps = 0
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare outside CUDA capture")
            if amp_dtype is not None and not torch.cuda.is_bf16_supported():
                raise ValueError("BF16 unavailable")
            self._stream = torch.cuda.current_stream()
            self._sgd = _CapturedSGD(optimizer, self._params) if optimizer is not None else None
            self._x = PackedSpikes._owned(example._data.clone(), self.shape)
            self._y = labels.contiguous().clone()
            self.pool_plan = None
            self._capture(pool_plan)

    def _compute(self):
        with torch.autocast("cuda", enabled=self.amp_dtype is not None,
                            dtype=self.amp_dtype, cache_enabled=False):
            self._trajectory = dict(current_cache_layers=0, cached_current_bytes=0,
                                    released_trajectory_bytes=0)
            token = _CACHE_CURRENT.set(self._trajectory if self.compact_pool else None)
            try:
                logits = self.model(self._x)
            finally:
                _CACHE_CURRENT.reset(token)
            loss = F.cross_entropy(logits, self._y)
        gradients = torch.autograd.grad(loss, self._params)
        return loss.detach(), logits.detach(), gradients

    def _warmup(self):
        if not self.compact_pool or torch.cuda.get_allocator_backend() != "native":
            for _ in range(3):
                self._compute()
            return 0, "disabled", None, None

        # Do not reset process-wide peaks. A preceding workload may already
        # have set a higher watermark. In that case sample live bytes during
        # the last warmup instead of sizing the segment from a stale peak.
        key = "allocated_bytes.large_pool."
        before = torch.cuda.memory_stats(self.device)
        for _ in range(2):
            self._compute()
        stats = torch.cuda.memory_stats(self.device)
        groups = () if not self._sgd else tuple(
            (tuple(i for i, _, _ in entries), momentum, decay)
            for entries, _, momentum, decay in self._sgd.groups)
        plan = _pool_key(self.model, self.shape, self.amp_dtype, groups, stats["max_split_size"])
        with _POOL_LOCK:
            cached = _POOL_PLANS.get(plan)
            if cached is not None:
                _POOL_PLANS.move_to_end(plan)
        if cached is not None:
            # The first two warmups initialized all kernels. The third
            # pass exists only to sample allocations for a cold size search.
            return cached[0], "cache", plan, cached

        peak = stats[key + "peak"]
        source = "warmup_peak"
        handles = []
        if peak > before[key + "peak"]:
            # Two complete passes already populated all kernels and recorded
            # the peak. No hook sampling is needed on this path.
            seed = _slab_bytes(peak - before[key + "current"], stats["max_split_size"])
            return seed, source, plan, None
        else:
            source = "sampled"
            peak = before[key + "current"]

            def sample(*args):
                nonlocal peak
                peak = max(peak, torch.cuda.memory_stats(self.device)[key + "current"])

            handles = [self.model.register_forward_hook(sample)]
            handles.extend(p.register_hook(sample) for p in self._params)
        try:
            self._compute()
        finally:
            for handle in handles:
                handle.remove()
        seed = _slab_bytes(peak - before[key + "current"], stats["max_split_size"])
        return seed, source, plan, None

    def _capture(self, pool_plan):
        original = [t.clone() for t in self._buffers]
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self._stream)
        # The graph-private pool reuses dead current storage in stream order.
        # Keeping the tensors here would extend their lifetime, so only record
        # addresses and sizes during capture, never during normal replay.
        currents, adjoints = [], []

        def observe_grad(grad):
            adjoints.append((grad.data_ptr(), grad.nbytes))

        def observe(module, inputs, out):
            currents.append((out.data_ptr(), out.nbytes))
            if out.requires_grad:
                out.register_hook(observe_grad)

        handles = []
        try:
            with torch.cuda.stream(side):
                seed, source, key, cached = self._warmup()
                if self._sgd:
                    self._sgd.warmup()
            handles = [m.register_forward_hook(observe)
                       for m in self._modules if isinstance(m, PackedConv2d)]

            records = sgd_captures = 0
            deferred = self._sgd.deferred_bytes if self._sgd else 0
            self._update = None
            small_bytes = {}
            measured_pool = {}
            refined = []
            coarse_reserved = None

            def record_update():
                nonlocal sgd_captures
                self._sgd.bind()
                self._update = torch.cuda.CUDAGraph()
                with _recapture(self._update, stream=side, pool=self._graph.pool()):
                    self._sgd.record(self._grads)
                sgd_captures += 1

            def record(size):
                nonlocal records
                records += 1
                currents.clear()
                adjoints.clear()
                self._graph = torch.cuda.CUDAGraph()
                if self.compact_pool:
                    before = torch.cuda.memory_stats(self.device)
                context = torch.cuda.graph if records == 1 and not skipped_gc else _recapture
                with context(self._graph, stream=side):
                    if size:
                        # This only populates the allocator free list. No user
                        # tensor aliases the slab and no fill is recorded.
                        slab = torch.UntypedStorage(size, device=self.device)
                        del slab
                    self._loss, self._logits, self._grads = self._compute()
                    if self._sgd:
                        self._finite = self._sgd.finite(self._loss)
                # Keep layout copies in the measured footprint. Otherwise
                # the update cannot affect the score and only the winning
                # gradient addresses need their own optimizer recording.
                if self._sgd and not _direct_sgd(self._grads):
                    record_update()
                if self.compact_pool:
                    resident = _resident_pool(self._graph, self.device)
                    measured_pool[size] = resident is not None
                    if resident is not None:
                        total, small_bytes[size] = resident
                        return total
                    after = torch.cuda.memory_stats(self.device)
                    small_key = "reserved_bytes.small_pool.allocated"
                    total_key = "reserved_bytes.all.allocated"
                    small_bytes[size] = after[small_key] - before[small_key]
                    return after[total_key] - before[total_key]

            def release():
                if self._sgd:
                    self._update = None
                    del self._finite
                del self._grads, self._loss, self._logits, self._graph
                # Release the old graph-private segments before a new trial.
                torch.cuda.empty_cache()

            trials = {}
            pruned = []
            search_us = 0.
            hit = rejected = False
            estimate = seed
            fingerprint = _profile_id(key) if key is not None else None
            free = torch.cuda.mem_get_info(self.device)[0] - deferred if estimate else 0
            skipped_gc = bool(estimate and free >= 3 * estimate)
            if skipped_gc:
                # Preserve the synchronization and allocator cleanup of
                # torch.cuda.graph. Avoid its process-wide Python collection
                # when the same headroom check already admits pool search.
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                limit = torch.cuda.memory_stats(self.device)["max_split_size"]
                if cached is None:
                    cached = _pool_hint(pool_plan, fingerprint, estimate, limit)
                    if cached is not None:
                        source = "checkpoint"
                if (cached is not None and cached[1] in _extra_sizes(estimate, limit)
                        and cached[1] + cached[2] > free):
                    # A previously safe extension of the coarse grid may be
                    # too large alongside the current model. Search afresh.
                    cached = None
                    source = "low_headroom"
                if cached is not None:
                    seed, baseline = cached[1:]
                    reserved = record(seed)
                    if seed and reserved > baseline:
                        # The current allocation pattern no longer fits the
                        # measured unseeded bound. Revert and invalidate.
                        rejected = True
                        release()
                        with _POOL_LOCK:
                            _POOL_PLANS.pop(key, None)
                        seed = 0
                        reserved = record(0)
                    else:
                        hit = True
                else:
                    sizes = _pool_sizes(estimate, limit)
                    # Each trial owns a fresh native graph pool. Its first
                    # slab alone reserves at least its requested bytes. Keep
                    # the earlier winner on ties, as in an exhaustive search.
                    trials[0] = record(0)
                    start = perf_counter_ns()
                    last = 0
                    for size in sizes:
                        if not size:
                            continue
                        if size >= min(trials.values()):
                            pruned.append(size)
                            continue
                        release()
                        trials[size] = record(size)
                        last = size
                    winner = min(trials, key=trials.get)
                    coarse_reserved = trials[winner]
                    # Probe the closest candidate last to avoid rerecording
                    # it when it wins. Never overlap two private pools.
                    extras = _refine_sizes(estimate, limit, coarse_reserved, small_bytes[winner])
                    for size in reversed(extras):
                        if size >= min(trials.values()) or size + trials[0] > free:
                            continue
                        release()
                        trials[size] = record(size)
                        refined.append(size)
                        last = size
                    seed = min(trials, key=trials.get)
                    if seed == last:
                        reserved = trials[seed]
                    else:
                        release()
                        reserved = record(seed)
                    # The first record and warmup are still paid on a cache
                    # hit. Only subsequent trials are one-time search work.
                    search_us = (perf_counter_ns() - start) * .001
                    baseline = trials[0]
                if not rejected:
                    self.pool_plan = dict(profile=fingerprint, seed_bytes=seed, baseline_bytes=baseline)
                    with _POOL_LOCK:
                        _POOL_PLANS[key] = (estimate, seed, baseline)
                        _POOL_PLANS.move_to_end(key)
                        if len(_POOL_PLANS) > 32:
                            _POOL_PLANS.popitem(last=False)
            else:
                seed = 0
                reserved = record(0)
            if self._sgd and self._update is None:
                record_update()
        finally:
            for handle in handles:
                handle.remove()
            self._stream.wait_stream(side)
            with torch.no_grad():
                for t, saved in zip(self._buffers, original):
                    t.copy_(saved)
        self.reuse_stats = dict(conv_calls=len(currents),
                                distinct_addresses=len({p for p, _ in currents}),
                                same_size_reuses=len(currents) - len(set(currents)),
                                observed_current_grads=len(adjoints),
                                backward_reuses=len(adjoints) - len(set(adjoints)),
                                forward_backward_shared=len(set(currents) & set(adjoints)),
                                shared_optimizer_pool=self.captures_optimizer,
                                fused_sgd=self.captures_optimizer,
                                sgd_captures=sgd_captures, deferred_momentum_bytes=deferred,
                                skipped_gc=skipped_gc,
                                gradient_bytes=sum(g.numel() * g.element_size() for g in self._grads))
        if self.compact_pool:
            self.reuse_stats.update(**self._trajectory, pool_seed_bytes=seed, pool_seed_source=source,
                                    pool_trials=[[k, v] for k, v in trials.items()],
                                    pool_pruned_bytes=pruned, pool_search_us=search_us,
                                    capture_reserved_bytes=reserved, capture_records=records,
                                    capture_small_pool_bytes=small_bytes[seed],
                                    pool_snapshot=measured_pool[seed],
                                    coarse_reserved_bytes=coarse_reserved,
                                    refined_seeds_bytes=refined,
                                    pool_cache_hit=hit, pool_cache_rejected=rejected)

    @torch.no_grad()
    def __call__(self, spikes, labels):
        _check_batch(spikes, labels)
        if spikes.shape != self.shape or spikes.device != self.device:
            raise ValueError("batch must match captured shape and device")
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("use the preparation stream")
        with self._lock:
            if not all(m.training for m in self._modules):
                raise RuntimeError("training mode required")
            if (any(getattr(m, name) is not child for m, name, child in self._children)
                    or any(getattr(m, name) is not t or _storage(t) != previous
                           for m, name, t, previous in self._bindings)):
                raise RuntimeError("model storage changed, rebuild the graph")
            pending = self._sgd.prepare() if self._sgd else None
            self._x._data.copy_(spikes._data)
            self._y.copy_(labels)
            self._graph.replay()
            # Device replay does not run the autograd dispatcher a second time.
            torch.autograd.graph.increment_version((*self._buffers, *self._grads))
            for p, g in zip(self._params, self._grads):
                p.grad = g
            if self._sgd:
                if not self._finite.item():
                    raise FloatingPointError("nonfinite loss or invalid SGD learning rate")
                self._update.replay()
                self._sgd.publish(pending, self._params)
            self.steps += 1
            return self._loss.clone(), self._logits.clone()
