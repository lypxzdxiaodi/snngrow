# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape, snapshot-based packed ResNet inference."""
import copy
from threading import Lock

import torch
from torch import nn

from ._backend import cuda_extension
from .block import PackedConvBNNeuron
from .conv import PackedConv2d
from .neurons import PackedPLIFCell
from .packed import PackedSpikes
from .resnet import PackedBasicBlock, PackedResNet, _IdentityInput
from .schedule import _precision, _profile_examples, apply_schedule
from .terms import sum_current


class _EvalConvBN(nn.Module):
    """Keep only the frozen coefficients read by the eval kernels."""

    def __init__(self, unit):
        super().__init__()
        self.conv = unit.conv
        bn = unit.bn
        mean = bn.running_mean
        inv = torch.rsqrt(bn.running_var + bn.eps)
        gamma = bn.weight.detach() if bn.weight is not None else torch.ones_like(inv)
        beta = bn.bias.detach() if bn.bias is not None else torch.zeros_like(inv)
        # Numeric merges always use nn.BatchNorm2d, including both sides
        # of a projected Spiking shortcut, regardless of the model BN mode.
        if getattr(unit, "bn_mode", "torch") in ("torch", "stats") or isinstance(unit, _IdentityInput):
            scale, offset = gamma, beta
        else:
            scale = inv * gamma
            offset = -mean * scale + beta
            mean, inv = None, None
        for name, t in (("mean", mean), ("invstd", inv), ("scale", scale), ("offset", offset)):
            self.register_buffer(name, t)


class _EvalUnit(_EvalConvBN):
    """Emit only the packed sequence used by the next ResNet layer."""

    def __init__(self, unit):
        super().__init__(unit)
        self.add_backend = getattr(unit, "add_backend", "auto")
        cell = unit.cell
        self.threshold, self.reset = cell.v_threshold, cell.v_reset
        plif = isinstance(cell, PackedPLIFCell)
        self.decay = cell.decay_input if plif else False
        self.register_buffer("w", cell.w.detach() if plif else None)

    def forward(self, spikes, identity=None):
        if isinstance(spikes, tuple):
            current = sum_current(spikes, self.conv, self.add_backend)[0]
        else:
            current = self.conv(spikes)
        payload = cuda_extension().packed_eval_cuda(
            current, self.mean, self.invstd, self.scale, self.offset,
            self.w, None if identity is None else identity._data,
            self.decay, self.threshold, self.reset)
        return PackedSpikes._owned(payload, tuple(current.shape)), None


class _EvalProjection(nn.Module):
    """Consume both projected currents directly, with one packed output."""

    def __init__(self, block):
        super().__init__()
        self.first = _EvalUnit(block.first)
        self.second = _EvalUnit(block.second)
        self.downsample = _EvalConvBN(block.downsample)

    def forward(self, x):
        main, skip = self.second, self.downsample
        current = main.conv(self.first(x)[0])
        payload = cuda_extension().packed_eval_projection_cuda(
            current, main.mean, main.invstd, main.scale, main.offset, main.w,
            skip.conv(x), skip.mean, skip.invstd, skip.scale, skip.offset,
            main.decay, main.threshold, main.reset)
        return PackedSpikes._owned(payload, tuple(current.shape))


def _fuse(module, projection):
    for name, child in list(module.named_children()):
        if isinstance(child, PackedConvBNNeuron):
            setattr(module, name, _EvalUnit(child))
        elif (projection and type(child) is PackedBasicBlock and child.sew is None
              and child.downsample is not None):
            setattr(module, name, _EvalProjection(child))
        else:
            _fuse(child, projection)


def _snapshot(model, compact):
    """Copy large FP32 filters directly into disjoint aligned slices."""
    memo = {}
    if compact:
        filters = {}
        for module in model.modules():
            if isinstance(module, PackedConv2d):
                weight = module.weight
                if type(weight) is nn.Parameter and weight.is_contiguous():
                    filters[id(weight)] = weight
        # Large ResNets have many 1-10 MiB filters. Separate allocations
        # can leave unusable tails in multiple 20 MiB caching-allocator
        # segments. Do not promote a small model into that size class.
        size = sum((p.numel() + 63) // 64 * 64 for p in filters.values())
        if size >= 10 * 1024**2 // 4:
            storage = next(iter(filters.values())).new_empty(size)
            offset = 0
            for key, p in filters.items():
                value = storage.narrow(0, offset, p.numel()).view_as(p)
                value.copy_(p.detach())
                memo[key] = nn.Parameter(value, requires_grad=False)
                offset += (p.numel() + 63) // 64 * 64
    return copy.deepcopy(model, memo).requires_grad_(False)


def _check_input(x):
    if not isinstance(x, PackedSpikes):
        raise TypeError("expected a PackedSpikes sequence")
    if x.requires_grad:
        raise ValueError("detach differentiable spikes explicitly for inference")
    if len(x.shape) != 5 or min(x.shape) < 1:
        raise ValueError("expected nonempty [T,N,C,H,W]")


class PackedInference:
    """Prepare a frozen FP32 snapshot for repeated packed CUDA inference.

    Construct after loading weights and calling eval(). The model copy owns
    the addresses captured by CUDA. Rebuild after changing the source weights,
    shape, device, stream or normalization policy. Do not modify runner.model.
    Each invocation starts at rest. Only one calling stream is supported per
    instance. Graph submissions from threads sharing that stream are serialized
    without a GPU synchronization. By default the returned logits own storage.
    Supply out= to reuse caller-owned contiguous [N, classes] storage.

    tune_add=True profiles eligible two- and three-stream SEW-ADD layers
    before graph capture. Optional guard_samples are matching packed batches.
    Profile each one and reject regressions on high-overlap inputs. Only an ordered
    kernel with bitwise-identical currents and >3% lower mean of median timings
    can replace automatic dispatch. Explicit backends and existing plans
    take priority. Inspect add_profile for the per-layer measurements.
    This is a latency heuristic, not an energy guarantee.

    compact=True packs large convolution filters into one independent FP32
    allocation. With fuse=True and a current extension it also fuses both
    projection normalizations and the numeric shortcut sum into firing.
    Set compact=False to retain the original per-parameter allocation and
    separate projection evaluation for comparison.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, model, example, *, graph=True, fuse=True, compact=True, tune_add=False,
                 guard_samples=()):
        if not isinstance(model, PackedResNet):
            raise TypeError("expected PackedResNet")
        if any(m.training for m in model.modules()):
            raise ValueError("call eval() on the complete network before preparing inference")
        _check_input(example)
        guards = tuple(guard_samples)
        if guards and not tune_add:
            raise ValueError('guard_samples require tune_add=True')
        for sample in guards:
            _check_input(sample)
            if sample.shape != example.shape or sample.device != example.device:
                raise ValueError('guard_samples must match example shape and device')
        if example.shape[2] != model.in_channels:
            raise ValueError("input channels do not match the network")
        if any(type(v) is not bool for v in (graph, fuse, compact, tune_add)):
            raise TypeError("graph, fuse, compact and tune_add must be booleans")
        self.device = example.device
        if self.device.type != "cuda" or any(
                t.device != self.device or t.is_floating_point() and t.dtype != torch.float32
                for t in (*model.parameters(), *model.buffers())):
            raise ValueError("expected FP32 network and spikes on one CUDA device")
        if any(isinstance(m, nn.BatchNorm2d) and
               (m.running_mean is None or m.running_var is None) for m in model.modules()):
            raise ValueError("inference needs fixed BatchNorm running statistics")
        if any(getattr(m, "backend", None) == "reference" for m in model.modules()):
            raise ValueError("use the native CUDA network backend")
        ext = cuda_extension()
        if ext is None or (fuse and not hasattr(ext, "packed_eval_cuda")):
            raise RuntimeError("build the updated packed CUDA extension")
        self.shape = example.shape
        self.output_shape = (example.shape[1], model.fc.out_features)
        self.fused = fuse
        self.compact = compact
        self.fused_projection = (fuse and compact and model.sew is None and len(model.layers) > 1
                                 and hasattr(ext, "packed_eval_projection_cuda"))
        self._graph = None
        with torch.cuda.device(self.device), torch.autocast("cuda", enabled=False):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("prepare PackedInference outside CUDA capture")
            self._stream = torch.cuda.current_stream()
            self.model = _snapshot(model, compact)
            if self.model._plans or self.model.memory_efficient == "auto":
                apply_schedule(self.model, example)
            self.add_profile = {}
            key = (example.shape, str(example.device), _precision())
            if (tune_add and self.model.sew == "ADD" and self.model.add_backend == "auto"
                    and key not in self.model._plans):
                counts = torch.tensor([bin(i).count("1") for i in range(256)],
                                      device=self.device, dtype=torch.uint8)
                self.add_profile = _profile_examples(self.model, example, guards, counts,
                                                     "ordered", verify=True)
                for name, row in self.add_profile.items():
                    if row["use_alternative"]:
                        self.model.get_submodule(name).add_backend = "ordered"
            # Fix the shape-specific ADD dispatch before tracing the snapshot.
            self.model._plans.clear()
            self.model.memory_efficient = False
            if fuse:
                _fuse(self.model, self.fused_projection)
            self.model.eval()
            if graph:
                self._capture(example)

    def _capture(self, example):
        self._replay_lock = Lock()
        self._input = PackedSpikes._owned(example._data.clone(), self.shape)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self._stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                self.model(self._input)
        self._stream.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self._logits = self.model(self._input)
        self._stream.wait_stream(side)
        self._graph = graph

    @property
    def captured(self):
        return self._graph is not None

    @torch.no_grad()
    def __call__(self, x, *, out=None):
        _check_input(x)
        if x.device != self.device or x.shape != self.shape:
            raise ValueError("input must match the prepared device and shape")
        if torch.cuda.current_stream(self.device) != self._stream:
            raise RuntimeError("run on the preparation stream or prepare another instance")
        if out is not None and (not isinstance(out, torch.Tensor) or out.requires_grad or
                                out.device != self.device or out.dtype != torch.float32 or
                                tuple(out.shape) != self.output_shape or not out.is_contiguous()):
            raise ValueError("out must be a detached contiguous FP32 [N,classes] tensor on the same GPU")
        if self._graph is None:
            with torch.autocast("cuda", enabled=False):
                logits = self.model(x)
            return logits if out is None else out.copy_(logits)
        # Two Python threads can share the same default CUDA stream. Keep
        # all three submissions together so neither static buffer is reused
        # until its consumer has been queued on that stream.
        with self._replay_lock:
            self._input._data.copy_(x._data)
            self._graph.replay()
            return self._logits.clone() if out is None else out.copy_(self._logits)
