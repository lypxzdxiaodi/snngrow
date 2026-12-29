# SPDX-License-Identifier: Apache-2.0
"""Multi-step Spiking and SEW ResNets with packed inter-layer spikes."""

import torch
from torch import nn

from .block import PackedConvBNNeuron
from .amp import FP32Readout
from .tensorcore import _ACTIVE, _CHANNEL_LINK
from .conv import PackedConv2d
from .edges import packed_residual
from .neurons import PackedIFCell, PackedPLIFCell
from .packed import PackedSpikes
from .pool import PackedMaxPool2d
from .reduce import PackedGlobalAvgPool2d, _readout
from .temporal import packed_temporal
from .terms import (_extend_projection, _projection_terms, _ProjectionTerms,
                    _tile_terms, sum_current)
from .schedule import (apply_schedule, calibrate, clear_schedule, restore_schedule,
                       validate_options)


def _positive(values):
    if any(type(x) is not int or x < 1 for x in values):
        raise ValueError("channels, layers, stride and class count must be positive integers")


def _mode(sew):
    if isinstance(sew, str):
        sew = sew.upper()
    if sew not in (None, "ADD", "AND", "IAND", "OR"):
        raise ValueError("sew must be None, 'ADD', 'AND', 'IAND' or 'OR'")
    return sew


def _sequence(x, channels):
    if not isinstance(x, PackedSpikes):
        x = PackedSpikes.from_bool(x)
    if len(x.shape) != 5 or min(x.shape) <= 0 or x.shape[2] != channels:
        raise ValueError(f"expected nonempty [T,N,C,H,W] with C={channels}")
    return x


def _cell(neuron, v_threshold, v_reset, detach_reset, alpha, backend,
          init_tau, decay_input, device, dtype):
    common = dict(v_threshold=v_threshold, v_reset=v_reset, detach_reset=detach_reset,
                  alpha=alpha, backend=backend)
    if isinstance(neuron, str) and neuron.lower() == "if":
        return PackedIFCell(**common)
    if isinstance(neuron, str) and neuron.lower() == "plif":
        return PackedPLIFCell(init_tau, decay_input, device=device, dtype=dtype, **common)
    raise ValueError("neuron must be 'if' or 'plif'")


def _normalize(current, bn):
    return bn(current.flatten(0, 1)).reshape_as(current)


class _ConvBN(nn.Module):
    """Numeric shortcut, or the main branch before a Spiking residual merge."""

    def __init__(self, conv, bn, cell=None):
        super().__init__()
        self.conv, self.bn, self.cell = conv, bn, cell

    def forward(self, x):
        return _normalize(self.conv(x), self.bn)


class _SumInput(PackedConvBNNeuron):
    """Consume an exact sum of packed terms through a shared bias-free filter."""

    def forward(self, x):
        if not isinstance(x, tuple):
            return super().forward(x)
        if self.bn_mode in ("torch", "stats"):
            return self._torch_bn(x)
        # Linearity applies up to BN. In particular the running statistics
        # must be updated once on the combined current, even during training.
        current, fused = sum_current(x, self.conv, self.add_backend)
        return self._finish(x, current, fused_terms=fused)


class _IdentityInput(PackedConvBNNeuron):
    def forward(self, x, identity):
        if identity.shape != x.shape or identity.device != x.device:
            raise ValueError("identity must match the residual branch")
        if self.bn_mode in ("torch", "stats"):
            return self._torch_bn(x, identity=identity)
        return self._finish(x, self.conv(x), identity=identity)


def _plain_projection(*modules):
    if any(getattr(nn.modules.module, key, None) for key in (
            "_global_forward_hooks", "_global_forward_pre_hooks",
            "_global_backward_hooks", "_global_backward_pre_hooks")):
        return False
    return not any(m._forward_pre_hooks or m._forward_hooks or m._backward_hooks
                   or getattr(m, "_backward_pre_hooks", None) or "forward" in vars(m)
                   for m in modules)


def _first_branch(first, second, x):
    stats = _ACTIVE.get()
    if (stats is None or not stats.native_channels or not torch.is_autocast_enabled()
            or type(first) is not _SumInput or type(second) is not _SumInput
            or type(first.conv) is not PackedConv2d or type(second.conv) is not PackedConv2d
            or first.bn_mode != "torch" or second.bn_mode != "torch"
            or first.conv.backend == "reference" or second.conv.backend == "reference"
            or first.cell.backend == "reference" or second.cell.backend == "reference"
            or not _plain_projection(first, second, first.conv, second.conv)):
        return first(x)
    # Only this IF producer may emit a private channel edge. In particular
    # hooks, nested models and calls to the same block after this one cannot
    # change the public representation of any other IF output.
    token = _CHANNEL_LINK.set((first, second.conv))
    try:
        return first(x)
    finally:
        _CHANNEL_LINK.reset(token)


class PackedBasicBlock(nn.Module):
    """Two bias-free 3x3 convolutions with a Spiking or SEW shortcut.

    Input is a packed or bool [T,N,C,H,W] sequence. SEW ADD returns a tuple
    representing the elementwise sum of its packed terms. It also accepts
    such a tuple as input. A projection collapses the shortcut to one term.
    All other modes return a single PackedSpikes instance.
    """

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, *, sew=None, neuron="if",
                 memory_efficient=True, backend="auto", add_backend="auto", v_threshold=1., v_reset=0.,
                 detach_reset=False, alpha=4., init_tau=2., decay_input=True,
                 device=None, dtype=None):
        super().__init__()
        _positive((in_channels, out_channels, stride))
        validate_options(memory_efficient, add_backend)
        self.sew = _mode(sew)
        self.in_channels, self.stride, self.backend = in_channels, stride, backend
        factory = dict(device=device, dtype=dtype)

        projection_needed = stride != 1 or in_channels != out_channels

        def branch(cin, k, step, *, numeric=False, projection=False):
            conv = PackedConv2d(cin, out_channels, k, stride=step, padding=k // 2,
                                bias=False, backend=backend, **factory)
            bn = nn.BatchNorm2d(out_channels, **factory)
            if numeric and projection:
                return _ConvBN(conv, bn)
            cell = _cell(neuron, v_threshold, v_reset, detach_reset, alpha, backend,
                         init_tau, decay_input, device, dtype)
            if numeric and projection_needed:
                return _ConvBN(conv, bn, cell)
            cls = _SumInput if self.sew == "ADD" else PackedConvBNNeuron
            if numeric:
                cls = _IdentityInput
            unit = cls(conv, bn, cell, memory_efficient=memory_efficient is not False)
            if self.sew == "ADD":
                unit.add_backend = add_backend
            return unit

        self.first = branch(in_channels, 3, stride)
        self.second = branch(out_channels, 3, 1, numeric=self.sew is None)
        self.downsample = None
        if projection_needed:
            self.downsample = branch(in_channels, 1, stride, numeric=self.sew is None,
                                     projection=True)

    def forward(self, x):
        if self.sew == "ADD" and isinstance(x, tuple):
            if not x or not all(isinstance(term, PackedSpikes) for term in x):
                raise TypeError("expected a nonempty tuple of packed ADD terms")
            first = _sequence(x[0], self.in_channels)
            if any(t.shape != first.shape or t.device != first.device for t in x[1:]):
                raise ValueError("packed ADD terms must match in shape and device")
            # Expose the original plain tuple to hooks, overrides and tracing.
            if (type(x) is tuple and type(self.first) is _SumInput
                    and type(self.downsample) is _SumInput and self.backend != "reference"
                    and self.first.add_backend != "separate" and self.downsample.add_backend != "separate"
                    and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
                    and _plain_projection(self.first, self.downsample)):
                x = _tile_terms(_projection_terms(x))
            elif (isinstance(x, _ProjectionTerms) and self.downsample is not None
                  and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())):
                # Stock inlined stages have already validated hooks and overrides.
                x = _tile_terms(x)
        else:
            x = _sequence(x, self.in_channels)
        if self.sew == "ADD" and not (hasattr(torch, "compiler") and torch.compiler.is_compiling()):
            hidden, _ = _first_branch(self.first, self.second, x)
        else:
            hidden, _ = self.first(x)
        if self.sew is None:
            if self.downsample is None:
                return self.second(hidden, x)[0]
            current = self.second(hidden) + self.downsample(x)
            return packed_temporal(current, self.second.cell)[0]

        out, _ = self.second(hidden)
        identity = x if self.downsample is None else self.downsample(x)[0]
        if self.sew == "ADD":
            terms = identity if isinstance(identity, tuple) else (identity,)
            return (*terms, out)
        return packed_residual(identity, out, self.sew, backend=self.backend)


def _can_chain(stages):
    # Only inline the stock Sequential loop when its private tuple subclass
    # cannot be observed or replaced by user code. Standalone blocks and
    # stages retain their per-term API.
    modules = []
    for layer in stages:
        if type(layer) is not nn.Sequential:
            return False
        modules.append(layer)
        for block in layer:
            if type(block) is not PackedBasicBlock or block.sew != "ADD" or block.backend == "reference":
                return False
            modules.append(block)
            for branch in (block.first, block.downsample):
                if branch is not None:
                    if type(branch) is not _SumInput or branch.add_backend == "separate":
                        return False
                    modules.append(branch)
    return _plain_projection(*modules)


class PackedResNet(nn.Module):
    """Classify packed or bool sequences shaped [T,N,C,H,W].

    Each forward starts the cells at rest. All stages after the first halve
    the spatial resolution at their first block. The ImageNet stem uses
    7x7 stride 2 and a 3x3 stride 2 max pool. small_stem=True uses a 3x3
    stride 1 convolution and omits pooling. Set sew to ADD, AND, IAND or OR
    for SEW residuals. IAND computes identity * (1 - branch).

    memory_efficient enables CUDA replay, including identity shortcuts and
    multi-term SEW ADD. "auto" uses a shape estimate before calibrate_().
    bn_mode="torch" uses nn.BatchNorm2d ordering for eager parity checks.
    bn_mode="stats" also retains native statistics and packed rounding
    selectors for eligible training blocks with activation recomputation.
    Numeric projection merges use ordinary autograd.
    fp32_readout=True disables AMP for the final linear classifier only.
    Choose the same policy when restoring a manually saved state_dict.
    Only currents, neuron state and readout are numeric in the forward path.
    """

    def __init__(self, layers=(2, 2, 2, 2), *, widths=(64, 128, 256, 512),
                 in_channels=3, num_classes=1000, sew=None, neuron="if",
                 small_stem=False, memory_efficient=True, backend="auto", add_backend="auto",
                 bn_mode="fused", fp32_readout=False,
                 v_threshold=1., v_reset=0., detach_reset=False, alpha=4.,
                 init_tau=2., decay_input=True, device=None, dtype=None):
        super().__init__()
        layers, widths = tuple(layers), tuple(widths)
        if not layers or len(layers) != len(widths):
            raise ValueError("layers and widths must be nonempty and have equal length")
        _positive((*layers, *widths, in_channels, num_classes))
        if dtype is not None and dtype not in (torch.float32, torch.float64):
            raise TypeError("expected float32 or float64 model parameters")
        self.layers, self.widths = layers, widths
        if bn_mode not in ("fused", "torch", "stats"):
            raise ValueError("bn_mode must be 'fused', 'torch' or 'stats'")
        self.bn_mode = bn_mode
        validate_options(memory_efficient, add_backend)
        self.add_backend = add_backend
        self._plans = {}
        self._active_schedule = None
        self.in_channels, self.sew = in_channels, _mode(sew)
        self.small_stem, self.memory_efficient = small_stem, memory_efficient
        factory = dict(device=device, dtype=dtype)
        cell_args = dict(neuron=neuron, v_threshold=v_threshold, v_reset=v_reset,
                         detach_reset=detach_reset, alpha=alpha, backend=backend,
                         init_tau=init_tau, decay_input=decay_input, **factory)
        k, stride = (3, 1) if small_stem else (7, 2)
        self.stem = PackedConvBNNeuron(
            PackedConv2d(in_channels, widths[0], k, stride=stride, padding=k // 2,
                         bias=False, backend=backend, **factory),
            nn.BatchNorm2d(widths[0], **factory), _cell(**cell_args),
            memory_efficient=memory_efficient is not False)
        self.maxpool = (nn.Identity() if small_stem else
                        PackedMaxPool2d(3, stride=2, padding=1, backend=backend))
        cin = widths[0]
        for stage, (depth, cout) in enumerate(zip(layers, widths), start=1):
            blocks = []
            for index in range(depth):
                step = 2 if stage > 1 and index == 0 else 1
                blocks.append(PackedBasicBlock(cin, cout, step, sew=self.sew,
                                               memory_efficient=memory_efficient,
                                               add_backend=add_backend, **cell_args))
                cin = cout
            self.add_module(f"layer{stage}", nn.Sequential(*blocks))
        self.avgpool = PackedGlobalAvgPool2d(keepdim=False, backend=backend)
        if not isinstance(fp32_readout, bool):
            raise TypeError("fp32_readout must be a bool")
        if fp32_readout and (dtype or torch.get_default_dtype()) != torch.float32:
            raise TypeError("fp32_readout needs FP32 parameters")
        self.fc = (FP32Readout if fp32_readout else nn.Linear)(cin, num_classes, **factory)
        for module in self.modules():
            if isinstance(module, PackedConvBNNeuron):
                module.bn_mode = bn_mode
            if isinstance(module, PackedConv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def fuse_if_bn_backward_(self, enabled=True):
        """Opt into the two-kernel IF/BN VJP for saved training activations.

        Applies to native training BatchNorm (bn_mode="torch" or "stats")
        on four-step CUDA FP32 IF sequences, batch <= 32, 16x16 or 32x32.
        Forward spikes are unchanged. Backward reduction order differs.
        Other layers keep their original path. Set before graph capture,
        and recalibrate after switching. The policy is outside state_dict.
        """
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        if (enabled != getattr(self, "fused_if_bn_backward", False)
                and (self._plans or self._active_schedule is not None)):
            self.clear_schedule_()
        self.fused_if_bn_backward = enabled
        for unit in self.modules():
            if isinstance(unit, PackedConvBNNeuron):
                unit.fused_if_bn_backward = enabled
        return self

    def calibrate_(self, sample, *, memory_budget_bytes=None, repeats=3, guard_samples=(),
                   numeric_policy="exact"):
        """Measure candidates on a private training copy. Synchronizes CUDA.

        For automatic SEW ADD, guard_samples may provide additional batches
        of the same shape to check firing decisions before changing kernels.
        Only sample is timed. The default 'exact' keeps the per-tap addition
        order for every input. 'guarded' also considers a counted reduction,
        which may change rounding on unseen samples.
        """
        return calibrate(self, sample, memory_budget_bytes, repeats, guard_samples=guard_samples,
                         numeric_policy=numeric_policy)

    def restore_schedule_(self, report):
        """Restore one validated device-, precision- and shape-specific plan."""
        return restore_schedule(self, report)

    def clear_schedule_(self):
        """Discard measured choices, preserving parameters and running statistics."""
        return clear_schedule(self)

    def forward(self, x, *, return_sequence=False):
        """Return mean logits [N,K], or [T,N,K] if return_sequence=True."""
        x = _sequence(x, self.in_channels)
        if self._plans or self.memory_efficient == "auto":
            apply_schedule(self, x)
        x, _ = self.stem(x)
        x = self.maxpool(x)
        stages = [getattr(self, f"layer{i}") for i in range(1, len(self.layers) + 1)]
        if (self.sew == "ADD" and torch.is_grad_enabled() and x._data.is_cuda
                and not (hasattr(torch, "compiler") and torch.compiler.is_compiling())
                and _can_chain(stages)):
            for layer in stages:
                for block in layer:
                    x = _extend_projection(x, block(x))
        else:
            for layer in stages:
                x = layer(x)
        terms = x if isinstance(x, tuple) else (x,)
        pooled = _readout(terms, self.avgpool)
        logits = self.fc(pooled.to(self.fc.weight.dtype))
        return logits if return_sequence else logits.mean(0)


def packed_spiking_resnet18(*, layers=(2, 2, 2, 2), **kwargs):
    """Spiking ResNet-18, with the spike after the residual sum."""
    return PackedResNet(layers, sew=None, **kwargs)


def packed_spiking_resnet34(*, layers=(3, 4, 6, 3), **kwargs):
    """Spiking ResNet-34, with the spike after the residual sum."""
    return PackedResNet(layers, sew=None, **kwargs)


def packed_sew_resnet18(*, cnf="ADD", layers=(2, 2, 2, 2), **kwargs):
    """SEW ResNet-18 with packed ADD terms or boolean AND, IAND or OR."""
    return PackedResNet(layers, sew=cnf, **kwargs)


def packed_sew_resnet34(*, cnf="ADD", layers=(3, 4, 6, 3), **kwargs):
    """SEW ResNet-34 with packed ADD terms or boolean AND, IAND or OR."""
    return PackedResNet(layers, sew=cnf, **kwargs)
