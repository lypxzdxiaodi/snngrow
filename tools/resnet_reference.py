# SPDX-License-Identifier: Apache-2.0
"""Independent dense equations and adapters for the published SJ model classes."""
import copy
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from snngrow.experimental.amp import _GateWeight, dense_gate_conv2d
from snngrow.experimental import FP32Readout, PackedPLIFCell


class Threshold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, grad):
        s = (ctx.saved_tensors[0] * 4).sigmoid()
        return grad * (1 - s) * s * 4


def _fire(x, cell, observer=None):
    # Match default hard reset, no detach, alpha=4, decay_input=True.
    v = torch.zeros_like(x[0])
    k = cell.w.sigmoid() if isinstance(cell, PackedPLIFCell) else None
    seq, levels = [], []
    for z in x.unbind():
        u = v + z if k is None else v + (z - v) * k
        level = u - cell.v_threshold
        s = Threshold.apply(level)
        if observer is not None:
            levels.append(level)
        v = u * (1 - s)
        seq.append(s)
    result = torch.stack(seq)
    if observer is not None:
        observer(cell, result, torch.stack(levels))
    return result


def _current(x, unit, *, direct=False):
    c = unit.conv
    frames = x.flatten(0, 1)
    if callable(direct):
        y = direct(frames, c)
    elif direct:
        # Match the contiguous C,R,S flattening of the OIHW filter. The GEMM
        # backend is still free to choose its floating-point reduction tree.
        cols = F.unfold(frames, c.kernel_size, padding=c.padding, stride=c.stride)
        spatial = tuple((n + 2 * p - k) // s + 1 for n, p, k, s in
                        zip(frames.shape[-2:], c.padding, c.kernel_size, c.stride))
        weights = c.weight.flatten(1)
        if direct == "bmm":
            # A broadcast matmul may flatten the frames into a single GEMM
            # when the weight needs gradients. Pin the frame dimension so
            # the independent dense oracle uses a batched reduction.
            y = torch.bmm(weights.expand(len(cols), -1, -1), cols)
        else:
            y = torch.matmul(weights, cols)
        y = y.unflatten(-1, spatial).contiguous()
    else:
        y = F.conv2d(frames, c.weight, None, c.stride, c.padding)
    return unit.bn(y).unflatten(0, x.shape[:2])


def torch_resnet(model, x, observer=None, *, direct=False, fire=_fire):
    """Dense PyTorch oracle with an optional unfold and matrix multiply convolution."""
    x = fire(_current(x, model.stem, direct=direct), model.stem.cell, observer)
    if not model.small_stem:
        x = F.max_pool2d(x.flatten(0, 1), 3, 2, 1).unflatten(0, x.shape[:2])
    for stage in range(1, len(model.layers) + 1):
        for block in getattr(model, f"layer{stage}"):
            y = fire(_current(x, block.first, direct=direct), block.first.cell, observer)
            y = _current(y, block.second, direct=direct)
            if block.downsample is not None:
                x = _current(x, block.downsample, direct=direct)
                if model.sew:
                    x = fire(x, block.downsample.cell, observer)
            if model.sew is None:
                x = fire(x + y, block.second.cell, observer)
            else:
                z = fire(y, block.second.cell, observer)
                if model.sew == "ADD":
                    x = x + z
                elif model.sew == "AND":
                    x = x * z
                elif model.sew == "IAND":
                    x = x * (1 - z)
                elif model.sew == "OR":
                    x = x + z - x * z
                else:
                    raise ValueError(model.sew)
    rates = x.mean((-2, -1))
    if isinstance(model.fc, FP32Readout):
        with torch.autocast(rates.device.type, enabled=False):
            return F.linear(rates.float(), model.fc.weight, model.fc.bias)
    return model.fc(rates)


def sj_key(key):
    """Map by full role, never by enumeration order or shape."""
    if key.startswith("stem."):
        key = key[5:]
        return key.replace("conv.", "conv1.").replace("bn.", "bn1.").replace("cell.", "sn1.")
    for part, num in (("first", "1"), ("second", "2")):
        for src, dst in (("conv", "conv"), ("bn", "bn"), ("cell", "sn")):
            key = key.replace(f".{part}.{src}.", f".{dst}{num}.")
    return (key.replace(".downsample.conv.", ".downsample.0.")
               .replace(".downsample.bn.", ".downsample.1.")
               .replace(".downsample.cell.", ".downsample_sn."))


def sj_model(model, backend):
    from spikingjelly.activation_based import neuron, functional, surrogate, layer
    from spikingjelly.activation_based.model import spiking_resnet, sew_resnet
    family = spiking_resnet if model.sew is None else sew_resnet
    if model.sew == "OR":
        raise ValueError("SJ 0.0.0.0.14 exposes ADD, AND and IAND")
    depth = {(2, 2, 2, 2): 18, (3, 4, 6, 3): 34}[model.layers]
    factory = getattr(family, ("sew" if model.sew else "spiking") + f"_resnet{depth}")
    options = {"cnf": model.sew} if model.sew else {}
    cell = model.stem.cell
    cls = neuron.ParametricLIFNode if isinstance(cell, PackedPLIFCell) else neuron.IFNode
    sj = factory(pretrained=False, num_classes=model.fc.out_features, spiking_neuron=cls,
                 surrogate_function=surrogate.Sigmoid(alpha=4.), v_threshold=cell.v_threshold, **options)
    if model.small_stem:
        sj.conv1 = layer.Conv2d(model.in_channels, 64, 3, padding=1, bias=False)
        sj.maxpool = nn.Identity()
    functional.set_step_mode(sj, "m")
    functional.set_backend(sj, backend, instance=neuron.BaseNode)
    if isinstance(model.fc, FP32Readout):
        # Preserve SJ's own multi-step layer implementation; change only its
        # autocast context. No alteration of the globally installed SJ class.
        class FloatClassifier(layer.Linear):
            def forward(self, x):
                with torch.autocast(x.device.type, enabled=False):
                    return super().forward(x.float())

        sj.fc = FloatClassifier(model.fc.in_features, model.fc.out_features, step_mode="m")
    sj.load_state_dict({sj_key(name): val for name, val in model.state_dict().items()}, strict=True)
    return sj.to(model.fc.weight.device).train(model.training)


def ordered_dense_conv2d(x, weight, stride, padding, streams=1, *, policy="ordered"):
    """Mirror packed CUDA autocast while keeping dense convolutions independent.

    Rounding a PyTorch leaf via .to(dtype).float() also rounds dWeight.
    Packed kernels instead return the FP32 sum of gated output derivatives.
    The convolution disables autocast locally. The classifier follows the
    model's readout policy and cross entropy keeps the outer AMP context.

    'matched' keeps the regular cuDNN layout and uses the packed precision
    policy. 'master' disables gate rounding and 'cast' also rounds dWeight.
    'single' and 'multi' apply ordered reductions only to the selected
    stream count. All policies use the same unmodified input counts.
    """
    if policy == "pad_row":
        # Same count arithmetic, no interleaving or split reductions. Keep
        # native stride-2 kernels and the caller's cuDNN flags throughout.
        use = (x.shape[-2:] in ((4, 4), (8, 8), (16, 16)) and weight.shape[-2:] == (3, 3)
               and stride in (1, (1, 1)))
        return dense_gate_conv2d(x, weight, stride=stride, padding=padding, pad_kernel_row=use)
    if policy not in ("ordered", "single", "multi", "matched", "probe16", "probe8_16", "cast", "master"):
        raise ValueError("unsupported dense convolution policy")
    if policy in ("matched", "probe16", "probe8_16"):
        # Localize reduction-order sensitivity without permuting any input.
        isolate = (policy in ("probe16", "probe8_16") and x.shape[-2:] == (16, 16)
                   or policy == "probe8_16" and x.shape[-2:] == (8, 8))
        if isolate and weight.shape[-2:] == (3, 3):
            with torch.backends.cudnn.flags(enabled=False, deterministic=True, allow_tf32=False):
                return dense_gate_conv2d(x, weight, stride=stride, padding=padding)
        return dense_gate_conv2d(x, weight, stride=stride, padding=padding)
    serial = (policy == "ordered" or (policy == "single" and streams == 1)
              or (policy == "multi" and streams > 1))

    def convolve(w):
        if serial:
            return _ordered_fp32(x, w, stride, padding, streams)
        return F.conv2d(x, w, stride=stride, padding=padding)

    if x.is_cuda and torch.is_autocast_enabled():
        if x.dtype != torch.float32 or weight.dtype != torch.float32:
            raise ValueError("expected FP32 inputs and master weights")
        dtype = (torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype")
                 else torch.get_autocast_gpu_dtype())
        with torch.autocast("cuda", enabled=False):
            if policy == "cast":
                weight = weight.to(dtype).float()
            elif policy != "master":
                weight = _GateWeight.apply(weight, dtype)
            return convolve(weight)
    return convolve(weight)


def _warp_split(x, weight, streams, stride, padding):
    """Channel-split cases in the small-spatial CIFAR packed ADD schedule.

    For a full-width CIFAR ResNet, a 16->8 or 8->4 transition with four
    or more terms, and the third input in the 8x8/4x4 stages, reduce
    partial sums across a warp. The other rows keep serial tap order.
    """
    n, c, h, w = x.shape
    co = weight.shape[0]
    if (streams <= 1 or w != h or w not in (4, 8, 16) or c % 32 or co % 4
            or stride not in ((1, 1), (2, 2)) or w // stride[1] > 8):
        return False
    if (weight.shape[-2:], padding) not in (((3, 3), (1, 1)), ((1, 1), (0, 0))):
        return False
    if stride == (2, 2):
        return w == 4 or streams != 3 or n < 32
    if weight.size(-1) == 1:
        return True
    if streams == 2 and n >= 32:
        return False
    return not (w == 8 and streams >= 4 and c >= 128 and n * co >= 1024)


def _split_current(x, weight, stride, padding, streams):
    """Independent dense matrix products followed by a binary reduction.

    Split contiguous C,R,S taps modulo 32. Each matrix product reduces one
    residue class in (tap, term) order. The addition tree then halves the
    lane dimension at offsets 16, 8, 4, 2, 1. Only dense input counts and
    weights are used. Autograd differentiates the entire expression.
    """
    n, _, h, w = x.shape
    co = weight.size(0)
    cols = F.unfold(x, weight.shape[-2:], padding=padding, stride=stride)
    _, k, area = cols.shape
    cols = cols.reshape(n, k // 32, 32, area).permute(2, 1, 0, 3)
    cols = cols.reshape(32, k // 32, n * area)
    gates = torch.stack(_unary(cols, streams), 2).flatten(1, 2)
    filters = weight.reshape(co, k // 32, 32).permute(2, 0, 1)
    # Some cuBLAS kernels split the reduction for narrow matrices. Use
    # explicit outer products there. Full-width CIFAR stages use BMM.
    filters = filters.repeat_interleave(streams, -1)
    if co < 64:
        partial = 0.
        for i in range(gates.size(1)):
            partial = partial + filters[:, :, i, None] * gates[:, None, i, :]
    else:
        partial = torch.bmm(filters, gates)
    for d in (16, 8, 4, 2, 1):
        partial = partial[:d] + partial[d:]
    return partial[0].reshape(co, n, h // stride[0], w // stride[1]).transpose(0, 1).contiguous()


def _unary(x, streams):
    # Unary decomposition [e.g., 2 -> (1, 1, 0)]. The differences
    # telescope to x, including their derivatives at the breakpoints.
    lanes = []
    for _ in range(streams - 1):
        carry = F.relu(x - 1)
        lanes.append(x - carry)
        x = carry
    lanes.append(x)
    return lanes


def _ordered_fp32(x, weight, stride, padding, streams):
    """FP32 dense oracle for the C, R, S, stream order of packed gating.

    Only for bias-free ungrouped convolutions on nonnegative integer spike
    counts in [0, streams] when streams > 1. Set streams=1 for counted
    (one multiplication per tap) or single-stream inputs. A width
    expansion maps streams to consecutive kernel taps. Small outputs
    with a split reduction instead use per-lane batched products. Single-stream
    3x3 stride-1 convolutions interleave zero columns to select a different
    cuDNN kernel without changing the mathematical sum.
    The chosen reduction tree is library and shape dependent. This is a
    reference mode, never a packed forward or a guaranteed algorithm ID.
    """
    if type(streams) is not int or streams < 1:
        raise ValueError("streams must be a positive integer")
    if x.ndim != 4 or weight.ndim != 4 or x.dtype != torch.float32 or weight.dtype != x.dtype:
        raise ValueError("expected FP32 NCHW and OIHW tensors")
    if streams == 1:
        if weight.shape[-2:] != (3, 3) or stride != (1, 1):
            return F.conv2d(x, weight, stride=stride, padding=padding)
        lanes = (x, torch.zeros_like(x))
        kernel = torch.stack((weight, torch.zeros_like(weight)), -1).flatten(-2)
    else:
        if _warp_split(x, weight, streams, stride, padding):
            return _split_current(x, weight, stride, padding, streams)
        lanes = _unary(x, streams)
        kernel = weight.repeat_interleave(streams, -1)
    # The SM86 / cuDNN 9.1 algorithm for two interleaved columns
    # changes tap order at the full CIFAR stage-2 tile. Zero columns
    # change the stride without changing any value or derivative.
    if (x.is_cuda and x.shape == (64, 128, 16, 16) and weight.shape == (128, 128, 3, 3)
            and stride == (1, 1) and padding == (1, 1) and len(lanes) == 2
            and torch.cuda.get_device_capability(x.device) == (8, 6)
            and torch.backends.cudnn.version() == 90100):
        lanes = (*lanes, torch.zeros_like(x))
        kernel = weight.repeat_interleave(len(lanes), -1)
    n = len(lanes)
    return F.conv2d(torch.stack(lanes, -1).flatten(-2), kernel,
                    stride=(stride[0], n * stride[1]), padding=(padding[0], n * padding[1]))


def _stream_counts(model):
    if not model.small_stem or model.sew not in (None, "ADD"):
        raise ValueError("expected a small-stem Spiking or SEW-ADD ResNet")
    if model.add_backend not in ("ordered", "fused", "auto", "counted"):
        raise ValueError("expected a fused convolution backend")
    counts = {"stem.conv": 1}
    n = 1
    for stage in range(1, len(model.layers) + 1):
        for index, block in enumerate(getattr(model, f"layer{stage}")):
            name = f"layer{stage}.{index}."
            counts[name + "first.conv"] = n
            counts[name + "second.conv"] = 1
            if block.downsample is not None:
                counts[name + "downsample.conv"] = n
                n = 1
            if model.sew == "ADD" and model.add_backend != "counted":
                n += 1
    return counts


def ordered_current(model, *, policy="ordered"):
    """Return a dense convolution callback for torch_resnet(direct=...)."""
    counts = {model.get_submodule(k): n for k, n in _stream_counts(model).items()}

    def conv(frames, c):
        return ordered_dense_conv2d(frames, c.weight, c.stride, c.padding, counts[c],
                                    policy=policy)

    return conv


class _OrderedSJConv(nn.Module):
    def __init__(self, source, streams):
        super().__init__()
        if (source.bias is not None or source.groups != 1 or source.dilation != (1, 1)
                or source.padding_mode != "zeros" or source.step_mode != "m"):
            raise ValueError("unsupported SJ multi-step convolution")
        self.policy = "ordered"
        self.weight = source.weight
        self.stride, self.padding, self.streams = source.stride, source.padding, streams

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError("expected multi-step input")
        y = ordered_dense_conv2d(x.flatten(0, 1), self.weight, self.stride, self.padding,
                                 self.streams, policy=self.policy)
        return y.unflatten(0, x.shape[:2])


@contextmanager
def sj_convolution_policy(model, policy):
    """Locally change only a diagnostic SJ model's dense convolutions."""
    before = {m: m.policy for m in model.modules() if isinstance(m, _OrderedSJConv)}
    if not before:
        raise ValueError("expected an ordered SJ model")
    try:
        for m in before:
            m.policy = policy
        yield
    finally:
        for m, previous in before.items():
            m.policy = previous


@contextmanager
def sj_fixed_decay(model):
    """Diagnostic SJ 0.0.0.0.14 adapter for FP32 CuPy PLIF neurons.

    Keep the SJ surrogate, charge equations and within-block reduction.
    Store one d(decay) per block and let torch reduce the partials in a
    second pass. No global compiler or SJ class mutation. Use only on the
    aligned FP32 neuron path, including under mixed-precision convolutions.
    """
    from spikingjelly.activation_based import neuron
    from spikingjelly.activation_based.auto_cuda.neuron_kernel import ParametricLIFNodeBPTTKernel

    class FixedDecayKernel(ParametricLIFNodeBPTTKernel):
        used = False

        @property
        def tail(self):
            # Refuse an unknown kernel rather than silently reporting its
            # stock atomic reduction as the fixed-order control.
            source = super().tail
            atomic = "atomicAdd(grad_decay, sdata[0]);"
            if source.count(atomic) != 1 or source.count("atomicAdd") != 1:
                raise RuntimeError("unrecognized SJ PLIF reduction")
            return source.replace(atomic, "grad_decay[blockIdx.x] = sdata[0];")

        def __call__(self, grid, block, py_dict, *args, **kwargs):
            out = py_dict["grad_decay"]
            if len(grid) != 1 or out.numel() != 1 or out.dtype != torch.float32:
                raise RuntimeError("expected one FP32 decay gradient and a 1-D grid")
            parts = out.new_empty(grid)
            # SJ may also prepare other tensors in-place in this dictionary.
            py_dict["grad_decay"] = parts
            try:
                super().__call__(grid, block, py_dict, *args, **kwargs)
                out.copy_(parts.sum())
                self.used = True
            finally:
                py_dict["grad_decay"] = out

    before = {}
    try:
        for cell in model.modules():
            if not isinstance(cell, neuron.ParametricLIFNode) or cell.backend != "cupy":
                continue
            before[cell] = cell.backward_kernel
            cell.backward_kernel = FixedDecayKernel(
                decay_input=cell.decay_input, surrogate_function=cell.surrogate_function.cuda_codes,
                hard_reset=cell.v_reset is not None, detach_reset=cell.detach_reset, dtype="float")
        if not before:
            raise ValueError("expected a CuPy PLIF model")
        yield
        if any(not isinstance(c.backward_kernel, FixedDecayKernel) or not c.backward_kernel.used
               for c in before):
            raise RuntimeError("fixed PLIF kernel did not execute for every neuron")
    finally:
        for cell, kernel in before.items():
            cell.backward_kernel = kernel


def ordered_sj_model(model, backend):
    """Independent SJ network with only its dense convolution layout changed."""
    sj = sj_model(model, backend)
    for key, count in _stream_counts(model).items():
        name = sj_key(key + ".weight").rsplit(".", 1)[0]
        parent, _, field = name.rpartition(".")
        setattr(sj.get_submodule(parent), field, _OrderedSJConv(sj.get_submodule(name), count))
    return sj.train(model.training)


def has_atgf(tensor):
    todo, seen = [tensor.grad_fn], set()
    while todo:
        node = todo.pop()
        if node is not None and node not in seen:
            if "ATGF" in type(node).__name__:
                return True
            seen.add(node)
            todo.extend(fn for fn, _ in node.next_functions)
    return False


def run(model, method, x):
    if method.startswith("sj_"):
        from spikingjelly.activation_based import functional
        functional.reset_net(model)
        return model(x)
    if method == "torch":
        return torch_resnet(model, x)
    return model(x, return_sequence=True)


def is_packed(method):
    return method != "torch" and not method.startswith("sj_")


def clone(method, base):
    if method.startswith("sj_"):
        return sj_model(base, method[3:])
    model = copy.deepcopy(base)
    if is_packed(method) and method != "scheduled":
        model.clear_schedule_()
        for module in model.modules():
            if hasattr(module, "memory_efficient"):
                module.memory_efficient = method.endswith("replay")
            if method.startswith("separate_") and hasattr(module, "add_backend"):
                module.add_backend = "separate"
    return model


def evaluate(model, method, x, dy, *, include_input=True):
    from snngrow.experimental import packed_sigmoid, PackedSpikes

    if include_input:
        voltage = (x.float() - .5).requires_grad_()
        data = (packed_sigmoid(voltage) if is_packed(method)
                else Threshold.apply(voltage))
    else:
        data = PackedSpikes.from_bool(x) if is_packed(method) else x.float()
    logits = run(model, method, data)
    if method == "sj_cupy" and not has_atgf(logits):
        raise AssertionError("SJ CuPy training kernel was bypassed")
    params = dict(model.named_parameters())
    if include_input:
        params["input"] = voltage
    grads = torch.autograd.grad(logits, tuple(params.values()), dy)
    return (logits.detach(), dict(zip(params, grads)), dict(model.named_buffers()))


def compare(ref, candidate, method, *, atol=3e-4, rtol=2e-3):
    y, gradients, buffers = ref
    actual, other, running = candidate
    torch.testing.assert_close(actual, y, atol=1e-6, rtol=1e-6)
    maximum = {"logits": (actual - y).abs().max().item()}
    for label, left, right in (("grad", gradients, other), ("running", buffers, running)):
        mapped = {sj_key(k) if method.startswith("sj_") else k: v for k, v in left.items()}
        if set(mapped) != set(right):
            raise AssertionError((set(mapped) - set(right), set(right) - set(mapped)))
        errors = []
        for name, a in mapped.items():
            b = right[name]
            torch.testing.assert_close(a, b, atol=atol if label == "grad" else 2e-5,
                                       rtol=rtol if label == "grad" else 2e-5,
                                       msg=lambda m: f"{method} {name}: {m}")
            errors.append((a - b).abs().max().float())
        maximum[label] = torch.stack(errors).max().item()
    maximum["parameters_and_input"] = len(gradients)
    return maximum
