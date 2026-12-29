# SPDX-License-Identifier: Apache-2.0
"""CUDA leaf operations used by Dynamo / AOTAutograd.

Differentiation lives in the public layers' autograd.Functions, including the
surrogate edge paired with each uint8 payload. The raw ops are implementation
details. Meta implementations must match real strides as well as shapes.
"""
import torch

from ._backend import _load_extension


def _bind(name, schema, meta, *, native=None, random=False):
    if _lib is None:
        return
    method = native or name

    def dispatch(*args):
        extension = _load_extension()
        if extension is None:
            raise RuntimeError("compiled packed CUDA ops require the snngrow_backend extension")
        result = getattr(extension, method)(*args)
        return tuple(result) if isinstance(result, list) else result

    tags = (torch.Tag.nondeterministic_seeded,) if random else ()
    _lib.define(name + schema, tags=tags)
    _lib.impl(name, dispatch, "CUDA")
    _lib.impl(name, meta, "Meta")


_lib = torch.library.Library("snngrow", "FRAGMENT") if hasattr(torch, "compiler") else None


def _bits(x):
    return x.new_empty(((x.numel() + 7) // 8,), dtype=torch.uint8)


def _conv(data, w, shape, stride, padding, dilation, groups):
    spatial = [(n + 2*p - d*(k - 1) - 1) // s + 1 for n, p, d, k, s in
               zip(shape[2:], padding, dilation, w.shape[2:], stride)]
    return w.new_empty((shape[0], w.size(0), *spatial), dtype=torch.float32)


def _pointwise(g, w, groups=1):
    n, _, h, width = g.shape
    channels = w.size(1) * groups
    if n and g.is_contiguous(memory_format=torch.channels_last):
        return w.new_empty((n, h, width, channels)).permute(0, 3, 1, 2)
    return w.new_empty((n, channels, h, width))


def _temporal(x, state, w, scale, offset, decay, threshold, reset, save, slope):
    return (_bits(x), x.new_empty(x.shape[1:]), x.new_empty(x.shape if save else (0,)),
            x.new_empty(x.shape if slope else (0,)))


def _bptt(u, slope, w, scale, x, ds, dv, decay, threshold, reset, alpha, detach,
          need_x, need_initial, need_w, need_scale, need_offset):
    return (u.new_empty(u.shape if need_x else (0,)),
            u.new_empty(u.shape[1:] if need_initial else (0,)),
            u.new_empty(() if need_w else (0,)),
            u.new_empty((u.size(2) if need_scale else 0,)),
            u.new_empty((u.size(2) if need_offset else 0,)))


_bind("pack_cuda", "(Tensor x) -> Tensor", _bits)
_bind("packed_counted_cuda",
      "(Tensor[] data, Tensor w, int[] shape, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor",
      _conv)
_bind("packed_ordered_cuda",
      "(Tensor[] data, Tensor w, int[] shape, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor",
      _conv)
_bind("packed_terms_cuda",
      "(Tensor[] data, Tensor w, int[] shape, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor",
      _conv)
_bind("packed_terms_dw_cuda",
      "(Tensor[] data, Tensor grad, int[] shape, int[] kernel, int[] stride, int[] padding, "
      "int[] dilation, int groups) -> Tensor",
      lambda data, g, shape, kernel, s, p, d, groups: g.new_empty((g.size(1), shape[1] // groups, *kernel)))
_bind("packed_skip_cuda", "(Tensor current, Tensor data) -> Tensor",
      lambda current, data: current.new_empty(current.shape))
def _adaptive_pool(data, shape, size, maximum, fp64):
    if maximum:
        return data.new_empty(((shape[0] * size[0] * size[1] + 7) // 8,))
    return data.new_empty((shape[0], *size), dtype=torch.float64 if fp64 else torch.float32)


_bind("packed_adaptive_pool2d_cuda",
      "(Tensor data, int[] shape, int[] size, bool maximum, bool fp64) -> Tensor",
      _adaptive_pool)
_bind("packed_adaptive_pool2d_dx_cuda",
      "(Tensor? data, Tensor grad, int[] shape, int[] size) -> Tensor",
      lambda data, grad, shape, size: grad.new_empty(shape))
_bind("packed_logic_cuda", "(Tensor[] data, int n, int mode) -> Tensor",
      lambda data, n, mode: data[0].new_empty(((n + 7) // 8,)))
_bind("packed_logic_dx_cuda",
      "(Tensor[] data, Tensor grad, int mode, int[] needed) -> Tensor",
      lambda data, grad, mode, needed: grad.new_empty((len(needed), grad.numel())))
_bind("rate_frame_cuda", "(Tensor images, Tensor random, Tensor(a!) data, int bit_offset) -> ()",
      lambda images, random, data, bit_offset: None)
_bind("latency_pack_cuda", "(Tensor images, int steps) -> Tensor",
      lambda images, steps: images.new_empty(((steps * images.numel() + 7) // 8,), dtype=torch.uint8))
_bind("repeat_pack_cuda", "(Tensor data, int count, int steps) -> Tensor",
      lambda data, count, steps: data.new_empty(((steps * count + 7) // 8,)))


_bind("packed_eval_cuda",
      "(Tensor current, Tensor? mean, Tensor? invstd, Tensor scale, Tensor offset, "
      "Tensor? w, Tensor? skip, bool decay_input, float threshold, float? reset) -> Tensor",
      lambda x, mean, invstd, scale, offset, w, skip, decay, threshold, reset: _bits(x))
_bind("packed_eval_projection_cuda",
      "(Tensor current, Tensor mean, Tensor invstd, Tensor gamma, Tensor beta, Tensor? w, "
      "Tensor shortcut, Tensor skip_mean, Tensor skip_invstd, Tensor skip_gamma, Tensor skip_beta, "
      "bool decay_input, float threshold, float? reset) -> Tensor",
      lambda current, *args: _bits(current))


_bind("replay_normalized_cuda",
      "(Tensor current, Tensor? state, Tensor? w, Tensor? ds, Tensor? dv, bool decay, "
      "float threshold, float? reset, float alpha, bool detach, Tensor? identity) "
      "-> (Tensor, Tensor, Tensor)",
      lambda x, state, w, *args: (x.new_empty(x.shape),
                                 x.new_empty(x.shape[1:] if state is not None else (0,)),
                                 x.new_empty(() if w is not None else (0,))))
_bind("replay_backward_cuda",
      "(Tensor current, Tensor? state, Tensor? w, Tensor scale, Tensor offset, Tensor? ds, "
      "Tensor? dv, bool decay, float threshold, float? reset, float alpha, bool detach) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor)",
      lambda x, state, w, a, b, ds, dv, decay, threshold, reset, alpha, detach:
      (x.new_empty(x.shape), x.new_empty(x.shape[1:] if state is not None else (0,)),
       x.new_empty(() if w is not None else (0,)), x.new_empty(a.shape), x.new_empty(b.shape)))
_bind("packed_bn_coefficients_cuda",
      "(Tensor mean, Tensor var, Tensor? gamma, Tensor? beta, Tensor(a!) running_mean, "
      "Tensor(b!) running_var, Tensor(c!) batches, int count, float eps, float? momentum) -> Tensor",
      lambda mean, var, gamma, beta, rm, rv, batches, count, eps, momentum:
      mean.new_empty((3, mean.numel())))
_bind("packed_bn_grad_cuda",
      "(Tensor dy, Tensor current, Tensor scale, Tensor mean, Tensor invstd, Tensor dscale, "
      "Tensor doffset, bool training) -> (Tensor, Tensor)",
      lambda dy, x, a, mean, invstd, da, db, training: (dy.new_empty(dy.shape), a.new_empty(a.shape)))
_bind("threshold_pack_cuda", "(Tensor x) -> Tensor", _bits)
_bind("unpack_cuda", "(Tensor data, int n) -> Tensor",
      lambda data, n: data.new_empty((n,), dtype=torch.bool))
_bind("packed_scale_cuda", "(Tensor data, float value, int[] shape, bool fp64) -> Tensor",
      lambda data, value, shape, fp64: data.new_empty(shape, dtype=torch.float64 if fp64 else torch.float32))
_bind("packed_mul_cuda", "(Tensor data, Tensor value, int[] shape, bool reduce) -> Tensor",
      lambda data, v, shape, reduce: v.new_empty(() if reduce else torch.broadcast_shapes(shape, v.shape)))
for _variant in ("", "_amp"):
    _bind("packed_linear" + _variant + "_cuda", "(Tensor data, Tensor w, int rows) -> Tensor",
          lambda data, w, rows: w.new_empty((rows, w.size(0)), dtype=torch.float32))
    _bind("packed_conv2d" + _variant + "_cuda",
          "(Tensor data, Tensor w, int[] shape, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor",
          _conv)
_bind("packed_linear_dw_cuda", "(Tensor data, Tensor grad, int k) -> Tensor",
      lambda data, g, k: g.new_empty((g.size(1), k)))
_bind("packed_linear_dx_cuda", "(Tensor grad, Tensor w) -> Tensor",
      lambda g, w: w.new_empty((g.size(0), w.size(1))))
_bind("packed_conv2d_dw_cuda",
      "(Tensor data, Tensor grad, int[] shape, int[] kernel, int[] stride, int[] padding, "
      "int[] dilation, int groups) -> Tensor",
      lambda data, g, shape, kernel, s, p, d, groups: g.new_empty((g.size(1), shape[1] // groups, *kernel)))
_bind("pointwise_dx_cuda", "(Tensor grad, Tensor w) -> Tensor", _pointwise)
_bind("pointwise_stride2_dx_cuda", "(Tensor grad, Tensor w) -> Tensor",
      lambda g, w: g.new_empty((g.size(0), w.size(1), 2*g.size(2), 2*g.size(3))))
_bind("pointwise_4x4_dx_cuda", "(Tensor grad, Tensor w) -> Tensor",
      lambda g, w: g.new_empty((g.size(0), 256, 8, 8)))
_bind("grouped_pointwise_dx_cuda", "(Tensor grad, Tensor w, int groups) -> Tensor", _pointwise)
_bind("temporal_forward",
      "(Tensor current, Tensor? state, Tensor? w, Tensor? scale, Tensor? offset, "
      "bool decay_input, float threshold, float? reset, bool save_voltage, bool save_slope) "
      "-> (Tensor, Tensor, Tensor, Tensor)", _temporal, native="temporal_forward_cuda")
_bind("temporal_backward",
      "(Tensor voltage, Tensor? slope, Tensor? w, Tensor? scale, Tensor? current, Tensor? ds, "
      "Tensor? dv, bool decay_input, float threshold, float? reset, float alpha, bool detach_reset, "
      "bool need_x, bool need_state, bool need_w, bool need_scale, bool need_offset) "
      "-> (Tensor, Tensor, Tensor, Tensor, Tensor)", _bptt, native="temporal_backward_cuda")


def _block(data, weight, bias, mean, var, gamma, beta, state, w, shape, groups, eps,
           decay, threshold, reset):
    steps, batch, _, height, width = shape
    final = weight.new_empty((batch, weight.size(0), height, width))
    return data.new_empty((steps * final.numel() // 8,)), final


_bind("packed_block_cuda",
      "(Tensor data, Tensor weight, Tensor? bias, Tensor mean, Tensor variance, Tensor? gamma, "
      "Tensor? beta, Tensor? state, Tensor? w, int[] shape, int groups, float eps, bool decay, "
      "float threshold, float? reset) -> (Tensor, Tensor)", _block)
_bind("residual_add_cuda", "(Tensor a, Tensor b, int n) -> Tensor",
      lambda a, b, n: a.new_empty((n,), dtype=torch.float32))
_bind("edge_gate_cuda",
      "(Tensor a, Tensor b, int n, int period, int mode, float scale, bool numeric) -> Tensor",
      lambda a, b, n, period, mode, scale, numeric:
      a.new_empty((n,), dtype=torch.float32) if numeric else a.new_empty(a.shape))
_bind("edge_gate_backward_cuda",
      "(Tensor? a, Tensor? b, Tensor grad, int period, int mode, float scale) -> (Tensor, Tensor)",
      lambda a, b, g, period, mode, scale:
      (g.new_empty(g.shape if b is not None else (0,)), g.new_empty(g.shape if a is not None else (0,))))
_bind("dropout_mask_cuda", "(Tensor a, int n, float p) -> Tensor",
      lambda a, n, p: a.new_empty(a.shape), random=True)
_bind("dropout_fused_cuda",
      "(Tensor a, int n, float p, bool numeric, bool save) -> (Tensor, Tensor)",
      lambda a, n, p, numeric, save:
      (a.new_empty((n,), dtype=torch.float32) if numeric else a.new_empty(a.shape),
       a.new_empty(a.shape if save else (0,))), random=True)


def _max_pool(data, shape, kernel, stride, padding):
    n, c, h, w = shape
    oh = (h + 2 * padding[0] - kernel[0]) // stride[0] + 1
    ow = (w + 2 * padding[1] - kernel[1]) // stride[1] + 1
    # Pack all planes as one stream. There is no inter-plane byte padding.
    return data.new_empty(((n * c * oh * ow + 7) // 8,))


_bind("packed_max_pool2d_cuda",
      "(Tensor data, int[] shape, int[] kernel, int[] stride, int[] padding) -> Tensor",
      _max_pool)
_bind("packed_max_pool2d_dx_cuda",
      "(Tensor data, Tensor grad, int[] shape, int[] kernel, int[] stride, int[] padding) -> Tensor",
      lambda data, grad, shape, kernel, stride, padding: grad.new_empty(shape))
_bind("packed_spatial_count_cuda", "(Tensor data, int planes, int pixels) -> Tensor",
      lambda data, planes, pixels: data.new_empty((planes,), dtype=torch.int64))
_bind("temporal_skip_forward_cuda",
      "(Tensor x, Tensor? state, Tensor? w, Tensor scale, Tensor offset, bool decay, "
      "float threshold, float? reset, bool save, bool slope, Tensor identity) "
      "-> (Tensor, Tensor, Tensor, Tensor)",
      lambda x, state, w, a, b, decay, threshold, reset, save, slope, identity:
      _temporal(x, state, w, a, b, decay, threshold, reset, save, slope))
_bind("replay_skip_backward_cuda",
      "(Tensor x, Tensor? state, Tensor? w, Tensor scale, Tensor offset, Tensor? ds, "
      "Tensor? dv, bool decay, float threshold, float? reset, float alpha, bool detach, "
      "Tensor identity) -> (Tensor, Tensor, Tensor, Tensor, Tensor)",
      lambda x, state, w, a, b, ds, dv, decay, threshold, reset, alpha, detach, identity:
      (x.new_empty(x.shape), x.new_empty(x.shape[1:] if state is not None else (0,)),
       x.new_empty(() if w is not None else (0,)), x.new_empty(a.shape), x.new_empty(b.shape)))
