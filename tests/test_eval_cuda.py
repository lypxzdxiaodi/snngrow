# SPDX-License-Identifier: Apache-2.0
"""Compare payload-only firing against temporal CUDA and actual BatchNorm eval.

Run this file directly to fingerprint BN rounding on the installed GPU stack.
"""
import json

import pytest
import torch
from torch.nn import functional as F


def _fingerprint(use_cudnn):
    # Check arithmetic separately from spikes: a one-ulp mismatch is very
    # rarely visible at one fixed threshold. Double intermediates here give
    # reference values for a single round-to-nearest fused multiply-add.
    rng = torch.Generator(device="cuda").manual_seed(709)
    x = torch.randn(16, 32, 16, 16, generator=rng, device="cuda")
    mean, gamma, beta = torch.randn(3, 32, generator=rng, device="cuda")
    var = torch.rand(32, generator=rng, device="cuda") + .01
    eps = 1e-5
    with torch.backends.cudnn.flags(enabled=use_cudnn):
        y = F.batch_norm(x, mean, var, gamma, beta, False, 0., eps)

    def fma(a, b, c):
        return (a.double() * b.double() + c.double()).float()

    m, g, b = (v[:, None, None] for v in (mean, gamma, beta))
    diff = x - m
    errors = {}
    for name, inverse in {
        "rsqrt": torch.rsqrt(var + eps),
        "inv_sqrt": torch.sqrt(var + eps).reciprocal(),
        "double_rsqrt": torch.rsqrt(var.double() + eps).float(),
        "rounded_var_double_rsqrt": torch.rsqrt((var + eps).double()).float(),
    }.items():
        r = inverse[:, None, None]
        a = r * g
        candidates = {
            "norm_gamma_fma": fma(diff * r, g, b),
            "gamma_norm_fma": fma(diff * g, r, b),
            "combined_fma": fma(diff, a, b),
            "norm_gamma": diff * r * g + b,
            "gamma_norm": diff * g * r + b,
            "combined": diff * a + b,
            "folded": x * a + (b - m * a),
            "folded_fma": fma(x, a, b - m * a),
            "folded_two_fma": fma(x, a, fma(-m, a, b)),
        }
        for order, output in candidates.items():
            errors[f"{name}/{order}"] = int(torch.count_nonzero(output != y))
    return dict(elements=x.numel(), best=sorted(errors.items(), key=lambda item: item[1])[:5])


@pytest.fixture(scope="module")
def ext():
    from snngrow.experimental._backend import cuda_extension

    if not torch.cuda.is_available() or not hasattr(cuda_extension(), "packed_eval_cuda"):
        pytest.skip("packed inference CUDA extension unavailable")
    return cuda_extension()


@pytest.mark.parametrize("shape,decay,reset", [
    ((4, 2, 8, 8, 8), None, 0.),
    ((8, 2, 5, 5, 8), True, None),
    ((4, 1, 7, 1, 8), False, .15),
    ((5, 3, 4, 3, 6), False, 0.),
    ((9, 1, 1, 1, 1), True, -.25),
    ((8, 1, 1, 1, 3), None, None),
    ((7, 1, 3, 3, 5), False, None),
    ((8, 2, 17, 5, 7), True, .2),
])
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("skip", [False, True])
def test_payload_matches_temporal(ext, shape, decay, reset, centered, skip):
    rng = torch.Generator(device="cuda").manual_seed(138)

    def rand(*size):
        return torch.randn(*size, 2, generator=rng, device="cuda")[..., 1]

    x = rand(*shape)
    mean, gamma, beta = rand(3, shape[2])
    var = rand(shape[2]).square() + .05
    invstd = torch.rsqrt(var + 1e-5)
    w = None if decay is None else x.new_tensor(-.43)
    skip_bits = None
    if skip:
        data = ext.pack_cuda(rand(*shape) > 0.)
        skip_bits = torch.stack((data, data), 1)[:, 0]
    if centered:
        a, b = gamma, beta
        z = F.batch_norm(x.flatten(0, 1).contiguous(), mean, var, gamma, beta,
                         False, 0., 1e-5).reshape_as(x)
        ref_scale, ref_offset = None, None
    else:
        a = invstd * gamma
        b = beta - a * mean
        mean = invstd = None
        z, ref_scale, ref_offset = x, a, b
    actual = ext.packed_eval_cuda(x, mean, invstd, a, b, w, skip_bits, bool(decay), .375, reset)
    args = (z, None, w, ref_scale, ref_offset, bool(decay), .375, reset, False, False)
    if skip:
        expected = ext.temporal_skip_forward_cuda(*args, skip_bits)[0]
    else:
        expected = ext.temporal_forward_cuda(*args)[0]
    assert actual.dtype == torch.uint8 and actual.shape == ((x.numel() + 7) // 8,)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("use_cudnn", [False, True])
def test_real_bn_rounding_at_cancellation(ext, use_cudnn):
    """Force the final FMA residual itself to decide the spike at zero."""
    if use_cudnn and not torch.backends.cudnn.is_available():
        pytest.skip("cuDNN unavailable")
    gen = torch.Generator(device="cuda").manual_seed(709)
    sample, mean, gamma = torch.randn(3, 128, device="cuda", generator=gen)
    var = torch.rand(128, device="cuda", generator=gen) + .01
    invstd = torch.rsqrt(var + 1e-5)
    beta = -((sample - mean) * gamma * invstd)
    x = sample.view(1, 128, 1, 1).expand(2, 128, 8, 8).contiguous()
    with torch.backends.cudnn.flags(enabled=use_cudnn):
        actual_bn = F.batch_norm(x, mean, var, gamma, beta, False, 0., 1e-5)
    assert (actual_bn < 0.).any() and (actual_bn > 0.).any()
    output = ext.packed_eval_cuda(x.unsqueeze(0), mean, invstd, gamma, beta,
                                  None, None, False, 0., 0.)
    torch.testing.assert_close(output, ext.pack_cuda(actual_bn >= 0.))
    # In folded mode both arithmetic operations round separately. Exact
    # equality at the threshold must fire, even when a fused FMA would not.
    b = -(sample * gamma)
    folded = ext.packed_eval_cuda(x.unsqueeze(0), None, None, gamma, b, None, None,
                                  False, 0., 0.)
    assert torch.all(folded == 255)


def test_eval_nondefault_stream_device_guard(ext):
    device = torch.device("cuda", 1 if torch.cuda.device_count() > 1 else 0)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        x = torch.arange(4 * 2048, device=device, dtype=torch.float32).reshape(4, 2, 4, 16, 16)
        x = x.remainder(11) / 8
        scale = torch.arange(1, 5, device=device, dtype=torch.float32)
        bias = scale * -.5
        identity = ext.pack_cuda(x < .1)
        with torch.cuda.device(0):
            got = ext.packed_eval_cuda(x, None, None, scale, bias, None, identity, False, 1., 0.)
            assert torch.cuda.current_device() == 0
        expected = ext.temporal_skip_forward_cuda(
            x, None, None, scale, bias, False, 1., 0., False, False, identity)[0]
    stream.synchronize()
    torch.testing.assert_close(got, expected)


def test_eval_empty_and_invalid_inputs(ext):
    x = torch.zeros(3, 2, 4, 5, 7, device="cuda")
    s = x.new_ones(4)

    def run(value=x, mean=None, invstd=None, scale=s, w=None, skip=None, threshold=1., reset=0.):
        return ext.packed_eval_cuda(value, mean, invstd, scale, s, w, skip, False, threshold, reset)

    assert run(x[:, :0]).numel() == 0
    for invalid in [dict(value=x[0]), dict(value=x.double()), dict(value=x.cpu()),
                    dict(value=x[:0]), dict(mean=s), dict(invstd=s), dict(scale=s[:3]),
                    dict(mean=s, invstd=s.cpu()), dict(w=s[:1]), dict(skip=x.flatten()),
                    dict(skip=x.new_zeros(1, dtype=torch.uint8)),
                    dict(threshold=float("inf")), dict(reset=float("nan"))]:
        with pytest.raises(RuntimeError):
            run(**invalid)


@pytest.mark.parametrize("shape,decay,reset", [
    ((4, 2, 8, 8, 8), None, 0.),
    ((8, 1, 3, 5, 8), True, None),
    ((3, 1, 7, 3, 3), False, -.25),
    ((6, 1, 1, 1, 1), None, None),
])
def test_projection_matches_two_batch_norms_and_temporal(ext, shape, decay, reset):
    if not hasattr(ext, "packed_eval_projection_cuda"):
        pytest.skip("projection kernel unavailable")
    gen = torch.Generator(device="cuda").manual_seed(719)

    def rand(*dims):
        return torch.randn(*dims, 2, device="cuda", generator=gen)[..., 1]

    def branch():
        x = rand(*shape)
        mean, var, gamma, beta = rand(4, shape[2])
        var = var.square() + .03
        y = F.batch_norm(x.flatten(0, 1).contiguous(), mean, var, gamma, beta,
                         False, 0., 1e-5).reshape_as(x)
        return (x, mean, torch.rsqrt(var + 1e-5), gamma, beta), y

    main, y = branch()
    skip, z = branch()
    w = None if decay is None else y.new_tensor(-.53)
    actual = ext.packed_eval_projection_cuda(*main, w, *skip, bool(decay), .25, reset)
    expected = ext.temporal_forward_cuda(y + z, None, w, None, None, bool(decay),
                                         .25, reset, False, False)[0]
    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)


def test_projection_rounds_both_branches_before_adding(ext):
    if not hasattr(ext, "packed_eval_projection_cuda"):
        pytest.skip("projection kernel unavailable")
    gen = torch.Generator(device="cuda").manual_seed(811)
    mean, var, gamma, beta = torch.randn(4, 32, device="cuda", generator=gen)
    var = var.square() + .1
    x = torch.randn(2, 32, 8, 8, device="cuda", generator=gen)
    y = F.batch_norm(x, mean, var, gamma, beta, False, 0., 1e-5)
    one, zero = torch.ones_like(mean), torch.zeros_like(mean)
    normalized = (x.unsqueeze(0), mean, torch.rsqrt(var + 1e-5), gamma, beta)
    # Cancellation is exact only if normalization rounds before addition.
    # Every neuron should fire at equality, regardless of the branch order.
    opposite = (-y.unsqueeze(0), zero, one, one, zero)
    for left, right in ((opposite, normalized), (normalized, opposite)):
        out = ext.packed_eval_projection_cuda(*left, None, *right, False, 0., 0.)
        assert torch.all(out == 255)


def test_projection_rejects_mismatched_shortcut_and_coefficients(ext):
    if not hasattr(ext, "packed_eval_projection_cuda"):
        pytest.skip("projection kernel unavailable")
    x = torch.zeros(4, 2, 8, 5, 5, device="cuda")
    s = x.new_ones(8)
    args = [x, s, s, s, s, None, x, s, s, s, s, False, 1., 0.]
    for index, value in ((6, x[:, :1]), (6, x.double()), (6, x.cpu()), (7, s[:1]),
                         (8, s.double()), (9, s.cpu()), (10, s[:, None])):
        with pytest.raises(RuntimeError):
            ext.packed_eval_projection_cuda(*args[:index], value, *args[index+1:])
    args[0] = args[6] = x[:, :0]
    assert ext.packed_eval_projection_cuda(*args).numel() == 0


if __name__ == "__main__":
    print(json.dumps({"cudnn": _fingerprint(True) if torch.backends.cudnn.is_available() else None,
                      "native": _fingerprint(False)}))
