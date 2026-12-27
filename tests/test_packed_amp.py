# SPDX-License-Identifier: Apache-2.0
"""CUDA AMP uses narrow synaptic weights but full-precision state and gradients."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.experimental import (PackedConv2d, PackedLIFCell, PackedLinear,
                                   PackedSpikes, packed_conv2d, packed_linear,
                                   packed_sigmoid)


@pytest.fixture(scope="module")
def ext():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return pytest.importorskip("snngrow_backend")


@pytest.fixture(params=[torch.float16, torch.bfloat16])
def dtype(request, ext):
    if request.param == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unavailable")
    return request.param


def test_cpu_reference_unaffected():
    x = PackedSpikes.from_bool(torch.tensor([[True, False, True]]))
    w = torch.tensor([[.501, 2., -.713]], requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = packed_linear(x, w)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y, (w[0, 0] + w[0, 2]).view(1, 1), rtol=0, atol=0)


@pytest.mark.parametrize("shape,n", [
    ((2, 3, 7), 1), ((17, 31), 33), ((2, 11, 65), 35), ((3, 0), 4),
    ((0, 7), 3), ((5, 9), 0), ((4, 32, 512), 256), ((4, 32, 1024), 512),
])
def test_linear_autocast(dtype, shape, n):
    torch.manual_seed(128)
    voltage = torch.randn(shape, device="cuda", requires_grad=True)
    spikes = packed_sigmoid(voltage, backend="cuda")
    weight = torch.randn(shape[-1], n, device="cuda").t().requires_grad_()
    bias = torch.randn(n, device="cuda", requires_grad=True)
    saved = []

    def save(value):
        saved.append((value.dtype, value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(save, lambda v: v):
        with torch.autocast("cuda", dtype=dtype):
            out = packed_linear(spikes, weight, bias, backend="cuda")
    assert saved == [(torch.uint8, (spikes.storage_nbytes,)), (dtype, weight.shape)]
    assert out.dtype == torch.float32
    ref_weight = weight.detach().to(dtype).double().requires_grad_()
    ref_input = (voltage >= 0).double().requires_grad_()
    ref_bias = bias.detach().double().requires_grad_()
    ref = F.linear(ref_input, ref_weight, ref_bias)
    torch.testing.assert_close(out, ref.float(), rtol=2e-5, atol=2e-5)
    grad = torch.randint(-4, 5, out.shape, device="cuda").float() / 8
    out.backward(grad)
    ref.backward(grad.double())
    s = (4 * voltage.detach()).sigmoid()
    torch.testing.assert_close(voltage.grad, ref_input.grad.float() * s * (1 - s) * 4,
                               atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(weight.grad, ref_weight.grad.float())
    torch.testing.assert_close(bias.grad, ref_bias.grad.float())


@pytest.mark.parametrize("shape,co,kernel,stride,pad,dilation,groups", [
    ((2, 3, 4, 7, 9), 6, (3, 2), (2, 1), (1, 2), (1, 2), 2),
    ((2, 8, 13, 17), 9, (3, 3), (1, 1), (1, 1), (1, 1), 1),
    ((4, 2, 16, 16, 16), 32, (3, 3), (1, 1), (1, 1), (1, 1), 1),
    ((2, 32, 32, 32), 64, (3, 3), (1, 1), (1, 1), (1, 1), 1),
    ((3, 5, 7), 6, (3, 3), (1, 1), (1, 1), (1, 1), 3),
    ((3, 5, 4, 5), 4, (1, 1), (1, 1), (0, 0), (1, 1), 1),
])
def test_conv_autocast(dtype, shape, co, kernel, stride, pad, dilation, groups):
    torch.manual_seed(901)
    voltage = torch.randn(shape, device="cuda", requires_grad=True)
    weight = torch.randn(co, shape[-3] // groups, *kernel, device="cuda").requires_grad_()
    bias = torch.randn(co, device="cuda", requires_grad=True)
    params = stride, pad, dilation, groups
    with torch.autocast("cuda", dtype=dtype):
        out = packed_conv2d(packed_sigmoid(voltage), weight, bias, *params, backend="cuda")
    assert out.dtype == torch.float32
    ref_input = (voltage >= 0).double().reshape(-1, *shape[-3:]).requires_grad_()
    ref_weight = weight.detach().to(dtype).double().requires_grad_()
    ref_bias = bias.detach().double().requires_grad_()
    ref = F.conv2d(ref_input, ref_weight, ref_bias, *params)
    assert out.shape == (*shape[:-3], co, *ref.shape[-2:])
    torch.testing.assert_close(out, ref.float().view_as(out), atol=2e-5, rtol=2e-5)
    grad = torch.randint(-4, 5, out.shape, device="cuda").float() / 8
    out.backward(grad)
    ref.backward(grad.double().view_as(ref))
    s = (4 * voltage.detach()).sigmoid()
    torch.testing.assert_close(voltage.grad,
                               ref_input.grad.float().reshape(shape) * s * (1 - s) * 4,
                               atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(weight.grad, ref_weight.grad.float())
    torch.testing.assert_close(bias.grad, ref_bias.grad.float())


def test_multistep_training_no_unpack(dtype, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("synapses must consume packed gates")

    monkeypatch.setattr(PackedSpikes, "unpack", fail)
    torch.manual_seed(5)
    conv = PackedConv2d(2, 4, 3, padding=1, device="cuda", backend="cuda")
    head = PackedLinear(4 * 5 * 7, 3, input_major=True, device="cuda", backend="cuda")
    cell = PackedLIFCell(v_threshold=.125, v_reset=None, backend="cuda")
    events = torch.rand(3, 2, 2, 5, 7, device="cuda") < .25
    state, outputs = None, []
    with torch.autocast("cuda", dtype=dtype):
        for x in events:
            spikes, state = cell(conv(PackedSpikes.from_bool(x)), state)
            assert state.dtype == torch.float32
            outputs.append(head(spikes.flatten(1)))
        loss = torch.stack(outputs).square().mean()
    assert loss.dtype == torch.float32
    # A typical GradScaler multiplier is larger than the finite FP16 range.
    (loss * 65536).backward()
    for parameter in [*conv.parameters(), *head.parameters()]:
        assert parameter.dtype == parameter.grad.dtype == torch.float32
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


def test_accumulation_and_loss_scaling(dtype):
    # A low-precision accumulator would stop changing well before 4097.
    v = torch.ones(1, 4097, device="cuda", requires_grad=True)
    w = torch.ones_like(v, requires_grad=True)
    with torch.autocast("cuda", dtype=dtype):
        y = packed_linear(packed_sigmoid(v), w, backend="cuda")
    assert y.dtype == torch.float32 and y.item() == 4097
    (y * 65536).backward()
    torch.testing.assert_close(w.grad, torch.full_like(w, 65536))
    assert torch.isfinite(v.grad).all()


def test_amp_native_checks_and_stream(ext, dtype):
    dense = torch.ones(1, 2, 3, 7, device="cuda")
    raw = ext.pack_cuda(dense.bool())
    weight = torch.ones(3, 2, 1, 1, device="cuda", dtype=dtype)
    params = (1, 1), (0, 0), (1, 1), 1
    for payload, w in [(raw[:-1], weight), (raw.float(), weight),
                       (raw, weight.float()), (raw, weight.cpu())]:
        with pytest.raises(RuntimeError):
            ext.packed_conv2d_amp_cuda(payload, w, dense.shape, *params)
    with pytest.raises(RuntimeError):
        ext.packed_linear_amp_cuda(raw, weight.view(3, 2), -1)
    with pytest.raises(RuntimeError):
        ext.packed_conv2d_amp_cuda(raw, weight, dense.shape, (1, 0), *params[1:])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        raw.zero_()

        def run():
            return (ext.packed_linear_amp_cuda(raw, weight.view(3, 2), 21),
                    ext.packed_conv2d_amp_cuda(raw, weight, dense.shape, *params))

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, z = run()
        raw.fill_(255)
        graph.replay()
        torch.testing.assert_close(y, torch.full((21, 3), 2., device="cuda"))
        torch.testing.assert_close(z, torch.full((1, 3, 3, 7), 2., device="cuda"))
