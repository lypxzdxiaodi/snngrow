# SPDX-License-Identifier: Apache-2.0
"""Temporal training parity and small native probes for Compute Sanitizer."""
import pytest
import torch
import torch.nn.functional as F

from snngrow.base.surrogate.Sigmoid import Sigmoid
from snngrow.experimental import (
    PackedConv2d, PackedLIFCell, PackedLinear, PackedMaxPool2d, PackedGlobalAvgPool2d,
    PackedSpikes,
)
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                                reason="requires packed CUDA extension")


def test_native_probe():
    """Small shapes hit both types of tiling, warp tails and lazy gradient paths."""
    op = cuda_extension()
    for width in (16, 32):
        shape = (4, 3, 16, width)
        x = torch.rand(shape, device="cuda") - .75
        weight = torch.ones(32, 3, 3, 3, device="cuda")
        params = ((1, 1), (1, 1), (1, 1), 1)
        bits = op.threshold_pack_cuda(x)
        y = op.packed_conv2d_cuda(bits, weight, shape, *params)
        dw = op.packed_conv2d_dw_cuda(bits, y, shape, (3, 3), *params)
        assert torch.isfinite(dw).all()
        op.packed_conv2d_cuda(bits, weight[:3], shape, *params)
    for m, n, k in [(32, 32, 128), (8, 10, 1024), (3, 7, 35), (5, 32, 1056)]:
        bits = op.pack_cuda(torch.ones(m, k, dtype=torch.bool, device="cuda"))
        w = torch.ones(n, k, device="cuda")
        for value in (w, w.t().contiguous().t()):
            y = op.packed_linear_cuda(bits, value, m)
            dw = op.packed_linear_dw_cuda(bits, y, k)
            torch.testing.assert_close(y, torch.full_like(y, k))
            torch.testing.assert_close(dw, torch.full_like(dw, m * k))
    x = torch.randn(3, 7, 13, 21, device="cuda", requires_grad=True)
    s, v = PackedLIFCell(backend="cuda")(x)
    p = PackedMaxPool2d(3, 1, 1, backend="cuda")(s)
    avg = PackedGlobalAvgPool2d(backend="cuda")(p)
    (avg.sum() + v.mean()).backward()
    assert torch.isfinite(x.grad).all()
    torch.cuda.synchronize()


@pytest.mark.parametrize("decay", [True, False])
def test_fused_only_one_input_needs_grad(decay):
    torch.manual_seed(12)
    for name in ("state", "input"):
        x = torch.randn(35, 7, device="cuda", requires_grad=name == "input")
        prev = torch.randn_like(x, requires_grad=name == "state")
        results = []
        for backend in ("cuda", "reference"):
            cell = PackedLIFCell(tau=2.7, v_threshold=.37, v_reset=-.16,
                                 decay_input=decay, backend=backend)
            s, state = cell(x, prev)
            loss = state.sum()
            d, = torch.autograd.grad(loss, x if name == "input" else prev)
            results.append((s.payload, state, d))
        torch.testing.assert_close(*results, atol=2e-6, rtol=2e-5)


def test_spiking_network_optimizer_parity(monkeypatch):
    # All inputs, parameters and threshold ties are exactly representable.
    torch.manual_seed(248)
    conv = PackedConv2d(2, 4, 3, padding=1, device="cuda", backend="cuda")
    neuron = PackedLIFCell(v_reset=None, v_threshold=.25, backend="cuda")
    pool = PackedMaxPool2d(2, backend="cuda")
    head = PackedLinear(4 * 8 * 8, 32, device="cuda", backend="cuda", input_major=True)
    params = (*conv.parameters(), *head.parameters())
    with torch.no_grad():
        for p in params:
            p.copy_(torch.randint_like(p, -4, 5) / 16)
    refs = [p.detach().clone().contiguous().requires_grad_() for p in params]
    optim = torch.optim.SGD([*params, *refs], lr=0.001)
    events = torch.rand((3, 4, 2, 16, 16), device="cuda") < .2
    state = ref_state = None
    actual, expected = [], []
    monkeypatch.setattr(PackedSpikes, "unpack", lambda *_: pytest.fail("unpacked spikes"))
    monkeypatch.setattr(cuda_extension(), "unpack_cuda", lambda *_: pytest.fail("unpacked spikes"))
    for frame in events:
        spikes, state = neuron(conv(PackedSpikes.from_bool(frame)), state)
        actual.append(head(pool(spikes).flatten(1)))
        current = F.conv2d(frame.float(), *refs[:2], padding=1)
        prev = 0. if ref_state is None else ref_state
        u = prev + (current - prev) / 2
        dense = Sigmoid()(u - .25)
        ref_state = u - .25 * dense
        expected.append(F.linear(F.max_pool2d(dense, 2).flatten(1), *refs[2:]))
    y, ref = torch.stack(actual), torch.stack(expected)
    torch.testing.assert_close(y, ref)
    (y.square().mean() + ref.square().mean()).backward()
    for p, q in zip(params, refs):
        torch.testing.assert_close(p.grad, q.grad, atol=5e-5, rtol=2e-4)
    optim.step()
    for p, q in zip(params, refs):
        torch.testing.assert_close(p, q)
