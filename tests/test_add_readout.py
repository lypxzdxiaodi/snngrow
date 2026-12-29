# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import PackedGlobalAvgPool2d, packed_sigmoid
from snngrow.experimental._backend import cuda_extension
from snngrow.experimental.reduce import _readout


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width,streams", [(4, 1), (4, 3), (7, 3), (8, 2), (16, 8), (32, 3), (4, 9)])
def test_shared_gradient_and_hook_fallback(device, width, streams):
    if device == "cuda" and (not torch.cuda.is_available() or
                             not hasattr(cuda_extension(), "packed_add_pool_cuda")):
        pytest.skip("requires packed CUDA readout")
    inputs = [torch.randn(2, 3, 5, width, width, device=device, requires_grad=True)
              for _ in range(streams)]
    terms = tuple(packed_sigmoid(x) for x in inputs)
    # Repeated source edges must still receive all of their contributions.
    if streams == 3:
        terms = terms[:2] + terms[:1]
        inputs.pop()
    pool = PackedGlobalAvgPool2d(keepdim=False)
    y = _readout(terms, pool)
    calls = []
    handle = pool.register_forward_hook(lambda m, args, out: calls.append(args[0]))
    try:
        old = _readout(terms, pool)
        assert tuple(calls) == terms
    finally:
        handle.remove()
    assert torch.equal(y, old)
    dy = torch.randn_like(y)
    a = torch.autograd.grad(y, inputs, dy, retain_graph=True)
    b = torch.autograd.grad(old, inputs, dy)
    assert all(torch.equal(x, z) for x, z in zip(a, b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pool_guard_and_misaligned_payload():
    ext = cuda_extension()
    if not hasattr(ext, "packed_add_pool_cuda"):
        pytest.skip("requires packed CUDA readout")
    with torch.cuda.stream(torch.cuda.Stream()):
        op = ext.packed_add_pool_cuda
        data = torch.full((67,), 85, device="cuda", dtype=torch.uint8)[1:]
        assert torch.equal(op([data] * 3, 33, 16), torch.full((33,), 1.5, device="cuda"))
        for values, length, bits in (([], 33, 16), ([data], 33, 15), ([data], 34, 16),
                                     ([data, data.cpu()], 33, 16), ([data] * 9, 33, 16)):
            with pytest.raises(RuntimeError):
                op(values, length, bits)


def test_pool_after_hook_returning_bool_tensor():
    pool = PackedGlobalAvgPool2d(keepdim=False)
    a = torch.rand(2, 3, 4, 4) < .5
    assert torch.equal(_readout((a, a), pool), pool(a) + pool(a))
