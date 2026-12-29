# SPDX-License-Identifier: Apache-2.0
"""A scalar upstream gradient should cost one scalar, including through BPTT."""
import pytest
import torch

from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(cuda_extension(), "temporal_backward_cuda"),
    reason="requires CUDA temporal backward")


@pytest.mark.parametrize("reset", [None, 0., -.25])
@pytest.mark.parametrize("kind", ["if", "plif", "no_decay"])
@pytest.mark.parametrize("shape", [(4, 8, 64, 16, 16), (3, 2, 7, 5, 9), (1, 1, 2)])
def test_scalar_spike_gradient(reset, kind, shape):
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(124)

        def rand(size=shape):
            return torch.randn(size, generator=gen, device="cuda")

        v = rand()
        v[::2, 0] = .75
        plif = kind != "if"
        slope, weight = (rand(), rand(())) if plif else (None, None)
        terminal = rand(shape[1:])

        def backward(ds):
            return cuda_extension().temporal_backward_cuda(
                v, slope, weight, None, None, ds, terminal, kind == "plif", .75, reset,
                3.9, False, True, True, plif, False, False)

        grad = rand((3,))[2].expand(shape)
        expected = backward(grad.contiguous())
        actual = backward(grad)
        for k in (0, 1, 2):
            assert torch.equal(expected[k].view(torch.int32), actual[k].view(torch.int32))


def test_scalar_backward_does_not_expand_input():
    v = torch.randn(4, 8, 32, 32, 32, device="cuda")
    scalar = torch.tensor(1.5, device="cuda").expand_as(v)

    def run(ds):
        return cuda_extension().temporal_backward_cuda(
            v, None, None, None, None, ds, None, False, 1., 0., 4., False,
            True, False, False, False, False)[0]

    expected = run(scalar.contiguous())
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    actual = run(scalar)
    assert torch.cuda.max_memory_allocated() - start < 2 * v.nbytes
    assert torch.equal(actual, expected)
