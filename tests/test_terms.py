# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import (PackedConv2d, PackedSpikes, packed_sigmoid,
                                   packed_terms_conv2d)
from snngrow.experimental._backend import cuda_extension


def test_fallback_and_bad_arguments():
    conv = PackedConv2d(2, 2, 1, groups=2, bias=False)
    x = PackedSpikes.from_bool(torch.ones(1, 2, 2, 2, dtype=torch.bool))
    torch.testing.assert_close(packed_terms_conv2d([x, x], conv), conv(x) * 2)
    with pytest.raises(RuntimeError, match="unsupported"):
        packed_terms_conv2d((x, x), conv, add_backend="fused")
    with pytest.raises(ValueError, match="nonempty"):
        packed_terms_conv2d([], conv)
    with pytest.raises(ValueError, match="matching"):
        y = PackedSpikes.from_bool(torch.ones(1, 2, 4, 1, dtype=torch.bool))
        packed_terms_conv2d((x, y), conv)
    with pytest.raises(TypeError, match="PackedSpikes"):
        packed_terms_conv2d([x, torch.tensor(1)], conv)
    with pytest.raises(ValueError, match="bias-free"):
        packed_terms_conv2d([x, x], PackedConv2d(2, 2, 1, bias=True))
    with pytest.raises(ValueError, match="add_backend"):
        packed_terms_conv2d([x, x], conv, add_backend="concat")


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA required")
@pytest.mark.parametrize("k,stride,side", [(1, 1, 5), (3, 2, 7), (3, 1, 8), (3, 1, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_shared_input_and_repeated_edge(monkeypatch, k, stride, side, dtype):
    def reject(*_):
        raise AssertionError("dense unpack")

    monkeypatch.setattr(PackedSpikes, "unpack", reject)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(224)
        conv = PackedConv2d(3, 7, k, stride=stride, padding=k // 2, bias=False, device="cuda")
        a, b = (torch.randn(3, 1, 3, side, side, device="cuda", requires_grad=True)
                for _ in range(2))
        x, y = packed_sigmoid(a), packed_sigmoid(b)
        frozen = y.detach()
        with torch.autocast("cuda", enabled=dtype != torch.float32, dtype=dtype):
            actual = packed_terms_conv2d((x, y, x, frozen), conv, add_backend="fused")
            expected = packed_terms_conv2d((x, y, x, frozen), conv, add_backend="separate")
        grad = torch.randn_like(actual) / 16
        inputs = (conv.weight, a, b)
        got = torch.autograd.grad(actual, inputs, grad, retain_graph=True)
        ref = torch.autograd.grad(expected, inputs, grad)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-4)
        torch.testing.assert_close(got, ref, atol=6e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None, reason="CUDA required")
def test_variable_payload_cuda_graph():
    conv = PackedConv2d(4, 3, 3, padding=1, bias=False, device="cuda")
    a, b = (PackedSpikes.from_bool(torch.rand(2, 4, 7, 5, device="cuda") < .3)
            for _ in range(2))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        y = packed_terms_conv2d((a, b), conv, add_backend="fused")
        return y, torch.autograd.grad(y.sum(), conv.weight)[0]

    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            got = run()
        a._data.zero_()
        graph.replay()
        torch.testing.assert_close(got, run())
    torch.cuda.current_stream().wait_stream(stream)
