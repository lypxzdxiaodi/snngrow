# SPDX-License-Identifier: Apache-2.0
"""Network parity, including the real SpikingJelly training classes and kernels."""
import copy

import pytest
import torch
from snngrow.experimental import PackedResNet, PackedSpikes, packed_sigmoid
from snngrow.experimental._backend import cuda_extension


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or cuda_extension() is None,
                                reason="packed CUDA required")


@pytest.fixture(autouse=True)
def disable_tf32():
    cudnn = torch.backends.cudnn.allow_tf32
    matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cudnn.allow_tf32 = cudnn
    torch.backends.cuda.matmul.allow_tf32 = matmul


@pytest.mark.parametrize("mode,neuron", [(None, "if"), ("IAND", "plif"), ("ADD", "if")])
def test_official_networks(mode, neuron, monkeypatch):
    pytest.importorskip("spikingjelly.activation_based")
    pytest.importorskip("cupy")
    from tools.benchmark_resnet import inputs, check

    def reject(*_):
        raise AssertionError("dense unpack during network forward or backward")

    monkeypatch.setattr(PackedSpikes, "unpack", reject)
    model, x, g = inputs(18, mode, neuron, 3, 2, 32, 966)
    errors = check(model, x, g)
    assert errors["input_gradient_norm"] > 0
    for method in ("sj_torch", "sj_cupy", "saved", "replay"):
        assert errors[method]["parameters_and_input"] == len(list(model.parameters())) + 1


@pytest.mark.parametrize("mode", [None, "IAND", "ADD"])
def test_inductor_packed_resnet(mode):
    torch.manual_seed(142)
    model = PackedResNet((2, 1), widths=(4, 8), num_classes=5, neuron="plif",
                         sew=mode, v_threshold=.73, backend="cuda", device="cuda")
    other = copy.deepcopy(model)
    x = torch.randn(3, 2, 3, 17, 17, device="cuda", requires_grad=True)

    def fn(net, values):
        return net(packed_sigmoid(values), return_sequence=True)

    def step(run, net):
        y = run(net, x)
        g = torch.autograd.grad(y.square().mean(), (x, *net.parameters()))
        return y, g, tuple(net.buffers())

    ref = step(fn, model)
    got = step(torch.compile(fn, fullgraph=True, dynamic=False), other)
    torch.testing.assert_close(got, ref, atol=5e-5, rtol=3e-4)
    assert torch.isfinite(got[1][0]).all()


@pytest.mark.parametrize("mode", [None, "AND", "OR", "ADD"])
def test_unrounded_parameters(mode):
    from tools.benchmark_resnet import check
    torch.manual_seed(41)
    net = PackedResNet((2, 1), widths=(5, 9), small_stem=True, num_classes=5, neuron="plif",
                       sew=mode, v_threshold=.73, backend="cuda", device="cuda")
    x = torch.rand(4, 2, 3, 9, 7, device="cuda") < .25
    dy = torch.randn(4, 2, 5, device="cuda") / 8
    check(net, x, dy, methods=("saved", "replay"))
