# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tools import benchmark_sew_precision as bench


@pytest.mark.parametrize("flags", [
    ["--steps", "0"], ["--steps", "129"], ["--windows", "0"], ["--windows", "65"],
    ["--start-temp", "56"], ["--start-temp", "44"], ["--chunk", "8", "--steps", "4"],
    ["--duty", "nan"], ["--scale", "inf"], ["--scale", ".5"], ["--lr", "nan"],
    ["--modes", "torch_fp32", "torch_fp32"], ["--modes", "ifbn_fp16"],
])
def test_invalid_settings_before_gpu(flags):
    with pytest.raises(SystemExit):
        bench.main(["--resume", "test.pt", "--data", ".", "--output", "new.json", *flags])


def test_amp_probe_rejects_partial_fallback():
    assert bench._check_conv([torch.float16] * 2, 2, torch.float16) == 2
    for seen in ([torch.float32] * 2, [torch.float16, torch.float32], [torch.float16], []):
        with pytest.raises(RuntimeError, match="convolution"):
            bench._check_conv(seen, 2, torch.float16)


def test_finite_checks_cover_final_backward_and_optimizer_state():
    m = torch.nn.Linear(3, 2)
    opt = torch.optim.SGD(m.parameters(), lr=.1, momentum=.9)
    y = m(torch.ones(2, 3))
    y.sum().backward()
    opt.step()
    bench._check_state(m, opt, y)
    m.weight.grad[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        bench._check_state(m, opt, y)
    m.weight.grad.zero_()
    opt.state[m.weight]["momentum_buffer"].fill_(float("inf"))
    with pytest.raises(FloatingPointError):
        bench._check_state(m, opt, y)


def test_static_scaling_preserves_update():
    ref, scaled = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    scaled.load_state_dict(ref.state_dict())
    x = torch.randn(2, 3)
    for model, scale in ((ref, 1.), (scaled, 32.)):
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        bench._step(model(x).square().mean(), model, opt, scale)
    for a, b in zip(ref.parameters(), scaled.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_tf32_restored_on_failure():
    def flags():
        return torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32

    old = flags()
    with pytest.raises(ArithmeticError):
        with bench._flags(not old[0]):
            assert flags() == (not old[0], not old[0])
            raise ArithmeticError()
    assert flags() == old
