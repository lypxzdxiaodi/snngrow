# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from snngrow.experimental import _backend
from tools import benchmark_cifar_training as training


def test_norm_over_named_parameters_and_empty_norms():
    a = dict(first=torch.tensor([3.]), second=torch.tensor([4., 0.]))
    b = dict(second=torch.tensor([0., 0.]), first=torch.tensor([3.]))
    metrics = training._difference(a, b)
    assert metrics["largest_tensor"] == "second"
    assert metrics["relative_l2"] == pytest.approx(.8)
    assert metrics["cosine"] == pytest.approx(.6)
    z = dict(b, first=torch.zeros(1))
    assert training._difference(z, a)["relative_l2"] is None
    assert training._difference(a, z)["cosine"] is None
    with pytest.raises(ValueError, match="names"):
        training._difference(a, {})
    with pytest.raises(ValueError, match="shape"):
        training._difference(a, dict(b, second=torch.zeros(1, 2)))
    with pytest.raises(FloatingPointError):
        training._difference(a, dict(b, first=torch.tensor([float("nan")])))


def test_benchmark_restores_loader_on_exception():
    old = _backend._load_extension
    marker = object()
    with pytest.raises(RuntimeError):
        with training._native(marker):
            assert _backend._load_extension() is marker
            raise RuntimeError("test error")
    assert _backend._load_extension is old
