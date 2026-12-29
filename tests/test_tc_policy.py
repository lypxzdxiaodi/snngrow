# SPDX-License-Identifier: Apache-2.0
"""Scope, live gradient edges and hook visibility of a shared projection."""
import pytest
import torch

from snngrow.experimental import packed_sigmoid, packed_tensor_cores
from snngrow.experimental.resnet import PackedBasicBlock
from snngrow.experimental.tensorcore import _ACTIVE


@pytest.mark.parametrize("option", ["reuse_tiles", "match_amp"])
def test_precision_options_are_scoped(option):
    with pytest.raises(TypeError):
        with packed_tensor_cores(**{option: "False"}):
            pass
    with packed_tensor_cores(**{option: True}) as outer:
        with packed_tensor_cores() as inner:
            assert not getattr(inner, option)
        assert _ACTIVE.get() is outer and getattr(outer, option)
    assert _ACTIVE.get() is None


@pytest.mark.parametrize("streams", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_projection_reuse_and_gradient(dtype, streams):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("packed MMA needs SM80+")
    pytest.importorskip("snngrow_backend")
    torch.manual_seed(932)
    block = PackedBasicBlock(64, 128, stride=2, sew="ADD", device="cuda",
                             memory_efficient=False, backend="cuda", add_backend="ordered").eval()
    with torch.no_grad():
        for unit in (block.first, block.second, block.downsample):
            unit.bn_mode = "torch"
            # Dyadic weights keep all partial sums exactly representable.
            unit.conv.weight.random_(-2, 3).div_(32)
    sources = [torch.randn(2, 1, 64, 16, 16, device="cuda", requires_grad=True)
               for _ in range(streams)]

    def run(share):
        terms = tuple(packed_sigmoid(v, backend="cuda") for v in sources)
        saved = []

        def keep(x):
            saved.append(x.dtype)
            return x

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda x: x):
            with packed_tensor_cores(reuse_tiles=share) as stats, torch.autocast("cuda", dtype):
                outputs = block(terms)
        assert torch.int32 not in saved  # do not retain the padded tiles for backward
        grads = torch.autograd.grad([out._carrier for out in outputs],
                                    [*sources, *block.parameters()],
                                    [torch.ones_like(out._carrier) for out in outputs])
        return stats, [v._data for v in outputs], grads

    base, ref, ref_grad = run(False)
    calls, bits, grads = run(True)
    assert calls.pop("layout_reuses") == 1 and calls == base
    assert calls == dict(forward=2, dweight=2, dinput=2, cublas=1)
    for a, b in zip((*bits, *grads), (*ref, *ref_grad)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    seen = []
    with block.first.register_forward_pre_hook(lambda _, args: seen.append(type(args[0]))):
        with torch.no_grad(), packed_tensor_cores(reuse_tiles=True) as hooked:
            with torch.autocast("cuda", dtype):
                block(tuple(packed_sigmoid(v, backend="cuda") for v in sources))
    assert seen == [tuple] and "layout_reuses" not in hooked
