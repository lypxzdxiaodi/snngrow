# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from snngrow.training._cifar_batch import CIFARCollate, CIFARRows


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("n", [1, 17, 128])
def test_cifar_bytes_and_augmentation_rng(train, n):
    tv = pytest.importorskip("torchvision")
    from PIL import Image

    # CIFAR is a transposed view of channels-first byte storage.
    data = np.random.default_rng(112).integers(
        0, 256, (n, 3, 32, 32), dtype=np.uint8).transpose(0, 2, 3, 1)
    source = SimpleNamespace(data=data, targets=list(range(n)), target_transform=None)
    rows = CIFARRows(source)
    ops = ([tv.transforms.RandomCrop(32, padding=4),
            tv.transforms.RandomHorizontalFlip()] if train else [])
    transform = tv.transforms.Compose([*ops, tv.transforms.ToTensor()])
    with torch.random.fork_rng(devices=[]):
        for seed in [1, 101, 2026]:
            torch.random.default_generator.manual_seed(seed)
            before = torch.get_rng_state()
            expected = torch.stack([transform(Image.fromarray(x)) for x in data])
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            x, y = CIFARCollate(train)([rows[i] for i in range(len(rows))])
            assert torch.equal(after, torch.get_rng_state())
            assert torch.equal(expected, x) and x.is_contiguous()
            assert torch.equal(y, torch.arange(n)) and y.dtype == torch.long


def test_byte_input_guard():
    with pytest.raises(ValueError):
        CIFARRows(SimpleNamespace(data=np.zeros((1, 32, 32, 3)), targets=[1],
                                  target_transform=None))


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("pin", [True, False])
def test_indexed_cifar_matches_rng_and_pixels(train, pin):
    from snngrow.experimental._backend import cuda_extension
    from snngrow.training._cifar_batch import _IndexedBatch
    op = getattr(cuda_extension(), "cifar_batch_cpu", None)
    if op is None or (pin and not torch.cuda.is_available()):
        pytest.skip("requires native collation or CUDA pinning")
    data = np.random.default_rng(33).integers(
        0, 256, (68, 3, 32, 32), dtype=np.uint8).transpose(0, 2, 3, 1)
    rows = CIFARRows(SimpleNamespace(data=data, targets=list(range(68)), target_transform=None))
    collate = _IndexedBatch(rows, train, pin, op)
    assert collate.data.data_ptr() == data.ctypes.data
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2028)
        for indices in [[31, 1, 31, 67], list(reversed(range(64))), [0], []]:
            start = torch.get_rng_state()
            expected = CIFARCollate(train)([rows[k] for k in indices])
            end = torch.get_rng_state()
            torch.set_rng_state(start)
            actual = collate(indices)
            assert torch.equal(torch.get_rng_state(), end)
            for x, y in zip(actual, expected):
                assert torch.equal(x, y) and x.is_contiguous()
                if x.numel():
                    assert x.is_pinned() == pin
        for bad in (-1, 68):
            with pytest.raises(RuntimeError, match="index outside"):
                collate([0, bad])
            assert torch.equal(torch.get_rng_state(), end)
        with pytest.raises(RuntimeError, match="byte"):
            op(collate.data.transpose(2, 3), collate.targets, collate.values, [0], train, False)


def test_native_loader_fallbacks():
    from snngrow.training._cifar_batch import batch_loader
    data = np.zeros((3, 3, 32, 32), dtype=np.uint8).transpose(0, 2, 3, 1)
    for workers, pin, array in [(1, True, data), (0, False, data), (0, True, data.copy())]:
        source = SimpleNamespace(data=array, targets=[3, 4, 5], target_transform=None)
        dataset, fn = batch_loader(source, True, workers=workers, pin=pin)
        assert isinstance(dataset, CIFARRows) and isinstance(fn, CIFARCollate)
