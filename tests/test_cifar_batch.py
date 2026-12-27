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
