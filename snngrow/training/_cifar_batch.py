# SPDX-License-Identifier: Apache-2.0
"""CPU batch collation for the torchvision CIFAR byte arrays."""
import numpy as np
import torch
from torch.utils.data import Dataset


class CIFARRows(Dataset):
    """Keep the original byte views until collation, including through Subset."""
    def __init__(self, dataset):
        self.data = dataset.data
        self.targets = dataset.targets
        if (self.data.dtype != np.uint8 or self.data.shape != (len(self.targets), 32, 32, 3)
                or dataset.target_transform is not None):
            raise ValueError("expected unmodified torchvision CIFAR images and targets")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.data[index], self.targets[index]


class CIFARCollate:
    """Same crop, flip and CPU generator progression as the per-image path."""
    def __init__(self, train):
        self.train = train

    def __call__(self, rows):
        # Copy each visible crop into its final CHW slice. Initial zeros cover
        # all out-of-bounds pixels, even after a horizontal flip.
        images = np.zeros((len(rows), 3, 32, 32), dtype=np.uint8)
        for i, (src, _) in enumerate(rows):
            dst = images[i]
            if self.train:
                # Preserve torchvision's interleaved draw order per worker.
                y = torch.randint(0, 9, (1,)).item() - 4
                x = torch.randint(0, 9, (1,)).item() - 4
                if torch.rand(1).item() < .5:
                    dst = dst[:, :, ::-1]
                h, w = 32 - abs(y), 32 - abs(x)
                sy, sx = max(y, 0), max(x, 0)
                dy, dx = max(-y, 0), max(-x, 0)
                src = src[sy:sy + h, sx:sx + w]
                dst = dst[:, dy:dy + h, dx:dx + w]
            dst[:] = src.transpose(2, 0, 1)
        batch = torch.from_numpy(images).to(torch.get_default_dtype()).div_(255)
        return batch, torch.tensor([label for _, label in rows], dtype=torch.long)


class _IndexedBatch:
    """Gather byte crops straight into a contiguous, optionally pinned batch."""

    def __init__(self, rows, train, pin, op):
        self.data = torch.from_numpy(rows.data.transpose(0, 3, 1, 2))
        self.targets = torch.tensor(rows.targets, dtype=torch.long, device="cpu")
        self.values = torch.arange(256, dtype=torch.float32, device="cpu").div_(255)
        self.train, self.pin, self.op = train, pin, op

    def __call__(self, indices):
        images, labels = self.op(self.data, self.targets, self.values,
                                 indices, self.train, self.pin)
        return images, labels


def batch_loader(dataset, train, *, workers, pin):
    """Keep old workers and unsupported layouts on the NumPy path.

    A single-process CUDA loader can write to pinned memory once. Never
    initialize CUDA in a worker or copy the full dataset for this path.
    """
    rows = CIFARRows(dataset)
    if (pin and not workers and torch.get_default_dtype() == torch.float32
            and rows.data.flags.writeable and rows.data.transpose(0, 3, 1, 2).flags.c_contiguous):
        from snngrow.experimental._backend import cuda_extension

        op = getattr(cuda_extension(), "cifar_batch_cpu", None)
        if op is not None:
            return range(len(rows)), _IndexedBatch(rows, train, pin, op)
    return rows, CIFARCollate(train)
