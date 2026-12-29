# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from snngrow.training._prefetch import batches
from snngrow.training.api import _options


@pytest.mark.parametrize("options", [dict(device="cpu"), dict(workers=2),
                                     dict(cifar_loader="torchvision"), dict(fake=True)])
def test_lookahead_rejects_unsupported_loader(options):
    with pytest.raises(ValueError, match="async_prefetch"):
        _options(async_prefetch=True, **options)


def test_lookahead_options_and_plain_iterator():
    with pytest.raises(TypeError, match="async_prefetch"):
        _options(async_prefetch=1)
    with pytest.raises(ValueError, match="native pinned"):
        with batches(SimpleNamespace(collate_fn=None, num_workers=0), 3, True):
            pass
    assert not _options(device="cpu")[0].async_prefetch
    src = iter([(2, 3), (4, 5)])
    with batches(src, 1, False) as it:
        assert list(it) == [(2, 3, 3)]
    assert next(src) == (4, 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize("limit", [1, 4, None])
def test_async_tail_order_and_rng(defer, limit):
    from snngrow.training._cifar_batch import batch_loader, _IndexedBatch
    data = np.random.default_rng(16).integers(
        0, 256, (37, 3, 32, 32), dtype=np.uint8).transpose(0, 2, 3, 1)
    ds = SimpleNamespace(data=data, targets=list(range(37)), target_transform=None)
    rows, collate = batch_loader(ds, True, workers=0, pin=True)
    if not isinstance(collate, _IndexedBatch):
        pytest.skip("requires native collation")
    def run(enabled):
        torch.random.default_generator.manual_seed(92)
        rng = torch.Generator().manual_seed(83)
        loader = torch.utils.data.DataLoader(rows, batch_size=8, shuffle=True,
                                             generator=rng, pin_memory=True, collate_fn=collate)
        results = []
        with torch.cuda.stream(torch.cuda.Stream()), batches(
                loader, limit, enabled, defer_first=defer) as it:
            for i, (x, y, original) in enumerate(it):
                assert x.is_cuda == y.is_cuda == (enabled and (not defer or i > 0))
                assert not original.is_cuda
                results.append((x.cuda().clone(), y.cuda().clone(), original))
            torch.cuda.current_stream().synchronize()
        return results, rng.get_state(), torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        expected, a, b = run(False)
        actual, c, d = run(True)
    assert torch.equal(a, c) and torch.equal(b, d)
    assert len(actual) == len(expected) == (limit or 5)
    for row, other in zip(actual, expected):
        assert all(torch.equal(x, y) for x, y in zip(row, other))
        assert torch.equal(row[1].cpu(), row[2])
