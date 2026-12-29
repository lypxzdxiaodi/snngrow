# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

from tools.benchmark_real_triple import (
    _distribution, _order, export_case, load_case, main,
)


def _fixture():
    steps, batch = 4, 2
    shape = (steps * batch, 64, 32, 32)
    payloads = tuple(torch.full((shape[0] * 8192,), j, dtype=torch.uint8) for j in (1, 2, 3))
    bn = dict(weight=torch.ones(128), bias=torch.zeros(128), running_mean=torch.zeros(128),
              running_var=torch.ones(128), eps=1e-5)
    cell = dict(v_threshold=1., v_reset=0., detach_reset=False, alpha=4.)
    return dict(shape=shape, steps=steps, weight=torch.zeros(128, 64, 3, 3),
                packed=payloads, bn=bn, cell=cell, seed=42, epoch=1, batch_index=0, validation_seed=42)


def test_real_cache_round_trip_and_no_clobber(tmp_path):
    path = tmp_path / "sub" / "case.pt"
    case = _fixture()
    export_case(path, case)
    torch.testing.assert_close(load_case(path, device="cpu"), case, rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        export_case(path, case)


@pytest.mark.parametrize("key", ["shape", "steps", "packed", "weight", "bn"])
def test_check_projection_cache_geometry(tmp_path, key):
    path = tmp_path / "case.pt"
    case = _fixture()
    wrong = dict(shape=(8, 64, 16, 32), steps=3, packed=case["packed"][:2],
                 weight=case["weight"].half(), bn={"weight": torch.ones(12)})
    case[key] = wrong[key]
    export_case(path, case)
    with pytest.raises(ValueError, match="invalid"):
        load_case(path, device="cpu")


def test_real_window_histograms_include_boundary_and_halo():
    counts = torch.zeros(2, 3, 32, 32)
    counts[0, 0, 7, 7] = 3
    counts[0, 2, 31, 31] = 1
    counts[1, 1, 0, 0] = 2
    stats = _distribution(counts)
    assert stats["sites"] == pytest.approx([1 - 3 / counts.numel()] + [1 / counts.numel()] * 3)
    for tile, actual in stats["max_counts"].items():
        h, w = map(int, tile.split("x"))
        fields = F.unfold(counts, (2 * h + 1, 2 * w + 1), padding=1, stride=(2 * h, 2 * w))
        grouped = fields.view(2, 3, (2 * h + 1) * (2 * w + 1), -1).amax(dim=2)
        assert actual == pytest.approx([(grouped == k).double().mean().item() for k in range(4)])


def test_rotate_and_reverse_pairs():
    names = ("ordered", "counted", "dense", "dense_merge", "prior")
    assert {_order(names, i)[0] for i in range(0, 10, 2)} == set(names)
    for i in range(0, 10, 2):
        assert _order(names, i + 1) == _order(names, i)[::-1]


@pytest.mark.parametrize("flags", [
    ["--case", "cache.pt", "--export", "new.pt"],
    ["--case", "cache.pt", "--profile", "--pairs", "2"],
    ["--case", "cache.pt", "--profile", "--output", "results.json"],
    ["--resume", "best.pt", "--output", "results.json"],
    ["--case", "cache.pt", "--output", "results.json", "--pairs", "1"],
    ["--case", "cache.pt", "--output", "results.json", "--seconds", ".1"],
    ["--case", "cache.pt", "--output", "results.json", "--rounds", "0"],
])
def test_invalid_cli_before_nvml(flags):
    with pytest.raises(SystemExit):
        main(flags)
