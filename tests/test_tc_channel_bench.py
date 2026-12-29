# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of channel dWeight benchmark guards and comparison rules."""
import pytest
import torch

from tools import benchmark_tc_channel as bench


@pytest.mark.parametrize("flags", [
    ["--rate", "nan"], ["--rate", "0"], ["--rate", "1.1"],
    ["--rounds", "2"], ["--rounds", "100"], ["--device-index", "-1"],
    ["--output", "report.txt"], ["--previous", "relative/snngrow_backend.so"],
])
def test_invalid_settings_before_nvml(tmp_path, flags):
    with pytest.raises(SystemExit):
        bench.main(["--output", str(tmp_path / "new.json"), *flags])


def test_output_is_exclusive(tmp_path):
    existing = tmp_path / "report.json"
    existing.write_text("keep")
    with pytest.raises(SystemExit):
        bench.main(["--output", str(existing)])
    assert existing.read_text() == "keep"


def test_optional_packed_checks_are_exact():
    x = torch.tensor([1., 0.])
    ops = {"channels_last": lambda: x.half(), "tensorcore": lambda: x}
    assert bench._check(ops, (2,)) == ({}, {"tensorcore": 0.})
    ops["previous"] = x.clone
    exact, errors = bench._check(ops, (2,))
    assert exact == {"previous": True} and errors["previous"] == 0.
    # A signed zero change is invisible to norm-based comparisons.
    ops["native_channels"] = lambda: torch.tensor([1., -0.])
    with pytest.raises(AssertionError, match="native_channels"):
        bench._check(ops, (2,))
