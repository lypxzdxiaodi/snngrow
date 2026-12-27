# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import patch

import pytest
import torch

from snngrow.training.api import _options
from snngrow.training import cifar


@pytest.mark.parametrize("amp,scale", [("off", 128), ("bf16", 128), ("fp16", 0),
                                       ("fp16", 3), ("fp16", 131072), ("fp16", -4)])
def test_bad_loss_scale(amp, scale):
    with pytest.raises(ValueError, match="amp-scale"):
        _options(device="cuda", amp=amp, amp_scale=scale)


def test_scale_config_and_resume(tmp_path):
    with patch.object(torch.cuda, "is_available", return_value=True):
        args, _ = _options(device="cuda", amp="fp16", amp_scale=128)
        config = dict(data="data", **{k: getattr(args, k) for k in cifar._CONFIG})
        path = tmp_path / "scale.pt"
        torch.save(dict(config=config, epoch=1, format="snngrow-cifar-v1"), path)
        assert _options(resume=path)[0].amp_scale == 128
        with pytest.raises(ValueError, match="mismatch for --amp-scale"):
            _options(resume=path, amp_scale=256)
        assert _options(resume=path, eval_only=True, device="cpu")[0].amp == "off"
        config.pop("amp_scale")
        torch.save(dict(config=config, epoch=1, format="snngrow-cifar-v1"), path)
        assert _options(resume=path)[0].amp_scale is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scale_training_restart(tmp_path):
    from snngrow.experimental._backend import cuda_extension
    if cuda_extension() is None:
        pytest.skip("requires CUDA extension")
    run = tmp_path / "trial"
    opts = ["--device", "cuda", "--amp", "fp16", "--amp-scale", "128", "--fake",
            "--profile", "tiny", "--steps", "2", "--batch-size", "4", "--epochs", "2",
            "--stop-after", "1", "--max-train-batches", "2", "--max-eval-batches", "1",
            "--output", str(run)]
    cifar.main(opts)
    cifar.main(["--resume", str(run / "last.pt")])
    stats = [json.loads(row)["train"] for row in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(stats) == 2
    for row in stats:
        assert row["loss_scale"] == 128 and row["optimizer_steps"] == 2
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    assert state["scaler"]["_growth_tracker"] == 4
