# SPDX-License-Identifier: Apache-2.0
import pytest

from tools.check_dw_resources import resources


def test_compiled_tile_report():
    text = """
 Function _Zpacked_terms_dw_cuda_cu_123pair_tileILi2ELi2EEEv:
   REG:66 STACK:0 SHARED:576 LOCAL:0
 Function _Zunrelated_cu_training_tileILi16ELi2EEEv:
   REG:22 STACK:512 SHARED:128 LOCAL:0
 Function _Zpacked_terms_dw_cuda_cu_456training_tileILi16ELi3ELi1ELi2ELi2ELi2EEEv:
   REG:39 STACK:144 SHARED:576 LOCAL:0
"""
    rows = resources(text)
    assert len(rows) == 2 and rows[0]["registers"] == 66
    assert rows[1]["args"] == [16, 3, 1, 2, 2, 2] and rows[1]["stack"] == 144
    with pytest.raises(ValueError, match="incomplete"):
        resources(text.replace("STACK:144", ""))
    with pytest.raises(ValueError, match="both"):
        resources(text.replace("pair_tile", "other"))
