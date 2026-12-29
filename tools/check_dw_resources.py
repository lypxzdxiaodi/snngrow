# SPDX-License-Identifier: Apache-2.0
"""Inspect compiled ADD dWeight tiles, including specializations outside 32x32."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def resources(text):
    rows = []
    # The anonymous namespace hash changes with the source and compiler.
    for item in re.split(r"(?m)^\s*Function\s+", text)[1:]:
        symbol = item.splitlines()[0]
        match = re.search(r"(training_tile|pair_tile|build_windows|window_dw)I((?:Li\d+E)+)E", symbol)
        if "packed_terms_dw_cuda" not in symbol or match is None:
            continue
        fields = {k: int(v) for k, v in re.findall(r"(REG|STACK|LOCAL):\s*(\d+)", item)}
        if set(fields) != {"REG", "STACK", "LOCAL"}:
            raise ValueError("incomplete cuobjdump resource report")
        rows.append(dict(tile=match[1], args=list(map(int, re.findall(r"Li(\d+)E", match[2]))),
                         registers=fields["REG"], stack=fields["STACK"], local=fields["LOCAL"]))
    if not {"pair_tile", "training_tile"}.issubset(row["tile"] for row in rows):
        raise ValueError("expected both ADD tile families in a CUDA binary with native code")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("--require-zero-stack", action="store_true",
                        help="enforce the measured build target on the tested toolchains")
    args = parser.parse_args()
    report = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", str(args.extension.resolve(strict=True))],
        text=True)
    rows = resources(report)
    print(json.dumps(rows, indent=2))
    if args.require_zero_stack and any(row["stack"] or row["local"] for row in rows):
        parser.error("local memory in ADD training tiles. Benchmark all shapes before shipping.")


if __name__ == "__main__":
    main()
