#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only local environment probe. No credentials, network calls or installs."""
import json
import platform
import shutil
import subprocess
import sys


def version(command):
    if shutil.which(command[0]) is None:
        return None
    try:
        p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=15, check=False)
        return {"exit_code": p.returncode, "output": p.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


report = {"python": sys.version.split()[0], "platform": platform.system(),
          "nvcc": version(["nvcc", "--version"]),
          "codex": version(["codex", "--version"]),
          "git": version(["git", "--version"]),
          "gpus": []}
try:
    import torch
    report.update(torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                  cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            report["gpus"].append({"index": i, "name": p.name,
                "compute_capability": list(torch.cuda.get_device_capability(i)),
                "memory_bytes": p.total_memory})
        report["driver"] = version(["nvidia-smi", "--query-gpu=driver_version",
                                    "--format=csv,noheader"])
except ImportError as error:
    report["torch_error"] = str(error)
print(json.dumps(report, indent=2))
