# Copyright 2024 Beijing Institute of Technology AETAS Lab. and Utarn Technology Co., Ltd. All rights reserved. 
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
backend = Path("snngrow/snngrow_backend")
version = re.search(r'__version__ = "(.*)"', (root / "snngrow/__init__.py").read_text()).group(1)


def extension_options():
    # Install PyTorch first and build with --no-build-isolation for CUDA.
    if os.getenv("SNNGROW_CPU_ONLY") == "1":
        return {}
    force = os.getenv("FORCE_CUDA") == "1"
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
    except ModuleNotFoundError as exc:
        if force or exc.name != "torch":
            raise
        return {}
    if not force and (CUDA_HOME is None or not torch.cuda.is_available()):
        return {}
    sources = [backend / "pybind_gemm_cuda.cpp"]
    sources += sorted(p for p in (backend / "torch_gemm").iterdir()
                      if p.suffix in (".cpp", ".cu"))
    includes = [root / backend / "cutlass_extension/include", root / backend / "spikegemm"]
    return {
        "ext_modules": [CUDAExtension(
            "snngrow_backend", sources=[str(p) for p in sources], libraries=["cublas"],
            include_dirs=[str(p) for p in includes],
            extra_compile_args={"cxx": ["/O2"] if os.name == "nt" else ["-O3", "-g0"],
                                "nvcc": ["-O3"]},
        )],
        "cmdclass": {"build_ext": BuildExtension},
    }


setup(
    name="snngrow",
    version=version,
    author="AETAS",
    author_email="leiyunlin@bit.edu.cn, gaolanyu@bit.edu.cn",
    description="Third-generation Artificial Intelligence SNN Universal Implementation",
    long_description=(root / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/snngrow/snngrow",
    install_requires=(root / "requirements.txt").read_text().splitlines(),
    python_requires=">=3.9",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3 :: Only",
    ],
    **extension_options(),
)
