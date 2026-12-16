# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file must always match that of responses_api_models/local_vllm_model/setup.py
from sys import platform

import setuptools

dependencies = [
    "nemo-gym[dev]",

    # We specifically pin the vllm dependency because we have tested on this version.
    # Updated Mon Dec 14, 2026 with vllm==0.33.0
    # License: Apache 2.0 https://github.com/vllm-project/vllm/blob/752a3a504485790a2e8491cacbb35c137339ad34/LICENSE
    # "vllm==0.33.0",
    # VLLM is resolved below since installation on Macs requires special workarounds.

    # hf_transfer for faster model download from HuggingFace
    # Updated Mon Jan 05, 2026 with vllm==0.1.9
    # License: Apache 2.0 https://github.com/huggingface/hf_transfer/blob/51499cc4ff0fe218082e13f27881a06811913751/LICENSE
    "hf_transfer==0.1.9",

    # uvicorn is used by Gym for server spinup. We have server override logic that depends on this specific version.
    # Updated Wed Jan 07, 2026 with uvicorn==0.40.0
    # License: BSD 3-Clause https://github.com/Kludex/uvicorn/blob/9ff60042a53cd1bbfd5580ab0a91ea2d1d8f2f8c/LICENSE.md
    "uvicorn==0.40.0",

    # hf_transfer is used by vLLM for super fast downloads
    # Updated Tue Feb 24, 2026 with hf_transfer==0.1.9
    # License: Apache 2.0 https://github.com/huggingface/hf_transfer/blob/51499cc4ff0fe218082e13f27881a06811913751/LICENSE
    "hf_transfer",
]

# We use an older version of vllm on Macs since that is the latest version pip-installable. We may need to version tests later on.
if platform == "darwin":
    dependencies.append("vllm==0.11.0")
else:
    dependencies.append("vllm==0.33.0")
    # Pin flashinfer to the exact version vllm 0.33.0 requires — pre-compiled CUDA kernels,
    # avoids JIT compilation on first generation. Must stay in sync with pyproject.toml [vllm].
    # Updated Mon Dec 14, 2026 with flashinfer-python==0.7.2.post1
    # License: Apache 2.0 https://github.com/flashinfer-ai/flashinfer/blob/57ba7eeb7ea3003a2d6ad5d9a057c4f952709bac/LICENSE
    dependencies.append("flashinfer-python==0.7.2.post1")
    # flashinfer compiles kernels at runtime with the first nvcc it finds, and a venv nvcc must match the CUDA headers
    # torch installs. Unpinned nvcc requirements from vLLM's dependencies otherwise pull the newest wheel: 13.5.79
    # puts nvcc on the venv's PATH, against torch cu132's 13.2 headers. cuda-toolkit's nvcc extra keeps nvcc on the
    # toolkit release that torch's CUDA build pins.
    # torch already requires cuda-toolkit and its nvcc wheels are already installed, so this adds no new package.
    # License: NVIDIA proprietary (CUDA Toolkit EULA) https://docs.nvidia.com/cuda/eula/index.html
    dependencies.append("cuda-toolkit[nvcc]")


setuptools.setup(install_requires=dependencies)
