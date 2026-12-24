# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Configuration of local_nemo_asr_model."""

from typing import Literal, Optional

from pydantic import Field

from responses_api_models.audio_transcription_model.app import AudioTranscriptionModelConfig


class LocalNeMoASRModelConfig(AudioTranscriptionModelConfig):
    # Set after the launched server is up. Set it in the config to use an already running server instead.
    base_url: Optional[str] = None

    # `model` (inherited) is a Hugging Face model id or URL, a local .nemo file, or a folder holding one .nemo file.
    # It is also the model name the server answers to.
    # Hugging Face revision (branch, tag or commit) of the model; None = main.
    model_revision: Optional[str] = None
    # Hugging Face home for the download; None = $HF_HOME (Gym sets it to <Gym>/cache/huggingface unless you set it).
    hf_home: Optional[str] = None

    # Streaming inference settings, as in NeMo's speech_to_text_cache_aware_streaming_infer.py.
    # [left, right] attention context in encoder frames; [56, 3] = 320 ms chunks. None = the model's default.
    att_context_size: Optional[list[int]] = Field(default_factory=lambda: [56, 3])
    amp: bool = True
    amp_dtype: Literal["float16", "bfloat16"] = "float16"
    # Strip the <xx-XX> language tag the model appends to each transcript.
    strip_lang_tags: bool = True
    matmul_precision: Literal["highest", "high", "medium"] = "high"

    # Server-side batching: clips of one language are batched up to max_batch_size, waiting at most max_wait_ms.
    max_batch_size: int = Field(default=128, gt=0)
    max_wait_ms: float = Field(default=50.0, ge=0)

    # Wait for the launched server to answer `/v1/models` at startup. None (default) waits for as long as the server's
    # process is running (the first run downloads the checkpoint). A number of seconds makes startup fail with a
    # TimeoutError if the server is not ready by then.
    server_ready_timeout_seconds: Optional[float] = Field(default=None, gt=0)
    debug: bool = False
