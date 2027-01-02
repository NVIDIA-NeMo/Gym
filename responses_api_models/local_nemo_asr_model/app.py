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
"""Model server that launches a NeMo cache-aware streaming ASR model on a local GPU and transcribes through it.

Given only a model (a Hugging Face id or URL such as `nvidia/nemotron-3.5-asr-streaming-0.6b`, or a local `.nemo`
file), it starts `nemo_asr_server.py` as a child process on the GPU, which downloads and loads the checkpoint, waits
for it, and then serves rollouts as `audio_transcription_model` does, by sending each row's audio to the child's
`/v1/audio/transcriptions`. No Ray: one small model on one GPU needs no cluster scheduler.
"""

import atexit
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from typing import Optional

import requests
from requests.exceptions import ConnectionError, Timeout

from nemo_gym.config import DISALLOWED_PORTS_KEY_NAME, find_open_port, get_global_config_dict, get_hf_token
from nemo_gym.utils import get_within_deadline
from responses_api_models.audio_transcription_model.app import AudioTranscriptionModel
from responses_api_models.local_nemo_asr_model.server_config import LocalNeMoASRModelConfig


SERVER_SCRIPT = Path(__file__).with_name("nemo_asr_server.py")


class LocalNeMoASRModel(AudioTranscriptionModel):
    # Gym reads this from this file's source to decide whether to start Ray; this server does not use Ray.
    ray_enabled = False
    config: LocalNeMoASRModelConfig

    _nemo_process: Optional[subprocess.Popen] = None

    def setup_webserver(self):
        print("Starting the NeMo ASR server. The first run downloads the checkpoint, which takes a few minutes...")
        self.start_nemo_asr_server()
        return super().setup_webserver()

    def _server_command(self, port: int) -> list[str]:
        """Command line of `nemo_asr_server.py`, run with this server's interpreter (its venv has NeMo)."""
        config = self.config
        model = config.model
        local = Path(model).expanduser()
        if local.exists():
            model = str(local.resolve())
        command = [
            sys.executable,
            str(SERVER_SCRIPT),
            "--model",
            model,
            "--served-model-name",
            config.model,  # The name the requests carry.
            "--host",
            "127.0.0.1",  # Only this process talks to it.
            "--port",
            str(port),
            "--max-batch-size",
            str(config.max_batch_size),
            "--max-wait-ms",
            str(config.max_wait_ms),
            "--amp-dtype",
            config.amp_dtype,
            "--matmul-precision",
            config.matmul_precision,
            "--device",
            "cuda:0",  # The first visible GPU; choose another with CUDA_VISIBLE_DEVICES.
            "--parent-pid",
            str(os.getpid()),
        ]
        if config.model_revision:
            command += ["--revision", config.model_revision]
        if config.att_context_size is not None:
            command += ["--att-context-size", *(str(frames) for frames in config.att_context_size)]
        if not config.amp:
            command.append("--no-amp")
        if not config.strip_lang_tags:
            command.append("--keep-lang-tags")
        return command

    def _server_env(self) -> dict[str, str]:
        env = dict(os.environ)
        # NeMo comes from this server's venv only; nothing from the caller's PYTHONPATH (for example another apex).
        env.pop("PYTHONPATH", None)
        env["PYTHONUNBUFFERED"] = "1"  # Server logs reach Gym's log as they are written.
        if self.config.hf_home:
            env["HF_HOME"] = self.config.hf_home
        maybe_hf_token = get_hf_token()
        if maybe_hf_token:
            env["HF_TOKEN"] = maybe_hf_token
        return env

    def start_nemo_asr_server(self) -> None:
        # If base_url is already set, skip the local launch and use that server.
        if self.config.base_url:
            print(f"External base_url configured: {self.config.base_url}. Skipping local NeMo ASR launch.")
            return

        timeout_s = self.config.server_ready_timeout_seconds
        deadline = None if timeout_s is None else monotonic() + timeout_s

        port = find_open_port(disallowed_ports=get_global_config_dict()[DISALLOWED_PORTS_KEY_NAME])
        command = self._server_command(port)
        if self.config.debug:
            print(f"NeMo ASR server command: {command}")
        # Same process group as this server, so Gym's shutdown of this server stops the child too.
        self._nemo_process = subprocess.Popen(command, env=self._server_env())
        atexit.register(self.stop_nemo_asr_server)

        self.config.base_url = f"http://127.0.0.1:{port}/v1"
        self.await_server_ready(deadline)

    def stop_nemo_asr_server(self) -> None:
        process = self._nemo_process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    def _startup_timeout_error(self) -> TimeoutError:
        self.stop_nemo_asr_server()
        return TimeoutError(
            f"{self.config.name} LocalNeMoASRModel server was not ready within "
            f"{self.config.server_ready_timeout_seconds} s"
        )

    def await_server_ready(self, deadline: float | None = None) -> None:
        """Wait until the launched server answers `/v1/models`, or it exits, or `deadline` passes."""

        def remaining_s() -> float | None:
            return None if deadline is None else deadline - monotonic()

        url = f"{self.config.base_url}/models"
        poll_count = 0
        while True:
            exit_code = self._nemo_process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"{self.config.name} LocalNeMoASRModel server exited with code {exit_code} during startup, "
                    "see the error logs above!"
                )
            remaining = remaining_s()
            if remaining is not None and remaining <= 0:
                raise self._startup_timeout_error()
            try:
                if remaining is None:
                    requests.get(url, timeout=10)
                else:
                    try:
                        get_within_deadline(
                            url, timeout_s=remaining, read_timeout_s=min(10.0, remaining), read_body=False
                        )
                    except TimeoutError:
                        raise self._startup_timeout_error() from None
                print(f"{self.config.name} LocalNeMoASRModel server is ready at {self.config.base_url}")
                return
            except (ConnectionError, Timeout):
                if poll_count % 10 == 0:  # Print every 30 s
                    print(f"Waiting for {self.config.name} LocalNeMoASRModel server to spin up...")
                poll_count += 1
                remaining = remaining_s()
                sleep(3 if remaining is None else max(0.0, min(3, remaining)))


if __name__ == "__main__":
    LocalNeMoASRModel.run_webserver()
