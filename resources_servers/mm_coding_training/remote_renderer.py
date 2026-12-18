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
"""Fresh remote execution for each answer; references and judge credentials stay on the server."""

import asyncio
import base64
import io
import shlex
import tempfile
from pathlib import Path

from PIL import Image

from nemo_gym.sandbox import AsyncSandbox, SandboxSpec


LANGUAGES = {
    "chart2code": ("python", "answer.py"),
    "mmsvg_img2svg": ("svg", "answer.svg"),
    "mmsvg_text2svg": ("svg", "answer.svg"),
    "image2struct_latex": ("latex", "answer.tex"),
    "design2code_full": ("html", "answer.html"),
}
MAX_IMAGE_BYTES = 32 * 1024 * 1024


class RendererSetupError(RuntimeError):
    """The pinned renderer image did not pass its dependency preflight."""


class ImageSizeError(ValueError):
    """An image exceeds the verifier's documented measurement budget."""


def image_uri(data: bytes) -> str:
    """Validate a bounded renderer/reference image before including it in a judge request."""
    if not data:
        raise ValueError("Image is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageSizeError("Image exceeds 32 MiB")
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 32_000_000:
            raise ImageSizeError("Image exceeds 32 million pixels")
        if image.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Unsupported image")
        mime = Image.MIME[image.format]
        image.verify()
    return f"data:{mime};base64," + base64.b64encode(data).decode()


class RemoteRenderer:
    """Execute the pinned renderer through Gym's provider-neutral sandbox API."""

    def __init__(self, provider: dict, spec: SandboxSpec, *, execution_timeout: float, ready_timeout: float) -> None:
        self.provider = provider
        self.spec = spec
        self.execution_timeout = execution_timeout
        self.ready_timeout = ready_timeout

    async def render(self, benchmark: str, source: str) -> bytes | None:
        """Return validated PNG bytes, or None only for a measured candidate execution failure."""
        artifact = LANGUAGES[benchmark][1]
        spec = SandboxSpec(
            image=self.spec.image,
            ttl_s=self.spec.ttl_s,
            ready_timeout_s=self.ready_timeout,
            workdir="/workspace",
            env={"MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"},
            resources=self.spec.resources,
            metadata=self.spec.metadata,
            provider_options=self.spec.provider_options,
            files={
                "/workspace/renderer.py": Path(__file__).with_name("renderer.py").read_text(),
                f"/workspace/{artifact}": source,
            },
        )
        sandbox = AsyncSandbox(self.provider, spec)
        try:
            await sandbox.start()
            setup = await sandbox.exec("python /workspace/renderer.py --check", timeout_s=60)
            if setup.error_type is not None or setup.return_code != 0:
                raise RendererSetupError("Renderer image failed its dependency preflight")
            command = shlex.join(["python", "/workspace/renderer.py", benchmark, artifact, "render.png"])
            result = await sandbox.exec(command, cwd="/workspace", timeout_s=self.execution_timeout)
            if result.error_type is not None:
                raise RuntimeError(f"Renderer execution was inconclusive ({result.error_type})")
            if result.return_code is None or result.return_code < 0 or result.return_code in {137, 139, 143}:
                raise RuntimeError("Renderer has no measured exit or an unknown-cause signal exit")
            if result.return_code != 0:
                return None
            with tempfile.TemporaryDirectory(prefix="mm-coding-render-") as directory:
                output = Path(directory) / "render.png"
                await sandbox.download("/workspace/render.png", output)
                data = output.read_bytes()
                try:
                    image_uri(data)
                except (ImageSizeError, Image.DecompressionBombError):
                    # Only a successfully executed and downloaded candidate render reaches here. Reference size
                    # errors and provider/dependency failures remain inconclusive; these measured limits do not.
                    return None
                return data
        except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as error:
            raise RuntimeError("Remote renderer could not produce a valid measurement") from error
        finally:
            # The stop is shielded from a client disconnect and bounded in time by AsyncSandbox.stop itself.
            await sandbox.stop()
