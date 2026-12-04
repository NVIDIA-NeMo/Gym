# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Optional

from pydantic import BeforeValidator, Field, model_validator

from nemo_gym.config import EnvironmentServerRef, ModelServerRef
from nemo_gym.sandbox import SandboxConfig
from nemo_gym.server_runtime import BaseResourcesServerConfig
from resources_servers.video_mcqa.sandbox_image.video_tools.contract import ToolConfig, ToolSettings


CACHE_DIR = "/tmp/video-mcqa/index"


def _sandbox_directory(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("must be an absolute sandbox directory other than /")
    path = PurePosixPath(value)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError("must be an absolute sandbox directory other than /")
    return value


SandboxDirectory = Annotated[str, BeforeValidator(_sandbox_directory)]


class VideoSandboxImageConfig(SandboxConfig):
    # An OCI image built from sandbox_image/Dockerfile: the sandbox of a row with a video_binding.
    image: Optional[str] = None


class VideoSandboxServerConfig(BaseResourcesServerConfig):
    """The agentic setting's sandbox. Without ``sandbox_provider`` the server lends none."""

    workspace_environment: EnvironmentServerRef | None = None
    resources_name: str | None = None
    legacy_resources_class: str | None = None
    sandbox_provider: Optional[str] = None
    sandbox_config: VideoSandboxImageConfig = Field(default_factory=VideoSandboxImageConfig)
    # OpenCode's working directory (WORKDIR of the image), inside sandbox_media_root so that the tools can read the
    # files the model writes there.
    sandbox_workdir: SandboxDirectory = "/testbed/work"
    # The tools' workspace: a row's video goes to sandbox_media_root/<video_binding.sandbox_path>.
    sandbox_media_root: SandboxDirectory = "/testbed"
    # model_only: the sandbox reaches only sandbox_model_server's host. inherit keeps the provider's network.
    sandbox_network_access: Literal["inherit", "model_only"] = "inherit"
    sandbox_model_server: Optional[ModelServerRef] = None
    # Host directories a row's video_binding.source and preloaded_media.files must be in; a seed reads no other file.
    # A relative root, like a relative source, starts at the Gym repository root.
    video_roots: list[Path] = Field(default_factory=list)
    # The images of rows with preloaded_media, by the name in the row's preloaded_media.image: images built from
    # sandbox_image/Dockerfile with the media added. A row whose name maps to no image is refused.
    sandbox_preloaded_images: dict[str, Optional[str]] = Field(default_factory=dict)
    # The video tools' frame profile (the model's grid, 28 pixels by default), limits and timeout.
    video_tools: ToolSettings = Field(default_factory=ToolSettings)
    # Seconds for the video's upload and for the seed check in the sandbox.
    video_upload_timeout_seconds: float = Field(default=900, gt=0)
    seed_check_timeout_seconds: float = Field(default=300, gt=0)

    @model_validator(mode="after")
    def lending_settings(self) -> "VideoSandboxServerConfig":
        if self.sandbox_provider is None:
            if self.sandbox_network_access != "inherit":
                raise ValueError("sandbox_network_access applies to a lent sandbox; set sandbox_provider")
            return self
        if not self.sandbox_config.image and not any(self.sandbox_preloaded_images.values()):
            raise ValueError(
                "Set sandbox_config.image to an image built from resources_servers/video_mcqa/sandbox_image, or "
                "sandbox_preloaded_images to such images with the rows' media added"
            )
        if not self.video_roots:
            raise ValueError("Set video_roots, the host directories of the videos that rows name")
        if not PurePosixPath(self.sandbox_workdir).is_relative_to(self.sandbox_media_root):
            raise ValueError("sandbox_workdir must be inside sandbox_media_root")
        self.tool_config()
        return self

    def tool_config(self) -> ToolConfig:
        """The tools.json that each seed writes to the sandbox."""
        return ToolConfig(workspace_root=self.sandbox_media_root, cache_dir=CACHE_DIR, **self.video_tools.model_dump())
