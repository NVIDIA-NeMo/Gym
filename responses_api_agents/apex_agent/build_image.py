# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned Archipelago SIF before the first ``gym env start`` or ``gym eval run``.

The resources server converts documents inside this image and refuses to start until it exists, and the agent runs
every world in it. On a fresh checkout, run once from the repository root, on a host with docker and apptainer:

    python -m responses_api_agents.apex_agent.build_image

It does nothing when the image already exists. The image path and the pinned Archipelago source come from
``configs/apex_agent.yaml``, so it builds exactly what the agent would build on its first rollout.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from omegaconf import OmegaConf

from nemo_gym import PARENT_DIR
from responses_api_agents.apex_agent.runtime_setup import ApexImageBuildConfig, resolve_image


AGENT_DIR = Path(__file__).parent
CONFIG_PATH = AGENT_DIR / "configs" / "apex_agent.yaml"


def default_image_settings(config_path: Path = CONFIG_PATH) -> tuple[str, ApexImageBuildConfig]:
    """The image reference and pinned build source the shipped agent config resolves to without overrides."""
    config = OmegaConf.load(config_path)
    agent = config.apex_agent.responses_api_agents.apex_agent
    build = ApexImageBuildConfig.model_validate(OmegaConf.to_container(agent.image_build, resolve=True))
    return str(agent.image), build


def build_image(
    *,
    image: str | None = None,
    source_root: str | None = None,
    config_path: Path = CONFIG_PATH,
) -> str:
    """Resolve the configured image, building the pinned SIF when it is a local path that does not exist yet."""
    default_image, build = default_image_settings(config_path)
    build = build.model_copy(update={"enabled": True, **({"source_root": source_root} if source_root else {})})
    return resolve_image(
        agent_dir=AGENT_DIR,
        parent_dir=PARENT_DIR,
        image=image or default_image,
        image_build=build,
        # Only the Apptainer provider runs a local SIF, which is what this command builds.
        sandbox_provider={"apptainer": {}},
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--image",
        help="SIF path to build (default: the agent config's image); set apex_agents_image to the same path",
    )
    parser.add_argument("--source-root", help="Local Archipelago checkout that contains the pinned revision")
    args = parser.parse_args(argv)
    print(f"Archipelago image ready: {build_image(image=args.image, source_root=args.source_root)}")


if __name__ == "__main__":
    main()
