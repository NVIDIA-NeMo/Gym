# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Run the configured Gym agent inside the sandbox."""

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, "/nemo_gym_mount")
agent_deps_dir = os.environ.get("NV_AGENT_DEPS_DIR", "/agent_deps_mount")
os.environ["PATH"] = f"{agent_deps_dir}/bin:" + os.environ.get("PATH", "")
agent_home = Path(os.environ.get("NV_AGENT_HOME", "/code/.home"))
os.environ["HOME"] = str(agent_home)
os.environ["XDG_CACHE_HOME"] = str(agent_home / ".cache")
os.environ["XDG_CONFIG_HOME"] = str(agent_home / ".config")
os.environ["XDG_DATA_HOME"] = str(agent_home / ".local" / "share")
agent_home.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # CVDP exposes these project directories even for generation tasks with no
    # starting RTL. Creating them does not add any reference solution content.
    for directory in ("rtl", "verif", "docs", "rundir"):
        Path(directory).mkdir(exist_ok=True)
    model_url = os.environ.get("NV_MODEL_URL", "")
    model_name = os.environ["NV_MODEL_NAME"]
    traj_dir = os.environ.get("NV_TRAJ_DIR", "/trajectories_mount")
    instruction = Path(traj_dir, "instruction.txt").read_text()
    system = os.environ.get("NV_SYSTEM_PROMPT", "") or None
    agent_kwargs = json.loads(os.environ.get("NV_AGENT_KWARGS", "{}"))
    sampling = json.loads(os.environ.get("NV_SAMPLING", "{}"))

    agent_module = os.environ["NV_AGENT_MODULE"]
    agent_class = os.environ["NV_AGENT_CLASS"]
    agent_cfg_class = os.environ["NV_AGENT_CFG_CLASS"]

    try:
        from nemo_gym.client import ServerClient
        from nemo_gym.config import ModelServerRef, ResourcesServerRef
        from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymResponseCreateParamsNonStreaming
    except ModuleNotFoundError as exc:
        # This runs against the nemo-gym the sandbox image installed, which can predate the package
        # reorganization (#5166). A missing dependency other than nemo_gym still fails here.
        if not (exc.name or "").startswith("nemo_gym."):
            raise
        from nemo_gym.config_types import ModelServerRef, ResourcesServerRef  # path before nemo_gym 0.8.0
        from nemo_gym.openai_utils import (
            NeMoGymEasyInputMessage,
            NeMoGymResponseCreateParamsNonStreaming,
        )  # path before nemo_gym 0.8.0
        from nemo_gym.server_utils import ServerClient  # path before nemo_gym 0.8.0

    module = importlib.import_module(agent_module)
    AgentClass = getattr(module, agent_class)
    AgentConfigClass = getattr(module, agent_cfg_class)

    mock_client = ServerClient.model_construct(global_config_dict={})
    mock_client._build_server_base_url = lambda cfg: model_url

    cfg_sampling = {k: v for k, v in sampling.items() if k in AgentConfigClass.model_fields}

    model_server = ModelServerRef(name=model_name, type="responses_api_models") if model_url else None
    config = AgentConfigClass(
        host="0.0.0.0",
        port=0,
        name=agent_class.lower(),
        entrypoint="app.py",
        model_server=model_server,
        resources_server=ResourcesServerRef(name="in_sandbox", type="resources_servers"),
        **{**cfg_sampling, **agent_kwargs},
    )
    agent = AgentClass(config=config, server_client=mock_client)

    if model_url:
        if hasattr(agent, "_resolve_model_base_url"):
            v1 = model_url if model_url.endswith("/v1") else model_url + "/v1"
            agent._resolve_model_base_url = lambda: v1
        if hasattr(agent, "resolve_model_base_url"):
            v1 = model_url if model_url.endswith("/v1") else model_url + "/v1"
            # Hermes resolves its compression URL with ``trained=False``. A parent that predates
            # NV_UNTRAINED_MODEL_URL passes only the run URL.
            untrained = os.environ.get("NV_UNTRAINED_MODEL_URL") or model_url
            untrained_v1 = untrained if untrained.endswith("/v1") else untrained + "/v1"
            object.__setattr__(
                agent,
                "resolve_model_base_url",
                lambda *args, trained=True, **kwargs: v1 if trained else untrained_v1,
            )
        if hasattr(agent, "_resolve_base_url"):
            agent._resolve_base_url = lambda: model_url

    messages = [NeMoGymEasyInputMessage(role="user", content=instruction)]
    if system:
        messages.insert(0, NeMoGymEasyInputMessage(role="system", content=system))
    body = NeMoGymResponseCreateParamsNonStreaming(input=messages, model=model_name, **sampling)

    request = SimpleNamespace(path_params={})
    response = asyncio.run(agent.responses(request=request, body=body))
    Path(traj_dir, "response.json").write_text(response.model_dump_json())
    print(f"agent finished: {len(response.output)} output items", flush=True)


if __name__ == "__main__":
    main()
