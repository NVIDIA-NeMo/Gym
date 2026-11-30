# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The moldraft server end to end, on Gym's local provider (box commands on this host) or, with
MOLDRAFT_OSB_PROVIDER naming a provider yaml, in real OpenSandbox boxes from MOLDRAFT_IMAGE.

Needs the prepared MolDraft data in MOLDRAFT_DATA_DIR, and for the local provider the box tools on PATH (xtb, and a
python with MAPPA, ase and matplotlib), else skipped.
"""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import NeMoGymResponse
from resources_servers.moldraft.app import (
    BashRequest,
    ConstraintXtbRequest,
    MolDraftConfig,
    MolDraftResourcesServer,
    MolDraftSeedRequest,
    MolDraftVerifyRequest,
    PngRequest,
    ViewMoleculeRequest,
)


DATA = os.environ.get("MOLDRAFT_DATA_DIR", "")
OSB = os.environ.get("MOLDRAFT_OSB_PROVIDER", "")
pytestmark = pytest.mark.skipif(not (DATA and (OSB or shutil.which("xtb"))), reason="needs the data and a box")
META = {
    "case_id": "mol_0001",
    "name": "np_cholesterol",
    "png": "data/png/np_cholesterol.png",
    "png_name": "mol_0001.png",
    "reference": "data/xyz/np_cholesterol.xyz",
    "charge": 0,
    "uhf": 0,
}


def _server(tmp_path: Path, **overrides) -> MolDraftResourcesServer:
    if OSB:
        box = {
            "sandbox_provider": OmegaConf.to_container(OmegaConf.load(OSB), resolve=True)["sandbox"],
            "image": os.environ["MOLDRAFT_IMAGE"],
            "sandbox_spec": {
                "ttl_s": 3600,
                "ready_timeout_s": 2400,
                "resources": {"cpu": 4, "memory_mib": 16384},
                "provider_options": {
                    "network_policy": {"defaultAction": "deny", "egress": []},
                },
            },
        }
    else:
        box = {
            "sandbox_provider": {"local": {"workspace_root": str(tmp_path / "local")}},
            "image": "local",
            "workspace_dir": str(tmp_path / "workspace"),
        }
    config = MolDraftConfig(host="0.0.0.0", port=8080, entrypoint="", name="", data_dir=DATA, **box, **overrides)
    return MolDraftResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


REQ = SimpleNamespace(session={SESSION_ID_KEY: "s1"})


async def _verify(server):
    response = NeMoGymResponse.model_validate(
        {
            "id": "r",
            "created_at": 0,
            "model": "m",
            "object": "response",
            "output": [],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    body = MolDraftVerifyRequest(responses_create_params={"input": "q"}, response=response, verifier_metadata=META)
    return await server.verify(REQ, body)


async def _bash(server, command):
    return (await server.bash_kernel(REQ, BashRequest(command=command))).body.decode()


async def test_tools_and_a_passing_answer(tmp_path: Path) -> None:
    server = _server(tmp_path)
    await server.seed_session(REQ, MolDraftSeedRequest(verifier_metadata=META))
    image = json.loads((await server.view_png_file(REQ, PngRequest(png_file_relative_path="mol_0001.png"))).body)
    assert image["text"] == "[image]" and image["images"][0].startswith("data:image/png;base64,")
    assert "mol_0001.png" in await _bash(server, "ls")
    missing = (await server.view_png_file(REQ, PngRequest(png_file_relative_path="nope.png"))).body.decode()
    assert missing.startswith("Error: FileNotFoundError('PNG file not found:")
    reference = (Path(DATA) / META["reference"]).read_bytes()
    await server._put(server._episodes["s1"].box, reference, server._path("answer.xyz"))
    view = json.loads(
        (
            await server.view_molecule(
                REQ,
                ViewMoleculeRequest(
                    xyz_file_relative_path="answer.xyz", left_right_deg=30, up_down_deg=0, reset_view=True
                ),
            )
        ).body
    )
    assert view["images"][0].startswith("data:image/png;base64,")
    opt = json.loads(
        (
            await server.constraint_xtb(
                REQ,
                ConstraintXtbRequest(
                    input_xyz="answer.xyz",
                    output_xyz="opt/answer_opt.xyz",
                    force_constant=0.5,
                    distance_constraints=[{"atoms": [0, 1], "value": 1.54}],
                ),
            )
        ).body
    )
    assert opt["return_code"] == 0 and opt["output_xyz"].endswith("opt/answer_opt.xyz"), opt
    outside = json.loads(
        (await server.constraint_xtb(REQ, ConstraintXtbRequest(input_xyz="/tmp/x.xyz", output_xyz="y.xyz"))).body
    )
    assert outside["error"].startswith("Security violation")
    result = await _verify(server)
    assert result.reward == 1.0 and result.flag == "ok", result.verification


async def test_no_answer_and_timeout(tmp_path: Path) -> None:
    server = _server(tmp_path, bash_timeout_s=2)
    await server.seed_session(REQ, MolDraftSeedRequest(verifier_metadata=META))
    assert await _bash(server, "sleep 10") == "[TIMEOUT]"
    result = await _verify(server)
    assert result.reward == 0.0 and result.flag == "no_answer"
