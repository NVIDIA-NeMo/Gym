# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MolDraft server tests on in-memory sandboxes: no command runs on the host or in a real sandbox."""

import asyncio
import base64
import json
import re
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import ToolOutputImage
from nemo_gym.server_runtime import ResourcesSeedRejectedError
from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.moldraft import app as moldraft_app
from resources_servers.moldraft.app import (
    VERIFIER_FIXTURE,
    BashRequest,
    ConstraintXtbRequest,
    MolDraftSeedRequest,
    PngRequest,
    UnboxedAgentLoopError,
    ViewMoleculeRequest,
    check_isolated_provider,
    xcontrol,
)
from resources_servers.moldraft.cases import MolDraftTask
from resources_servers.moldraft.verifier_fixture import (
    FIXTURE_DATA_DIR,
    ScriptedSandboxes,
    fixture_request_model,
    grader_reply,
    scripted_server,
)


REQUEST = SimpleNamespace(session={SESSION_ID_KEY: "s1"})
# The fixture copy's one registered case.
TASK = MolDraftTask(
    case_id="mol_0001",
    category="fixture",
    png="data/png/water.png",
    png_name="mol_0001.png",
    reference="data/xyz/water.xyz",
    charge=0,
    uhf=0,
)
ANSWER = b"3\nanswer\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n"
DENY_ALL = {"defaultAction": "deny", "egress": []}
VERIFIED_OPENSANDBOX = {
    "opensandbox": {
        "connection": {"domain": "https://sandbox.example", "tls_verify": True},
        "networking": {"enforces_network_policy": True},
    }
}
BOXED = "boxed-runtime-for-tests"


@pytest.fixture
def boxed_runtime(monkeypatch: pytest.MonkeyPatch) -> str:
    """Stand in for a future boxed agent runtime, so the tool implementations can be tested."""
    monkeypatch.setattr(moldraft_app, "BOXED_AGENT_RUNTIMES", frozenset({BOXED}))
    return BOXED


async def _seeded(provider: ScriptedSandboxes, task: MolDraftTask = TASK, **overrides):
    server = scripted_server(provider, **overrides)
    await server.seed_session(MolDraftSeedRequest(verifier_metadata=task), request=REQUEST)
    return server


async def _verify(server, task: MolDraftTask = TASK):
    body = fixture_request_model().model_validate(
        {
            "responses_create_params": {"input": "Build the molecule in mol_0001.png."},
            "response": {
                "id": "r",
                "created_at": 0,
                "model": "m",
                "object": "response",
                "output": [],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
            "verifier_metadata": task.model_dump(),
        }
    )
    return await server.verify(REQUEST, body)


def _text(response) -> str:
    return response.body.decode()


def _bash_reply(output: str, return_code: int = 0):
    """What the bash_kernel wrapper prints for a command whose whole output is ``output``."""

    def reply(files, command):
        return (f"{return_code} {len(output)}\n{output}", 0) if "bash -c" in command else ("", 0)

    return reply


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE, reward_range=(0.0, 1.0), higher_is_better=True, determinism="stochastic"
        )
    )


# ----- no agent loop may dispatch until a boxed runtime is supported -----


def test_no_boxed_agent_runtime_is_supported() -> None:
    assert moldraft_app.BOXED_AGENT_RUNTIMES == frozenset()


@pytest.mark.parametrize("runtime", [None, "simple_agent", "harness_agent"])
def test_startup_refuses_any_agent_runtime(runtime) -> None:
    server = scripted_server(ScriptedSandboxes(), agent_runtime=runtime)
    server.server_client.global_config_dict = {"sandbox": VERIFIED_OPENSANDBOX}
    with pytest.raises(UnboxedAgentLoopError, match="no supported boxed agent runtime"):
        server.check_sandbox_provider()


@pytest.mark.parametrize("runtime", [None, "simple_agent"])
async def test_an_unboxed_or_unnamed_loop_cannot_dispatch_a_tool(runtime) -> None:
    provider = ScriptedSandboxes(lambda files, command: ("0 0\n", 0))
    server = await _seeded(provider, agent_runtime=runtime)
    calls = [
        server.view_png_file(REQUEST, PngRequest(png_file_relative_path="mol_0001.png")),
        server.bash_kernel(REQUEST, BashRequest(command="echo hi")),
        server.view_molecule(
            REQUEST, ViewMoleculeRequest(xyz_file_relative_path="a.xyz", left_right_deg=0, up_down_deg=0)
        ),
        server.constraint_xtb(REQUEST, ConstraintXtbRequest(input_xyz="a.xyz", output_xyz="b.xyz")),
    ]
    for call in calls:
        with pytest.raises(HTTPException) as refused:
            await call
        assert refused.value.status_code == 403
    assert provider.commands == []
    assert server._episodes["s1"].tool_calls == 0


# ----- seeds bind to the registered, pinned case -----


@pytest.mark.parametrize(
    "change",
    [
        {"charge": 1},
        {"uhf": 2},
        {"category": "literature"},
        {"reference": "data/png/water.png"},
        {"png": "data/xyz/water.xyz"},
        {"png": "../../app.py"},
        {"png_name": "water.png"},
        {"case_id": "mol_0002"},
    ],
)
async def test_a_seed_that_differs_from_its_registered_case_is_refused_before_any_transfer(change) -> None:
    provider = ScriptedSandboxes()
    server = scripted_server(provider)
    with pytest.raises(ResourcesSeedRejectedError, match="does not match its registered MolDraft case"):
        await server.seed_session(
            MolDraftSeedRequest(verifier_metadata=TASK.model_copy(update=change)), request=REQUEST
        )
    assert provider.specs == {}


async def test_a_copy_that_differs_from_the_pins_is_refused() -> None:
    provider = ScriptedSandboxes()
    server = scripted_server(provider)
    server.config.source_sha256["data/descriptors.tsv"] = "0" * 64
    with pytest.raises(ResourcesSeedRejectedError, match="differs from MolDraft-data commit"):
        await server.seed_session(MolDraftSeedRequest(verifier_metadata=TASK), request=REQUEST)
    assert provider.specs == {}


async def test_agent_sandbox_gets_the_drawing_and_no_grading_data() -> None:
    provider = ScriptedSandboxes()
    await _seeded(provider)
    (spec,) = provider.specs.values()
    assert spec.provider_options["network_policy"] == DENY_ALL
    assert spec.files["/workspace/mol_0001.png"] == (FIXTURE_DATA_DIR / TASK.png).read_bytes()
    assert set(spec.files) == {"/workspace/mol_0001.png", "/tmp/.moldraft_render_xyz.py"}


# ----- tools, as a boxed runtime would dispatch them -----


async def test_tools_answer_from_the_agent_sandbox(boxed_runtime) -> None:
    provider = ScriptedSandboxes(_bash_reply("C1CCCCC1\n"))
    server = await _seeded(provider, agent_runtime=boxed_runtime)

    image = json.loads(_text(await server.view_png_file(REQUEST, PngRequest(png_file_relative_path="mol_0001.png"))))
    assert image["result"] == "[image]"
    (shown,) = [ToolOutputImage.model_validate(entry) for entry in image["tool_output_images"]]
    assert base64.b64decode(shown.data) == (FIXTURE_DATA_DIR / TASK.png).read_bytes()
    missing = _text(await server.view_png_file(REQUEST, PngRequest(png_file_relative_path="nope.png")))
    assert missing.startswith("Error: FileNotFoundError('PNG file not found: /workspace/nope.png')")

    assert _text(await server.bash_kernel(REQUEST, BashRequest(command="obabel -:'C1CCCCC1' -osmi"))) == "C1CCCCC1\n"
    view = ViewMoleculeRequest(xyz_file_relative_path="answer.xyz", left_right_deg=30, up_down_deg=0)
    assert (
        _text(await server.view_molecule(REQUEST, view))
        == "Error in view_molecule: XYZ file not found at: /workspace/answer.xyz"
    )
    outside = ConstraintXtbRequest(input_xyz="/etc/passwd", output_xyz="out.xyz")
    assert json.loads(_text(await server.constraint_xtb(REQUEST, outside)))["error"].startswith("Security violation")
    assert {sandbox_id for sandbox_id, _ in provider.commands} == {"scripted-1"}


async def test_long_bash_output_is_cut_inside_the_sandbox(boxed_runtime) -> None:
    def reply(files, command):
        cut = re.search(r"--moldraft-cut-[0-9a-f]+--", command).group(0)
        return f"0 1000\n{'a' * 10}{cut}\n{'b' * 10}", 0

    provider = ScriptedSandboxes(reply)
    server = await _seeded(provider, agent_runtime=boxed_runtime, bash_max_bytes=20)

    output = _text(await server.bash_kernel(REQUEST, BashRequest(command="yes")))

    assert output.startswith("a" * 10 + "\n\n[... OMITTED ~245 TOKENS ...]\n\n" + "b" * 10)
    (_, command), *_ = provider.commands
    assert '> "$out" 2>&1' in command and 'head -c 10 "$out"' in command and 'tail -c 10 "$out"' in command


async def test_bash_timeout_is_reported(boxed_runtime) -> None:
    provider = ScriptedSandboxes(_bash_reply("", return_code=124))
    server = await _seeded(provider, agent_runtime=boxed_runtime, bash_timeout_s=1)
    assert _text(await server.bash_kernel(REQUEST, BashRequest(command="sleep 10"))) == "[TIMEOUT]"


# ----- verification -----


async def test_grading_runs_in_a_fresh_sandbox_after_the_agent_sandbox_stops() -> None:
    provider = ScriptedSandboxes()
    server = await _seeded(provider)
    provider.files["scripted-1"]["/workspace/answer.xyz"] = ANSWER
    provider.reply = grader_reply({"flag": "wrong_stereo", "overall_pass": False, "verifier_error": False})

    result = await _verify(server)

    assert (result.reward, result.flag, result.mask_sample, result.evaluation_completed) == (
        0.0,
        "wrong_stereo",
        False,
        True,
    )
    assert result.failure_kind == "moldraft:wrong_stereo"
    grader = provider.specs["scripted-2"]
    assert grader.provider_options["network_policy"] == DENY_ALL
    assert grader.files["/workspace/answer.xyz"] == ANSWER
    assert grader.files["/workspace/reference.xyz"] == (FIXTURE_DATA_DIR / TASK.reference).read_bytes()
    assert (
        grader.files["/workspace/structure_verifier.py"]
        == (FIXTURE_DATA_DIR / "benchmark/structure_verifier.py").read_bytes()
    )
    assert provider.closed == ["scripted-1", "scripted-2"]
    assert not [
        command for sandbox_id, command in provider.commands if sandbox_id == "scripted-1" and "grade" in command
    ]


async def test_an_answer_over_the_limit_is_read_no_further_and_not_graded() -> None:
    provider = ScriptedSandboxes()
    server = await _seeded(provider, max_file_bytes=16)
    provider.files["scripted-1"]["/workspace/answer.xyz"] = ANSWER

    result = await _verify(server)

    assert (result.reward, result.flag, result.mask_sample) == (0.0, "no_answer", False)
    (_, read), *_ = provider.commands
    assert "head -c 17 -- /workspace/answer.xyz | base64 -w0" in read
    assert list(provider.specs) == ["scripted-1"]


async def test_inconclusive_grading_is_retried_then_masked_with_its_log() -> None:
    def reply(files, command):
        return ("xtb: SCF did not converge\n", 0) if command.startswith("tail -c") else ("", 1)

    provider = ScriptedSandboxes()
    server = await _seeded(provider, inconclusive_verification_retries=2)
    provider.files["scripted-1"]["/workspace/answer.xyz"] = ANSWER
    provider.reply = reply

    result = await _verify(server)

    assert (result.reward, result.mask_sample, result.evaluation_completed, result.failure_kind) == (
        0.0,
        True,
        False,
        "verifier_error",
    )
    assert "SCF did not converge" in result.failure_reason
    assert sorted(provider.closed) == ["scripted-1", "scripted-2", "scripted-3", "scripted-4"]


async def test_a_verifier_other_than_the_pinned_one_is_refused() -> None:
    provider = ScriptedSandboxes()
    server = await _seeded(provider)
    server.config.source_sha256["benchmark/structure_verifier.py"] = "0" * 64
    provider.files["scripted-1"]["/workspace/answer.xyz"] = ANSWER

    result = await _verify(server)

    assert (result.mask_sample, result.failure_kind) == (True, "verifier_error")
    assert list(provider.specs) == ["scripted-1"]


async def test_verify_of_another_case_than_the_seed_is_masked() -> None:
    provider = ScriptedSandboxes()
    server = await _seeded(provider)
    provider.files["scripted-1"]["/workspace/answer.xyz"] = ANSWER

    result = await _verify(server, TASK.model_copy(update={"charge": 1}))

    assert (result.mask_sample, result.failure_kind) == (True, "verifier_error")
    assert list(provider.specs) == ["scripted-1"]


async def test_verify_without_a_seeded_session_is_masked() -> None:
    result = await _verify(scripted_server(ScriptedSandboxes()))
    assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, True, "session_lost")


# ----- provider and configuration -----


@pytest.mark.parametrize(
    ("provider_config", "message"),
    [
        ({"local": {}}, "only on OpenSandbox"),
        ({"docker": {}}, "only on OpenSandbox"),
        (
            {"opensandbox": {"connection": {"domain": "sandbox.example", "protocol": "http", "tls_verify": True}}},
            "https",
        ),
        ({"opensandbox": {"connection": {"domain": "https://sandbox.example", "tls_verify": False}}}, "tls_verify"),
        ({"opensandbox": {"connection": {"domain": "https://sandbox.example", "tls_verify": True}}}, "packet level"),
    ],
)
def test_providers_without_verified_isolation_are_refused(provider_config, message) -> None:
    with pytest.raises(ValueError, match=message):
        check_isolated_provider(provider_config)


def test_startup_with_a_boxed_runtime_still_needs_verified_opensandbox(boxed_runtime) -> None:
    server = scripted_server(ScriptedSandboxes(), agent_runtime=boxed_runtime)
    server.server_client.global_config_dict = {"sandbox": VERIFIED_OPENSANDBOX}
    server.check_sandbox_provider()
    server.server_client.global_config_dict = {"sandbox": {"local": {}}}
    with pytest.raises(ValueError, match="only on OpenSandbox"):
        server.check_sandbox_provider()


def test_sandbox_blocks_must_have_no_network() -> None:
    with pytest.raises(ValidationError, match="no_network"):
        scripted_server(ScriptedSandboxes(), agent_sandbox={"network": "inherit", "ttl_s": 60})
    with pytest.raises(ValidationError, match="absolute"):
        scripted_server(ScriptedSandboxes(), data_dir="relative/dir")


def test_xcontrol_numbers_atoms_from_one() -> None:
    body = ConstraintXtbRequest(
        input_xyz="a.xyz",
        output_xyz="b.xyz",
        force_constant=0.5,
        distance_constraints=[{"atoms": [0, 1], "value": 1.5}],
        dihedral_constraints=[{"atoms": [0, 1, 2, 3], "value": 180.0}],
    )
    assert (
        xcontrol(body)
        == "$constrain\n  force constant=0.5\n  distance: 1, 2, 1.5\n  dihedral: 1, 2, 3, 4, 180.0\n$end\n"
    )
