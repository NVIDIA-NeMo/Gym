# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Empty-reply auto-nudge retries in OpenCode sandbox sessions and Ember benchmark defaults."""

import json
import shlex
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from responses_api_agents.opencode_agent.continuation import empty_reply_session_id
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401


def _cleanup(*, return_code: int = 0, timed_out: bool = False, cleanup_confirmed: bool = True) -> dict:
    return {
        "return_code": return_code,
        "timed_out": timed_out,
        "cleanup_confirmed": cleanup_confirmed,
        "error": None,
    }


def _export(
    *,
    finish: str | None = "length",
    parts: list[dict] | None = None,
    error: dict | None = None,
    session_id: str | None = "ses_123",
) -> dict:
    info: dict = {"role": "assistant", "finish": finish, "time": {"completed": 100}}
    if error is not None:
        info["error"] = error
    return {
        "session_id": session_id,
        "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Do the task"}]},
            {"info": info, "parts": parts if parts is not None else [{"type": "reasoning", "text": "long thought"}]},
        ],
    }


def test_empty_reply_session_id_detects_hollow_length_and_stop_turns() -> None:
    assert empty_reply_session_id(_export(finish="length"), cleanup=_cleanup()) == "ses_123"
    assert (
        empty_reply_session_id(
            _export(finish="stop", parts=[{"type": "reasoning", "text": "hmm"}, {"type": "text", "text": "   \n "}]),
            cleanup=_cleanup(),
        )
        == "ses_123"
    )


def test_empty_reply_session_id_ignores_valid_or_failed_turns() -> None:
    assert (
        empty_reply_session_id(
            _export(finish="stop", parts=[{"type": "text", "text": "Done."}]),
            cleanup=_cleanup(),
        )
        is None
    )
    assert (
        empty_reply_session_id(
            _export(finish="stop", parts=[{"type": "tool", "callID": "c1", "state": {"status": "completed"}}]),
            cleanup=_cleanup(),
        )
        is None
    )
    assert empty_reply_session_id(_export(finish="content-filter"), cleanup=_cleanup()) is None
    assert empty_reply_session_id(_export(finish="length", error={"name": "APIError"}), cleanup=_cleanup()) is None
    assert empty_reply_session_id(_export(finish="length"), cleanup=_cleanup(return_code=1)) is None
    assert empty_reply_session_id(_export(finish="length"), cleanup=_cleanup(timed_out=True)) is None
    assert empty_reply_session_id(_export(finish="length"), cleanup=_cleanup(cleanup_confirmed=False)) is None
    assert empty_reply_session_id(_export(finish="length", session_id=""), cleanup=_cleanup()) is None


def _install_scripted_runner(sandbox, tmp_path: Path, turns: list[tuple[str, list[dict]]]) -> list[dict]:
    """Script each OpenCode launch with (finish, assistant_parts) in a shared SQLite session store."""
    database = tmp_path / "session.db"
    with sqlite3.connect(database) as con:
        con.executescript(
            """
            create table session(id text, parent_id text, time_created integer);
            create table message(id text, session_id text, data text, time_created integer);
            create table part(id text, message_id text, session_id text, data text, time_created integer);
            insert into session values('opencode-session', null, 0);
            """
        )
    payloads: list[dict] = []
    messages: list[dict] = []
    usage_messages: list[dict] = []

    async def launch(**kwargs):
        runner_params = next(arg for arg in shlex.split(kwargs["command"]) if arg.endswith("/params.sh"))
        directory = runner_params.removesuffix("/params.sh")
        payload = sandbox.params(directory) | {"directory": directory}
        payloads.append(payload)
        index = len(payloads) - 1
        finish, parts = turns[min(index, len(turns) - 1)]
        sandbox.directory = directory
        sandbox.files[f"{directory}/task-environment.ready"] = "ready\n"
        sandbox.files[f"{directory}/stderr.log"] = ""
        info = {
            "role": "assistant",
            "finish": finish,
            "time": {"completed": 20 + index},
            "tokens": {"input": 10, "output": 5, "reasoning": 4, "cache": {"read": 0}},
        }
        user_id, assistant_id = f"u{index}", f"a{index}"
        with sqlite3.connect(database) as con:
            con.execute(
                "insert into message values(?,?,?,?)",
                (user_id, "opencode-session", json.dumps({"role": "user"}), index * 10 + 1),
            )
            con.execute(
                "insert into part values(?,?,?,?,?)",
                (
                    f"part-{user_id}",
                    user_id,
                    "opencode-session",
                    json.dumps({"type": "text", "text": payload["prompt"]}),
                    index * 10 + 1,
                ),
            )
            con.execute(
                "insert into message values(?,?,?,?)",
                (assistant_id, "opencode-session", json.dumps(info), index * 10 + 2),
            )
            for p_idx, part in enumerate(parts):
                con.execute(
                    "insert into part values(?,?,?,?,?)",
                    (
                        f"part-{assistant_id}-{p_idx}",
                        assistant_id,
                        "opencode-session",
                        json.dumps(part),
                        index * 10 + 2 + p_idx,
                    ),
                )
            for step_type in ("step-start", "step-finish"):
                con.execute(
                    "insert into part values(?,?,?,?,?)",
                    (
                        f"{step_type}-{assistant_id}",
                        assistant_id,
                        "opencode-session",
                        json.dumps({"type": step_type}),
                        index * 10 + 9,
                    ),
                )
            ids = [row[0] for row in con.execute("select id from message")]
        messages.append({"info": {"role": "user"}, "parts": [{"type": "text", "text": payload["prompt"]}]})
        messages.append({"info": info, "parts": parts})
        usage_messages.append(info)
        sandbox.files[f"{directory}/export.json"] = json.dumps(
            {
                "session_id": "opencode-session",
                "message_ids": ids,
                "activation_message_ids": ids,
                "messages": list(messages),
                "usage_messages": list(usage_messages),
            }
        )
        sandbox.files[f"{directory}/stdout.jsonl"] = json.dumps({"type": "step_finish", "part": {"reason": finish}})
        sandbox.files[f"{directory}/cleanup.json"] = json.dumps(sandbox.result)
        sandbox.files[f"{directory}/runtime.json"] = json.dumps(sandbox.runtime_info)
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    download = sandbox.download

    async def download_artifacts(source, destination):
        if source.endswith("/opencode.db"):
            Path(destination).write_bytes(database.read_bytes())
        else:
            await download(source, destination)

    sandbox.download = download_artifacts
    sandbox.launch.side_effect = launch
    return payloads


def test_empty_reply_retry_disabled_by_default(setup, tmp_path: Path) -> None:
    agent, sandbox = setup
    payloads = _install_scripted_runner(
        sandbox,
        tmp_path,
        [("length", [{"type": "reasoning", "text": "ran out of tokens"}, {"type": "text", "text": ""}])],
    )
    with TestClient(agent.setup_webserver()) as client:
        req = seed()
        assert client.post("/v1/agent_sessions", json=req.model_dump(mode="json")).status_code == 200
        resp = client.post(
            f"/ng-rollout/{req.episode_id.capture_key}/v1/responses",
            json={"input": [{"role": "user", "content": "Pick up the mug"}]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "incomplete"
        assert len(payloads) == 1
        assert "empty_reply_retries" not in (body.get("metadata") or {})


def test_empty_reply_retry_nudges_and_recovers(setup, tmp_path: Path) -> None:
    agent, sandbox = setup
    agent.config.empty_reply_max_retries = 3
    payloads = _install_scripted_runner(
        sandbox,
        tmp_path,
        [
            ("length", [{"type": "reasoning", "text": "overthinking..."}, {"type": "text", "text": ""}]),
            ("stop", [{"type": "text", "text": "Task finished cleanly."}]),
        ],
    )
    with TestClient(agent.setup_webserver()) as client:
        req = seed()
        assert client.post("/v1/agent_sessions", json=req.model_dump(mode="json")).status_code == 200
        resp = client.post(
            f"/ng-rollout/{req.episode_id.capture_key}/v1/responses",
            json={"input": [{"role": "user", "content": "Pick up the mug"}]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] == "completed"
        assert body["metadata"]["empty_reply_retries"] == "1"
        assert len(payloads) == 2
        assert "--session" in payloads[1]["command"]
        assert "opencode-session" in payloads[1]["command"]
        assert payloads[1]["prompt"] == agent.config.empty_reply_nudge_prompt
        texts = [
            part["text"]
            for item in body["output"]
            if item.get("type") == "message"
            for part in (item.get("content") or [])
            if isinstance(part, dict) and part.get("text")
        ]
        assert "Task finished cleanly." in texts


def test_empty_reply_retry_respects_max_retries(setup, tmp_path: Path) -> None:
    agent, sandbox = setup
    agent.config.empty_reply_max_retries = 2
    payloads = _install_scripted_runner(
        sandbox,
        tmp_path,
        [("stop", [{"type": "reasoning", "text": "still empty"}, {"type": "text", "text": "  "}])],
    )
    with TestClient(agent.setup_webserver()) as client:
        req = seed()
        assert client.post("/v1/agent_sessions", json=req.model_dump(mode="json")).status_code == 200
        resp = client.post(
            f"/ng-rollout/{req.episode_id.capture_key}/v1/responses",
            json={"input": [{"role": "user", "content": "Pick up the mug"}]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert len(payloads) == 3  # initial + 2 retries
        assert body["metadata"]["empty_reply_retries"] == "2"
