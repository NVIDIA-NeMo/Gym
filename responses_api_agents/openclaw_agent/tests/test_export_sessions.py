# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run export_sessions.mjs under a real node against a stand-in OpenClaw SDK."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

SCRIPT = Path(__file__).resolve().parents[1] / "export_sessions.mjs"

_STORE_SDK = """
import { readFileSync } from "node:fs";
export async function listSessionEntriesAsync() {
  return JSON.parse(readFileSync(`${process.env.FAKE_DIR}/sessions.json`, "utf8"));
}
"""

# Reading a transcript is recorded; a session named in `unreadable` fails.
_TRANSCRIPT_SDK = """
import { appendFileSync, readFileSync } from "node:fs";
const dir = process.env.FAKE_DIR;
export async function readSessionTranscriptEvents({ sessionId }) {
  appendFileSync(`${dir}/read.log`, sessionId + "\\n");
  if (JSON.parse(readFileSync(`${dir}/unreadable.json`, "utf8")).includes(sessionId)) throw new Error("locked");
  return [{ type: "session", id: sessionId }, { type: "message", message: { role: "assistant" } }];
}
"""

ROOT_KEY = "agent:main:explicit:root"


@pytest.fixture
def openclaw(tmp_path: Path) -> Path:
    """A stand-in OpenClaw package and a state directory with a root session and two sub-agents."""
    package = tmp_path / "runtime" / "node_modules" / "openclaw"
    (package / "sdk").mkdir(parents=True)
    (package / "package.json").write_text(
        json.dumps({"name": "openclaw", "type": "module", "exports": {"./plugin-sdk/*": "./sdk/*.mjs"}})
    )
    (package / "openclaw.mjs").write_text("")
    (package / "sdk" / "session-store-runtime.mjs").write_text(_STORE_SDK)
    (package / "sdk" / "session-transcript-runtime.mjs").write_text(_TRANSCRIPT_SDK)
    fake = tmp_path / "fake"
    database = fake / "state" / "agents" / "main" / "agent" / "openclaw-agent.sqlite"
    database.parent.mkdir(parents=True)
    database.write_text("")
    lineage = {"spawnedBy": ROOT_KEY, "parentSessionKey": ROOT_KEY}
    (fake / "sessions.json").write_text(
        json.dumps(
            [
                {"sessionKey": "agent:main:subagent:a", "entry": {"sessionId": "child-a", **lineage}},
                {"sessionKey": ROOT_KEY, "entry": {"sessionId": "root"}},
                {"sessionKey": "agent:main:subagent:b", "entry": {"sessionId": "child-b", **lineage}},
            ]
        )
    )
    (fake / "unreadable.json").write_text("[]")
    return fake


def export(fake: Path, *selection: str) -> tuple[subprocess.CompletedProcess, Path]:
    launcher = fake.parent / "runtime" / "node_modules" / "openclaw" / "openclaw.mjs"
    destination = fake / "export"
    shutil.rmtree(destination, ignore_errors=True)
    result = subprocess.run(
        ["node", str(SCRIPT), str(launcher), str(fake / "state"), str(destination), *selection],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "FAKE_DIR": str(fake)},
    )
    return result, destination / "main" / "sessions"


def test_the_index_of_every_session_is_exported_without_reading_a_transcript(openclaw: Path) -> None:
    result, sessions = export(openclaw, "--index")

    assert result.returncode == 0, result.stderr
    assert [path.name for path in sessions.iterdir()] == ["sessions.json"]
    index = json.loads((sessions / "sessions.json").read_text())
    assert {key: entry["sessionId"] for key, entry in index.items()} == {
        "agent:main:subagent:a": "child-a",
        ROOT_KEY: "root",
        "agent:main:subagent:b": "child-b",
    }
    assert index["agent:main:subagent:b"]["spawnedBy"] == ROOT_KEY
    assert not (openclaw / "read.log").exists()


def test_only_the_selected_sessions_are_read_in_the_order_given(openclaw: Path) -> None:
    result, sessions = export(openclaw, "root", "child-b")

    assert result.returncode == 0, result.stderr
    assert (openclaw / "read.log").read_text().split() == ["root", "child-b"]
    assert sorted(path.name for path in sessions.iterdir()) == ["child-b.jsonl", "root.jsonl", "sessions.json"]
    assert json.loads((sessions / "root.jsonl").read_text().splitlines()[0]) == {"type": "session", "id": "root"}
    assert set(json.loads((sessions / "sessions.json").read_text())) == {ROOT_KEY, "agent:main:subagent:b"}


def test_a_transcript_that_cannot_be_read_does_not_lose_the_others(openclaw: Path) -> None:
    (openclaw / "unreadable.json").write_text(json.dumps(["child-a"]))

    result, sessions = export(openclaw, "root", "child-a", "child-b")

    # The failure is reported, and the transcripts read before and after it are complete.
    assert result.returncode == 1
    assert "Could not export OpenClaw session child-a: locked" in result.stderr
    assert sorted(path.name for path in sessions.iterdir()) == ["child-b.jsonl", "root.jsonl", "sessions.json"]
    assert set(json.loads((sessions / "sessions.json").read_text())) == {ROOT_KEY, "agent:main:subagent:b"}


def test_without_a_selection_every_session_is_exported(openclaw: Path) -> None:
    result, sessions = export(openclaw)

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in sessions.iterdir()) == [
        "child-a.jsonl",
        "child-b.jsonl",
        "root.jsonl",
        "sessions.json",
    ]
