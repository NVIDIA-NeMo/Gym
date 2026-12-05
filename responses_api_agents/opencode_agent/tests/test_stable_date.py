# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""stable_date.mjs, run under Node with the arrays OpenCode passes to its system-prompt hook."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from responses_api_agents.opencode_agent.sandbox import STABLE_DATE_RECEIPT_FILE, runner_setup


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required to execute the OpenCode plugin")

PLUGIN = Path(__file__).parents[1] / "stable_date.mjs"
# Each call passes OpenCode's array and prints that same array afterwards: OpenCode keeps using the one it passed in.
SCRIPT = """
const { StableDate } = await import(process.argv[1]);
const hooks = await StableDate();
const seen = [];
for (const [sessionID, system] of JSON.parse(process.argv[2])) {
  await hooks["experimental.chat.system.transform"]({ sessionID }, { system });
  seen.push(system);
}
console.log(JSON.stringify(seen));
"""
A = "Today's date: Sun Nov 22 2026"
B = "Today's date: Mon Nov 23 2026"
C = "Today's date: Tue Nov 24 2026"


# OpenCode 1.17.11's environment block: its date line is "  Today's date: " + Date.toDateString().
def prompt(date: str) -> list[str]:
    return [
        "You are OpenCode.",
        "Here is some useful information about the environment you are running in:\n<env>\n"
        f"  Working directory: /app\n  Platform: linux\n  {date}\n</env>",
    ]


def run(calls, cwd: Path, *, store: Path | None = None, receipt: Path | None = None):
    env = {key: value for key, value in os.environ.items() if not key.startswith("NEMO_GYM_OPENCODE_STABLE_DATE")}
    if store is not None:
        env["NEMO_GYM_OPENCODE_STABLE_DATES"] = str(store)
    if receipt is not None:
        env["NEMO_GYM_OPENCODE_STABLE_DATE_RECEIPT"] = str(receipt)
    return subprocess.run(
        [shutil.which("node"), "--input-type=module", "-e", SCRIPT, PLUGIN.as_uri(), json.dumps(calls)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


@needs_node
def test_a_later_launch_sends_the_date_the_session_first_sent(tmp_path):
    store = tmp_path / "stable-dates.json"
    first = run([["ses_root", prompt(A)]], tmp_path, store=store, receipt=tmp_path / "launch-1.json")
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout) == [prompt(A)]
    # A second OpenCode process, after midnight, renders another date for the same session.
    second = run([["ses_root", prompt(B)]], tmp_path, store=store, receipt=tmp_path / "launch-2.json")
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout) == [prompt(A)]
    assert json.loads(store.read_text()) == {"ses_root": A}
    assert json.loads((tmp_path / "launch-2.json").read_text()) == {"ses_root": A}
    # Writes replace their files, leaving no staged copies behind.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["launch-1.json", "launch-2.json", "stable-dates.json"]


@needs_node
def test_each_session_keeps_its_own_date_and_only_the_date_line_changes(tmp_path):
    receipt = tmp_path / "stable-date-receipt.json"
    result = run(
        [["ses_root", prompt(A)], ["ses_child", prompt(B)], ["ses_root", prompt(C)], ["ses_child", prompt(C)]],
        tmp_path,
        store=tmp_path / "stable-dates.json",
        receipt=receipt,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [prompt(A), prompt(B), prompt(A), prompt(B)]
    assert json.loads((tmp_path / "stable-dates.json").read_text()) == {"ses_root": A, "ses_child": B}
    assert json.loads(receipt.read_text()) == {"ses_root": A, "ses_child": B}


@needs_node
def test_the_same_words_in_task_instructions_are_left_alone(tmp_path):
    instructions = "Task notes:\nToday's date: 2023-11-30\nToday's date: Thu Nov 30 2023 is the report date."
    receipt = tmp_path / "stable-date-receipt.json"
    store = tmp_path / "stable-dates.json"
    result = run(
        [
            ["ses_root", [*prompt(A), instructions]],
            ["ses_root", [*prompt(B), instructions]],
            ["ses_child", [instructions]],
        ],
        tmp_path,
        store=store,
        receipt=receipt,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [[*prompt(A), instructions], [*prompt(A), instructions], [instructions]]
    assert json.loads(store.read_text()) == {"ses_root": A}
    assert json.loads(receipt.read_text()) == {"ses_root": A, "ses_child": None}


@needs_node
def test_a_recorded_date_is_not_reset_by_a_prompt_without_one(tmp_path):
    receipt = tmp_path / "stable-date-receipt.json"
    result = run(
        [["ses_root", prompt(A)], ["ses_root", ["You are OpenCode."]]],
        tmp_path,
        store=tmp_path / "stable-dates.json",
        receipt=receipt,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(receipt.read_text()) == {"ses_root": A}


@needs_node
def test_loading_writes_an_empty_receipt_before_any_prompt(tmp_path):
    receipt = tmp_path / "stable-date-receipt.json"
    store = tmp_path / "stable-dates.json"
    result = run([], tmp_path, store=store, receipt=receipt)
    assert result.returncode == 0, result.stderr
    assert json.loads(receipt.read_text()) == {}
    assert not store.exists()


@needs_node
def test_a_prompt_without_a_date_line_is_confirmed_as_null(tmp_path):
    receipt = tmp_path / "stable-date-receipt.json"
    store = tmp_path / "stable-dates.json"
    result = run([["ses_root", ["You are OpenCode."]]], tmp_path, store=store, receipt=receipt)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [["You are OpenCode."]]
    assert json.loads(receipt.read_text()) == {"ses_root": None}
    assert not store.exists()


@needs_node
@pytest.mark.parametrize("stored", ["{not json", '["ses_root"]', "null"])
def test_an_unreadable_store_fails_initialization_without_a_receipt(tmp_path, stored):
    store = tmp_path / "stable-dates.json"
    store.write_text(stored)
    receipt = tmp_path / "stable-date-receipt.json"
    result = run([["ses_root", prompt(B)]], tmp_path, store=store, receipt=receipt)
    assert result.returncode != 0
    assert not receipt.exists()
    assert store.read_text() == stored


@needs_node
def test_without_paths_the_date_is_kept_in_memory_only(tmp_path):
    result = run([["ses_root", prompt(A)], ["ses_root", prompt(B)]], tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [prompt(A), prompt(A)]
    assert list(tmp_path.iterdir()) == []


def test_runner_setup_removes_an_earlier_receipt(tmp_path):
    stale = tmp_path / STABLE_DATE_RECEIPT_FILE
    stale.write_text(json.dumps({"ses_root": A}))
    setup = runner_setup(str(tmp_path), [str(tmp_path / "private")])
    result = subprocess.run(["bash", "-c", setup], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not stale.exists()
