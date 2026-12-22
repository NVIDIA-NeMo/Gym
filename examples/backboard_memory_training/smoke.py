# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one synthetic Backboard tool episode against the local Gym verifier logic.

Requires BACKBOARD_API_KEY. This is a direct API integration smoke, not a Gym rollout.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from resources_servers.memory_preference_update.app import (  # noqa: E402
    DeleteRequest,
    Episode,
    VerifyRequest,
    WriteRequest,
    score,
)


BASE = "https://app.backboard.io/api"


def post(path, payload, key):
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"X-API-Key": key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as result:
            return json.load(result)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Backboard HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Backboard transport error: {type(exc).__name__}") from None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument(
        "--reset-at-handoff",
        action="store_true",
        help="Start a fresh model thread before revealing the final event, retaining the local ledger.",
    )
    args = parser.parse_args()
    key = os.environ.get("BACKBOARD_API_KEY")
    if not key:
        parser.error("BACKBOARD_API_KEY is required")
    path = ROOT / "resources_servers/memory_preference_update/tests/verifier_cases.jsonl"
    fixture = json.loads(path.read_text().splitlines()[0])["request"]
    scenario = fixture["scenario"]
    episode = Episode(scenario=scenario, memory=dict(scenario["initial_memory"]))
    params = fixture["responses_create_params"]
    tools = [{"type": "function", "function": {k: v for k, v in t.items() if k != "type"}} for t in params["tools"]]
    prompt = (
        params["input"][0]["content"]
        + "\nBegin by calling next_event. Do not finalize until every event is processed."
    )
    settings = {
        "tools": tools,
        "llm_provider": args.provider,
        "model_name": args.model,
        "stream": False,
        "memory": "off",
        "web_search": "off",
    }
    response = post("/threads/messages", settings | {"content": prompt}, key)
    thread_id = response["thread_id"]
    continuations = 0
    reset = False
    calls = 0
    for _ in range(32):
        if response.get("status") != "REQUIRES_ACTION":
            if response.get("status") != "COMPLETED" or episode.cursor == len(scenario["events"]):
                break
            if continuations >= 2 * len(scenario["events"]):
                break
            continuations += 1
            response = post(
                "/threads/messages",
                settings
                | {
                    "thread_id": thread_id,
                    "content": "The episode has unread events. If you have processed the current event, call next_event now.",
                },
                key,
            )
            continue
        outputs = []
        handoff = False
        for call in response.get("tool_calls") or []:
            name = call["function"]["name"]
            raw = call["function"]["arguments"]
            data = json.loads(raw) if isinstance(raw, str) else raw
            if name in ("next_event", "read_memory") and data != {}:
                raise ValueError("Unexpected arguments to no-argument tool")
            if name == "next_event":
                if args.reset_at_handoff and not reset and episode.cursor == len(scenario["events"]) - 1:
                    handoff = True
                    break
                result = episode.advance()
            elif name == "read_memory":
                result = {"records": dict(episode.memory), "capacity": episode.scenario.budget}
            elif name == "write_memory":
                result = episode.write(WriteRequest.model_validate(data))
            elif name == "delete_memory":
                result = episode.delete(DeleteRequest.model_validate(data))
            else:
                raise ValueError("Unknown tool requested")
            calls += 1
            outputs.append({"tool_call_id": call["id"], "output": json.dumps(result)})
        if handoff:
            response = post(
                "/threads/messages",
                settings
                | {
                    "content": prompt
                    + "\nThis is the successor session. The ledger persists. Read the last event and consult the ledger."
                },
                key,
            )
            thread_id = response["thread_id"]
            reset = True
            continue
        if not outputs:
            raise RuntimeError("Backboard requested action without tool calls")
        response = post(
            "/threads/tool-outputs",
            {"thread_id": response["thread_id"], "tool_outputs": outputs, "stream": False},
            key,
        )
    else:
        raise RuntimeError("Tool round limit exceeded")
    if response.get("status") != "COMPLETED" or not isinstance(response.get("content"), str):
        raise RuntimeError("Backboard did not return a completed text response")
    fixture.pop("operations", None)
    fixture["response"]["output"][0]["content"][0]["text"] = response["content"]
    reward = score(VerifyRequest.model_validate(fixture), episode)
    print(
        json.dumps(
            {
                "status": response["status"],
                "model": response.get("model_name"),
                "tool_calls": calls,
                "continuations": continuations,
                "reset_at_handoff": reset,
                "events_processed": episode.cursor,
                "reward": reward,
            }
        )
    )


if __name__ == "__main__":
    main()
