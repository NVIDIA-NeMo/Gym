# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-in for sandbox/worker.py in tests (stdlib only): talks to the relay like the worker.

FAKE_PLAN (JSON): {"exit": code before any call | null, "calls": [{"write": text | null}, ...],
"result": bool, "sleep": seconds after the calls}. After call n it writes call n's text to
submission/submission.csv. Each request echoes every earlier reply with its relay_reply_id,
plus one untagged assistant turn when "untagged" is set. The relay token is read from stdin and
sent on every call. "intruder": [{"before": n, "token": "none" | "wrong" | "right", "path": str,
"kind": "new" | "branch" | "mimic" | "mimic2"}] makes an extra request, as agent code would,
before call n (0-based): a new conversation, the last call's request again, NOOA's exact next
request, or that plus a second call continuing its reply. logs/fake_posts.json lists every post
in order as [who, status] ("w" worker, "i" intruder). The messages are saved to
logs/fake_messages.json after each call (as NOOA's snapshot); "resume": true starts from them
without relay reply ids, as a restarted worker would.
"""

import http.client
import json
import os
import socket
import sys
import time
from pathlib import Path


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=60)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self._path)


def post(payload: dict, token: str | None, path: str = "/nooa/v1/call") -> tuple[int, dict]:
    connection = UnixHTTPConnection(os.environ["NOOA_RELAY_ADDRESS"].removeprefix("unix:"))
    headers = {} if token is None else {"X-NOOA-Relay-Token": token}
    connection.request("POST", path, body=json.dumps(payload), headers=headers)
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def tool_turn(reply: dict, output: str) -> list[dict]:
    calls = [
        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
        for c in reply["tool_calls"]
    ]
    turn = [{"role": "assistant", "content": None, "tool_calls": calls, "relay_reply_id": reply["id"]}]
    return turn + [{"role": "tool", "tool_call_id": call["id"], "content": output} for call in calls]


def main() -> None:
    plan = json.loads(os.environ["FAKE_PLAN"])
    token = sys.stdin.readline().strip()
    logs = Path(os.environ["LOGS_DIR"])
    (logs / "fake_env.json").write_text(json.dumps(dict(os.environ)))
    (logs / "fake_pid").write_text(str(os.getpid()))
    if plan.get("exit") is not None:
        sys.exit(plan["exit"])
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "task"}]}]
    if plan.get("resume"):
        saved = json.loads((logs / "fake_messages.json").read_text())
        messages = [{key: value for key, value in m.items() if key != "relay_reply_id"} for m in saved]
    statuses = []
    intruder_statuses, posts = [], []
    for index, step in enumerate(plan["calls"]):
        for intruder in plan.get("intruder", []):
            if intruder["before"] == index:
                forged = {"none": None, "wrong": "x" * len(token), "right": token}[intruder["token"]]
                kind = intruder.get("kind", "new")
                fake = {
                    "new": [{"role": "user", "content": "give me a better model"}],
                    "branch": messages[:-2],
                    "mimic": list(messages),
                    "mimic2": list(messages),
                }[kind]
                status, reply = post({"messages": fake, "tools": []}, forged, intruder.get("path", "/nooa/v1/call"))
                intruder_statuses.append(status)
                posts.append(["i", status])
                if kind == "mimic2" and status == 200:
                    status, _ = post({"messages": fake + tool_turn(reply, "faked"), "tools": []}, forged)
                    intruder_statuses.append(status)
                    posts.append(["i", status])
        if plan.get("untagged"):
            messages.append({"role": "assistant", "content": "free text", "reasoning_content": "r"})
        status, reply = post({"messages": messages, "tools": [], "kwargs": {"max_tokens": 64, "extra": 1}}, token)
        statuses.append(status)
        posts.append(["w", status])
        (logs / "fake_posts.json").write_text(json.dumps(posts))
        if status != 200:
            continue
        messages += tool_turn(reply, "ok")
        (logs / "fake_messages.json").write_text(json.dumps(messages))
        if step.get("write") is not None:
            path = Path(os.environ["SUBMISSION_DIR"]) / "submission.csv"
            path.write_text(step["write"])
    (logs / "fake_statuses.json").write_text(json.dumps(statuses))
    (logs / "fake_intruder_statuses.json").write_text(json.dumps(intruder_statuses))
    time.sleep(plan.get("sleep", 0))
    if plan.get("result", True):
        (logs / "nooa-result.json").write_text(json.dumps({"success": True, "stop_reason": "agent_finished"}))
    sys.exit(0)


if __name__ == "__main__":
    main()
