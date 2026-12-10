# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run run_gateway_turn.mjs under a real node against a stand-in OpenClaw launcher and SDK."""

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")

SCRIPT = Path(__file__).resolve().parents[1] / "run_gateway_turn.mjs"

# `openclaw gateway run` serves until SIGTERM; `openclaw agent` prints what the test prepared.
_LAUNCHER = """
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
const dir = process.env.FAKE_DIR;
const [command, ...rest] = process.argv.slice(2);
const environment = { port: process.env.OPENCLAW_GATEWAY_PORT, token: process.env.OPENCLAW_GATEWAY_TOKEN };
if (command === "gateway") {
  if (existsSync(`${dir}/gateway.exit`)) process.exit(Number(readFileSync(`${dir}/gateway.exit`, "utf8")));
  process.stderr.write("gateway log line\\n");
  writeFileSync(`${dir}/gateway.json`, JSON.stringify({ pid: process.pid, args: rest, ...environment }));
  process.on("SIGTERM", () => {
    appendFileSync(`${dir}/order.log`, "gateway stopped\\n");
    process.exit(0);
  });
  setInterval(() => {}, 1000);
} else {
  appendFileSync(`${dir}/order.log`, "agent ran\\n");
  writeFileSync(`${dir}/agent.json`, JSON.stringify({ args: rest, ...environment }));
  process.stdout.write(readFileSync(`${dir}/agent.stdout`, "utf8"));
  process.exit(Number(readFileSync(`${dir}/agent.exit`, "utf8")));
}
"""

# The Gateway answers `health` once it runs, and `gateway.suspend.prepare` with `busy` a set number of times. With a
# `background` file, a background command runs throughout and the Gateway never answers `ready`; a `writes` file
# holds the number of further answers during which a lifecycle write is pending beside that command. A pending write
# is counted in `activeCount` and listed in `writeCustody`, and has no blocker.
# A `prepare.script` file lists what the first `gateway.suspend.prepare` requests meet instead, one entry each:
# `transport` (no answer: the connection closed), `refused` (the Gateway answers with an error), `retryable` (it
# answers with an error it marks retryable) or `busy`. The errors have the shape OpenClaw 2026.11.5 throws.
_GATEWAY_SDK = """
import { appendFileSync, existsSync, readFileSync } from "node:fs";
const dir = process.env.FAKE_DIR;
let prepared = 0;
let scripted = 0;
export function isGatewayClientRequestError(error) {
  return error instanceof Error && error.name === "GatewayClientRequestError" &&
    typeof error.gatewayCode === "string" && typeof error.retryable === "boolean";
}
function requestError(gatewayCode, message, retryable) {
  return Object.assign(new Error(message), { name: "GatewayClientRequestError", gatewayCode, retryable });
}
export async function callGatewayFromCli(method, options, params) {
  appendFileSync(`${dir}/calls.jsonl`, JSON.stringify({ method, options, params }) + "\\n");
  if (!existsSync(`${dir}/gateway.json`)) throw new Error("gateway not reachable");
  if (method === "health") return { ok: true };
  if (method === "gateway.suspend.prepare") {
    const script = existsSync(`${dir}/prepare.script`) ? JSON.parse(readFileSync(`${dir}/prepare.script`, "utf8")) : [];
    const step = script[scripted++];
    if (step === "transport") {
      throw Object.assign(new Error("gateway closed (1006 abnormal closure (no close frame)): no close reason"), {
        name: "GatewayTransportError", kind: "closed", code: 1006, connectionDetails: {},
      });
    }
    if (step === "refused") throw requestError("INVALID_REQUEST", "unknown method: gateway.suspend.prepare", false);
    if (step === "retryable") {
      throw requestError("UNAVAILABLE", "another gateway suspension is already prepared", true);
    }
    if (step === "busy") {
      const blockers = [{ kind: "chat-run", count: 1 }];
      return { status: "busy", reason: "active-work", activeCount: 1, blockers, writeCustody: [] };
    }
    const busy = Number(readFileSync(`${dir}/busy`, "utf8"));
    const writes = existsSync(`${dir}/writes`) ? Number(readFileSync(`${dir}/writes`, "utf8")) : 0;
    const background = existsSync(`${dir}/background`) ? [{ kind: "background-exec", count: 1 }] : [];
    const answer = prepared++;
    if (answer < busy) {
      const blockers = [{ kind: "chat-run", count: 1 }, ...background];
      return { status: "busy", reason: "active-work", activeCount: blockers.length, blockers, writeCustody: [] };
    }
    if (background.length) {
      const writeCustody = answer < busy + writes ? [{ phase: "backup", count: 1 }] : [];
      const activeCount = 1 + writeCustody.length;
      return { status: "busy", reason: "active-work", activeCount, blockers: background, writeCustody };
    }
    appendFileSync(`${dir}/order.log`, "gateway idle\\n");
    return { status: "ready", suspensionId: "suspension", activeCount: 0, blockers: [], writeCustody: [] };
  }
  throw new Error(`unexpected method ${method}`);
}
"""


@pytest.fixture
def openclaw(tmp_path: Path) -> Path:
    """A stand-in OpenClaw package and the directory its commands read and write."""
    package = tmp_path / "runtime" / "node_modules" / "openclaw"
    (package / "sdk").mkdir(parents=True)
    (package / "package.json").write_text(
        json.dumps({"name": "openclaw", "type": "module", "exports": {"./plugin-sdk/*": "./sdk/*.mjs"}})
    )
    (package / "openclaw.mjs").write_text(_LAUNCHER)
    (package / "sdk" / "gateway-runtime.mjs").write_text(_GATEWAY_SDK)
    fake = tmp_path / "fake"
    (fake / "state").mkdir(parents=True)
    (fake / "busy").write_text("0")
    (fake / "agent.exit").write_text("0")
    return fake


def start(fake: Path) -> subprocess.Popen:
    launcher = fake.parent / "runtime" / "node_modules" / "openclaw" / "openclaw.mjs"
    return subprocess.Popen(
        ["node", str(SCRIPT), str(launcher), "--agent", "main", "--session-id", "root"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "FAKE_DIR": str(fake)},
    )


def calls(fake: Path) -> list[dict]:
    return [json.loads(line) for line in (fake / "calls.jsonl").read_text().splitlines()]


def gateway_runs(fake: Path) -> bool:
    try:
        os.kill(json.loads((fake / "gateway.json").read_text())["pid"], 0)
    except ProcessLookupError:
        return False
    return True


def test_turn_ends_when_the_gateway_is_idle_and_prints_the_commands_result(openclaw: Path) -> None:
    (openclaw / "busy").write_text("2")
    first_turn = {
        "payloads": [{"text": "I'll wait for its completion event.", "mediaUrl": None}],
        "meta": {"yielded": True, "agentMeta": {"usage": {"input": 7, "output": 3}}},
    }
    printed = json.dumps({"runId": "run-1", "status": "ok", "summary": "completed", "result": first_turn})
    (openclaw / "agent.stdout").write_text(printed)
    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    # What the command printed, once the Gateway is idle; the adapter reads the result from it.
    assert stdout == printed
    gateway = json.loads((openclaw / "gateway.json").read_text())
    agent = json.loads((openclaw / "agent.json").read_text())
    assert gateway["args"] == ["run", "--port", gateway["port"]]
    assert agent["args"] == ["--json", "--agent", "main", "--session-id", "root"]
    # The turn reaches the Gateway through the port and the token the script chose.
    assert (agent["port"], agent["token"]) == (gateway["port"], gateway["token"])
    assert int(gateway["port"]) > 0 and len(gateway["token"]) >= 32
    prepares = [call for call in calls(openclaw) if call["method"] == "gateway.suspend.prepare"]
    assert len(prepares) == 3
    assert len({call["params"]["requestId"] for call in prepares}) == 1
    assert all(call["options"]["port"] == gateway["port"] for call in prepares)
    # The Gateway is stopped only once it reported no work left, and it is gone when the script exits.
    assert (openclaw / "order.log").read_text().splitlines() == ["agent ran", "gateway idle", "gateway stopped"]
    assert not gateway_runs(openclaw)
    assert "gateway log line" in stderr


def test_turn_ends_with_its_answer_while_a_background_command_still_runs(openclaw: Path) -> None:
    (openclaw / "background").write_text("")
    (openclaw / "busy").write_text("3")
    answer = {"payloads": [{"text": "The server is running", "mediaUrl": None}], "meta": {}}
    (openclaw / "agent.stdout").write_text(json.dumps({"runId": "run-1", "status": "ok", "result": answer}))

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    assert json.loads(stdout)["result"] == answer
    # The wait lasts while a run is active beside the background command, then two more polls confirm that only
    # the background command is left. The Gateway never answered `ready`.
    prepares = [call for call in calls(openclaw) if call["method"] == "gateway.suspend.prepare"]
    assert len(prepares) == 5
    assert (openclaw / "order.log").read_text().splitlines() == ["agent ran", "gateway stopped"]
    assert not gateway_runs(openclaw)


def test_turn_waits_for_a_pending_write_beside_a_background_command(openclaw: Path) -> None:
    (openclaw / "background").write_text("")
    (openclaw / "writes").write_text("3")
    (openclaw / "agent.stdout").write_text(json.dumps({"result": {"payloads": [], "meta": {}}}))

    process = start(openclaw)
    _, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    # The background command is the only blocker from the first answer on. The Gateway is stopped only after the
    # three answers that list the write, and two more that find the background command alone.
    prepares = [call for call in calls(openclaw) if call["method"] == "gateway.suspend.prepare"]
    assert len(prepares) == 5
    assert not gateway_runs(openclaw)


def test_a_failed_turn_keeps_its_status_and_error_envelope(openclaw: Path) -> None:
    error = {"ok": False, "error": {"kind": "context_overflow", "message": "too long"}}
    (openclaw / "agent.stdout").write_text(json.dumps(error))
    (openclaw / "agent.exit").write_text("1")

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 1, stderr
    assert json.loads(stdout) == error
    assert not gateway_runs(openclaw)


def test_output_that_is_not_json_is_printed_as_the_command_printed_it(openclaw: Path) -> None:
    (openclaw / "agent.stdout").write_text("not json\n")

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    assert stdout == "not json\n"


def test_a_stop_signal_stops_the_gateway_while_work_is_active(openclaw: Path) -> None:
    (openclaw / "busy").write_text("1000000")
    (openclaw / "agent.stdout").write_text(json.dumps({"result": {"payloads": [], "meta": {}}}))
    process = start(openclaw)
    try:
        deadline = time.monotonic() + 60
        while not (openclaw / "calls.jsonl").exists() or not any(
            call["method"] == "gateway.suspend.prepare" for call in calls(openclaw)
        ):
            assert time.monotonic() < deadline, "the script never waited for the Gateway to become idle"
            assert process.poll() is None, process.communicate()
            time.sleep(0.05)
        assert gateway_runs(openclaw)

        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=60)
    finally:
        process.kill()

    assert process.returncode == 143, stderr
    # A stopped turn prints no result, as a stopped `openclaw agent --local` prints none.
    assert stdout == ""
    assert not gateway_runs(openclaw)
    assert (openclaw / "order.log").read_text().splitlines() == ["agent ran", "gateway stopped"]


def test_a_gateway_that_does_not_start_fails_the_turn_before_the_agent_runs(openclaw: Path) -> None:
    (openclaw / "gateway.exit").write_text("78")

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 1
    assert stdout == ""
    assert "Gateway exited with status 78 before it answered" in stderr
    assert not (openclaw / "agent.json").exists()


FIRST_TURN = {
    "payloads": [{"text": "I'll wait for its completion event.", "mediaUrl": None}],
    "meta": {"yielded": True},
}


def prepares(fake: Path) -> int:
    return sum(call["method"] == "gateway.suspend.prepare" for call in calls(fake))


@pytest.mark.parametrize(
    ("script", "requests"),
    [
        # Fewer failures in a row than the limit of 10: the wait goes on to the Gateway's `ready` answer.
        pytest.param(["transport"] * 3, 4, id="a_few_then_ready"),
        pytest.param(["transport"] * 9, 10, id="one_below_the_limit"),
        # A `busy` answer starts the count again, so 14 failures in all do not end the wait.
        pytest.param([*["transport"] * 7, "busy", *["transport"] * 7], 16, id="busy_between"),
        # An error the Gateway answers with is retried like a request without an answer.
        pytest.param(["retryable", "transport", "refused"], 4, id="error_answers"),
    ],
)
def test_failed_requests_are_retried_below_the_limit(openclaw: Path, script: list[str], requests: int) -> None:
    (openclaw / "prepare.script").write_text(json.dumps(script))
    (openclaw / "agent.stdout").write_text(json.dumps({"result": {"payloads": [], "meta": {}}}))

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=120)

    assert process.returncode == 0, stderr
    assert prepares(openclaw) == requests
    assert json.loads(stdout) == {"result": {"payloads": [], "meta": {}}}
    assert (openclaw / "order.log").read_text().splitlines() == ["agent ran", "gateway idle", "gateway stopped"]


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(["transport"] * 12, id="from_the_start"),
        pytest.param(["busy", "busy", *["transport"] * 12], id="after_busy_answers"),
        pytest.param(["refused"] * 12, id="error_answers"),
    ],
)
def test_ten_failed_requests_in_a_row_fail_the_turn(openclaw: Path, script: list[str]) -> None:
    (openclaw / "prepare.script").write_text(json.dumps(script))
    (openclaw / "agent.stdout").write_text(json.dumps({"result": FIRST_TURN}))

    process = start(openclaw)
    _, stderr = process.communicate(timeout=120)

    assert process.returncode == 1, stderr
    assert prepares(openclaw) == script.count("busy") + 10
    assert "gateway.suspend.prepare failed 10 times in a row" in stderr
    assert not gateway_runs(openclaw)
