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
# The tests run a copy of the script that asks an idle Gateway again after this long instead of 8 seconds.
SETTLE_MS = 300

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
# answers with an error it marks retryable), `busy` or `ready`. The errors have the shape OpenClaw 2026.11.5 throws.
# `gateway.suspend.resume` reopens admission; a `resume.failures` file holds how many of its first requests fail.
# A `result.after_ms` file holds how long after the first resume a sub-agent's result reaches the root session: the
# next `gateway.suspend.prepare` then finds the root session's run.
_GATEWAY_SDK = """
import { appendFileSync, existsSync, readFileSync } from "node:fs";
const dir = process.env.FAKE_DIR;
let prepared = 0;
let scripted = 0;
let resumed = 0;
let rootRuns = 0;
function ready() {
  appendFileSync(`${dir}/order.log`, "gateway idle\\n");
  return { status: "ready", suspensionId: "suspension", activeCount: 0, blockers: [], writeCustody: [] };
}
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
    if (step === "ready") return ready();
    if (step === "busy") {
      const blockers = [{ kind: "chat-run", count: 1 }];
      return { status: "busy", reason: "active-work", activeCount: 1, blockers, writeCustody: [] };
    }
    const busy = Number(readFileSync(`${dir}/busy`, "utf8"));
    const writes = existsSync(`${dir}/writes`) ? Number(readFileSync(`${dir}/writes`, "utf8")) : 0;
    const background = existsSync(`${dir}/background`) ? [{ kind: "background-exec", count: 1 }] : [];
    if (rootRuns > 0) {
      rootRuns -= 1;
      const blockers = [{ kind: "chat-run", count: 1 }];
      return { status: "busy", reason: "active-work", activeCount: 1, blockers, writeCustody: [] };
    }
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
    return ready();
  }
  if (method === "gateway.suspend.resume") {
    const failures = existsSync(`${dir}/resume.failures`) ? Number(readFileSync(`${dir}/resume.failures`, "utf8")) : 0;
    if (resumed++ < failures) throw requestError("UNAVAILABLE", "gateway is not reachable", true);
    appendFileSync(`${dir}/order.log`, "admission reopened\\n");
    if (resumed === failures + 1 && existsSync(`${dir}/result.after_ms`)) {
      setTimeout(() => {
        rootRuns = 1;
        appendFileSync(`${dir}/order.log`, "sub-agent result delivered\\n");
      }, Number(readFileSync(`${dir}/result.after_ms`, "utf8")));
    }
    return { ok: true, status: "running", resumed: true };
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
    settle = "const SETTLE_MS = 8_000;"
    script = SCRIPT.read_text()
    assert script.count(settle) == 1
    (tmp_path / SCRIPT.name).write_text(script.replace(settle, f"const SETTLE_MS = {SETTLE_MS};"))
    fake = tmp_path / "fake"
    (fake / "state").mkdir(parents=True)
    (fake / "busy").write_text("0")
    (fake / "agent.exit").write_text("0")
    return fake


def start(fake: Path) -> subprocess.Popen:
    launcher = fake.parent / "runtime" / "node_modules" / "openclaw" / "openclaw.mjs"
    return subprocess.Popen(
        ["node", str(fake.parent / SCRIPT.name), str(launcher), "--agent", "main", "--session-id", "root"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "FAKE_DIR": str(fake)},
    )


def calls(fake: Path) -> list[dict]:
    return [json.loads(line) for line in (fake / "calls.jsonl").read_text().splitlines()]


def resumes(fake: Path) -> list[dict]:
    return [call["params"] for call in calls(fake) if call["method"] == "gateway.suspend.resume"]


# A turn that waits for sub-agents: the first `ready` answer is released, the second ends the turn.
IDLE_END = ["agent ran", "gateway idle", "admission reopened", "gateway idle", "gateway stopped"]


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
    assert len(prepares) == 4
    assert len({call["params"]["requestId"] for call in prepares}) == 1
    assert all(call["options"]["port"] == gateway["port"] for call in prepares)
    # The Gateway is stopped only once it reported no work left twice, and it is gone when the script exits. The
    # first `ready` answer closed admission, so the script reopened it; the last one keeps it closed.
    assert resumes(openclaw) == [{"suspensionId": "suspension"}]
    assert (openclaw / "order.log").read_text().splitlines() == IDLE_END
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
    # the background command is left. The Gateway never answered `ready`, so there is no admission to reopen.
    prepares = [call for call in calls(openclaw) if call["method"] == "gateway.suspend.prepare"]
    assert len(prepares) == 5
    assert resumes(openclaw) == []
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
    # The turn started no sub-agent and did not yield, so the first `ready` answer ends it and is not released.
    assert (openclaw / "order.log").read_text().splitlines() == ["agent ran", "gateway idle", "gateway stopped"]
    assert resumes(openclaw) == []


# What `openclaw agent --json` of OpenClaw 2026.11.5 prints for a turn that waits for sub-agents.
SPAWNED = {"payloads": [], "meta": {}, "acceptedSessionSpawns": [{"runId": "run-2", "expectsCompletionMessage": True}]}


@pytest.mark.parametrize("turn", [pytest.param(FIRST_TURN, id="yielded"), pytest.param(SPAWNED, id="spawned")])
def test_a_sub_agents_result_that_arrives_after_an_idle_answer_keeps_the_turn_open(openclaw: Path, turn: dict) -> None:
    # A sub-agent reached its run timeout: the Gateway is idle until OpenClaw tells the session that started it,
    # here a third of the settle time after the script's first request.
    (openclaw / "result.after_ms").write_text(str(SETTLE_MS // 3))
    (openclaw / "agent.stdout").write_text(json.dumps({"result": turn}))

    process = start(openclaw)
    stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    assert json.loads(stdout) == {"result": turn}
    # The Gateway runs until the result is delivered and the root session's run on it is over. Admission is open
    # whenever the script waits: each `ready` answer but the last is followed by a resume.
    assert (openclaw / "order.log").read_text().splitlines() == [
        "agent ran",
        "gateway idle",
        "admission reopened",
        "sub-agent result delivered",
        "gateway idle",
        "admission reopened",
        "gateway idle",
        "gateway stopped",
    ]
    assert prepares(openclaw) == 4
    assert not gateway_runs(openclaw)


def test_a_failed_request_between_two_idle_answers_starts_the_second_check_again(openclaw: Path) -> None:
    (openclaw / "prepare.script").write_text(json.dumps(["ready", "transport"]))
    (openclaw / "agent.stdout").write_text(json.dumps({"result": FIRST_TURN}))

    process = start(openclaw)
    _, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    assert prepares(openclaw) == 4
    assert (openclaw / "order.log").read_text().splitlines() == [
        "agent ran",
        "gateway idle",
        "admission reopened",
        "gateway idle",
        "admission reopened",
        "gateway idle",
        "gateway stopped",
    ]


def test_a_failed_resume_is_retried_before_the_turn_can_end(openclaw: Path) -> None:
    (openclaw / "resume.failures").write_text("2")
    (openclaw / "agent.stdout").write_text(json.dumps({"result": FIRST_TURN}))

    process = start(openclaw)
    _, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr
    # Two `ready` answers whose resume failed, one whose resume reopened admission, and the one that ends the turn.
    assert prepares(openclaw) == 4
    assert len(resumes(openclaw)) == 3
    assert stderr.count("gateway.suspend.resume failed, retrying") == 2
    assert (openclaw / "order.log").read_text().splitlines() == [
        "agent ran",
        "gateway idle",
        "gateway idle",
        "gateway idle",
        "admission reopened",
        "gateway idle",
        "gateway stopped",
    ]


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
