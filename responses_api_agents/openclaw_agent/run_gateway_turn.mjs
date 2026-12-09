// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Run one OpenClaw turn through a Gateway of its own, for sessions that offer sub-agents.
//
// `openclaw agent --local` cannot run sub-agents: `sessions_spawn` needs a running Gateway. A sub-agent's result
// also reaches its requester as a later turn of the requester's session, after the `openclaw agent` command that
// sent the first turn has returned. This script therefore
//   1. starts `openclaw gateway run` on a free loopback port, with a token it generates,
//   2. sends the turn with `openclaw agent --json` and the arguments it was given,
//   3. waits until the Gateway reports no active work: `gateway.suspend.prepare` answers `ready` only when no
//      run, queued operation, sub-agent completion or pending write is left, and from then on admits no new work.
//      A background `exec` command that outlives the agents does not hold the turn: it stops with the Gateway,
//   4. stops the Gateway, and
//   5. prints the turn's result in the shape `openclaw agent --local --json` prints, `{payloads, meta}`, with the
//      text of the root session's last assistant message as its payload and that message's stop reason as
//      `meta.rootSessionStopReason`, so the caller knows how the root session ended without the transcript.
// The Gateway's log goes to stderr. A stop signal stops the turn and the Gateway; the exit status is the
// `openclaw agent` command's, or 1 when the Gateway did not start or the wait in step 3 failed: the Gateway
// refused the request, or the request failed `MAX_POLL_FAILURES` times in a row.
//
// Usage: node run_gateway_turn.mjs <openclaw launcher> <state dir> <session id> <agent arguments...>
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { realpath } from "node:fs/promises";
import { createRequire } from "node:module";
import { createServer } from "node:net";
import path from "node:path";
import { pathToFileURL } from "node:url";

const GATEWAY_START_TIMEOUT_MS = 180_000;
const GATEWAY_STOP_TIMEOUT_MS = 10_000;
const POLL_MS = 500;
// Consecutive polls that must find only background commands running before the turn ends without a `ready` answer,
// which, unlike `ready`, does not close admission.
const SETTLED_POLLS = 2;
// Consecutive `gateway.suspend.prepare` requests that fail, without an answer or with an error the Gateway marks
// retryable, before the wait gives up. A status the Gateway answers with, `busy` included, starts the count again.
const MAX_POLL_FAILURES = 10;

const [launcher, stateDir, sessionId, ...agentArgs] = process.argv.slice(2);
const resolve = createRequire(await realpath(launcher)).resolve;
const sdk = (name) => import(pathToFileURL(resolve(`openclaw/plugin-sdk/${name}`)).href);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const log = (text) => process.stderr.write(`[run_gateway_turn] ${text}\n`);

const freePort = () =>
  new Promise((done, fail) => {
    const server = createServer();
    server.once("error", fail);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      server.close(() => done(port));
    });
  });

const port = String(await freePort());
process.env.OPENCLAW_GATEWAY_PORT = port;
process.env.OPENCLAW_GATEWAY_TOKEN = randomUUID();
const rpcOptions = { port, token: process.env.OPENCLAW_GATEWAY_TOKEN, timeout: "10000", json: true };

const exited = (child) =>
  new Promise((done) => {
    child.once("error", (error) => {
      log(`${child.spawnargs.slice(2, 4).join(" ")} did not start: ${error.message}`);
      done(127);
    });
    child.once("exit", (code, signal) => done(code ?? (signal ? 128 : 1)));
  });

// Both children stay in this process group, which the process supervisor stops as a whole.
const gateway = spawn(process.execPath, [launcher, "gateway", "run", "--port", port], {
  stdio: ["ignore", process.stderr, process.stderr],
});
const gatewayExit = exited(gateway);
let gatewayStopped = false;
gatewayExit.then(() => (gatewayStopped = true));
let agent = null;
let stopping = false;

async function stopGateway() {
  if (gatewayStopped) return;
  gateway.kill("SIGTERM");
  if ((await Promise.race([gatewayExit, sleep(GATEWAY_STOP_TIMEOUT_MS).then(() => null)])) === null) {
    log("Gateway did not stop on SIGTERM; killing it");
    gateway.kill("SIGKILL");
    await gatewayExit;
  }
}

for (const signal of ["SIGTERM", "SIGINT", "SIGHUP"]) {
  process.once(signal, async () => {
    log(`received ${signal}; stopping the turn and the Gateway`);
    stopping = true;
    agent?.kill("SIGTERM");
    await stopGateway();
    process.exit(143);
  });
}

async function waitUntilGatewayAnswers(call) {
  const deadline = Date.now() + GATEWAY_START_TIMEOUT_MS;
  for (;;) {
    if (stopping) return;
    if (gatewayStopped) throw new Error(`Gateway exited with status ${await gatewayExit} before it answered`);
    try {
      await call("health", rpcOptions, {});
      return;
    } catch (error) {
      if (Date.now() >= deadline) throw new Error(`Gateway did not answer in time: ${error.message}`);
    }
    await sleep(POLL_MS);
  }
}

// A background `exec` command is active work to the Gateway for as long as it runs, and it can outlive every agent:
// a server the agent started before its final answer. Runs, queued operations and replies each have a blocker kind
// of their own. A lifecycle write, such as a backup, has none: it is counted in `activeCount` and listed in
// `writeCustody`. So the agents have no work left when background commands are the only blockers, their counts add
// up to `activeCount`, and no write is pending.
const onlyBackgroundCommandsRun = (prepared) =>
  Array.isArray(prepared?.blockers) &&
  prepared.blockers.length > 0 &&
  prepared.blockers.every((blocker) => blocker?.kind === "background-exec") &&
  prepared.blockers.reduce((total, blocker) => total + blocker.count, 0) === prepared.activeCount &&
  Array.isArray(prepared.writeCustody) &&
  prepared.writeCustody.every((write) => write?.count === 0);

// The wait cannot go on after an error the Gateway itself answered with, unless the answer says to retry: an
// unknown method, invalid parameters or a missing permission stays the same on every request. An error without an
// answer (the connection closed or timed out) can pass, and so can an answer the Gateway marks `retryable`.
const isPermanentGatewayError = (error, isGatewayClientRequestError) =>
  isGatewayClientRequestError(error) && error.retryable !== true;

async function waitUntilGatewayIdle(call, isGatewayClientRequestError) {
  // One request id: a repeated prepare answers for the same suspension instead of opening another.
  const requestId = `nemo-gym-${randomUUID()}`;
  let settledPolls = 0;
  let failures = 0;
  for (;;) {
    if (stopping) return;
    if (gatewayStopped) throw new Error(`Gateway exited with status ${await gatewayExit} while work was active`);
    let prepared;
    try {
      prepared = await call("gateway.suspend.prepare", rpcOptions, { requestId });
      failures = 0;
    } catch (error) {
      if (stopping) return;
      if (isPermanentGatewayError(error, isGatewayClientRequestError)) {
        throw new Error(`gateway.suspend.prepare failed: ${error.message} (${error.gatewayCode})`);
      }
      if (++failures >= MAX_POLL_FAILURES) {
        throw new Error(`gateway.suspend.prepare failed ${failures} times in a row: ${error.message}`);
      }
      log(`gateway.suspend.prepare failed, retrying: ${error.message}`);
    }
    if (prepared?.status === "ready") return;
    if (onlyBackgroundCommandsRun(prepared)) {
      if (++settledPolls >= SETTLED_POLLS) {
        log("agents are finished; a background command still runs and stops with the Gateway");
        return;
      }
    } else {
      settledPolls = 0;
    }
    await sleep(POLL_MS);
  }
}

function messageText(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((part) => part?.type === "text" && typeof part.text === "string")
    .map((part) => part.text)
    .join("");
}

// The text and stop reason of the root session's last assistant message that a model call produced, or null
// without one.
async function lastRootAssistantMessage() {
  const { listSessionEntriesAsync } = await sdk("session-store-runtime");
  const { readSessionTranscriptEvents } = await sdk("session-transcript-runtime");
  const agentDir = path.join(await realpath(stateDir), "agents", "main");
  const scope = { agentId: "main", storePath: path.join(agentDir, "sessions", "sessions.json") };
  for (const { sessionKey, entry } of await listSessionEntriesAsync(scope)) {
    if (entry.sessionId !== sessionId) continue;
    const events = await readSessionTranscriptEvents({ ...scope, sessionKey, sessionId });
    const last = events.findLast(
      (event) => event?.type === "message" && event.message?.role === "assistant" && event.message.api !== "cli",
    );
    return last ? { text: messageText(last.message), stopReason: last.message.stopReason } : null;
  }
  return null;
}

let status = 1;
let stdout = "";
try {
  const { callGatewayFromCli, isGatewayClientRequestError } = await sdk("gateway-runtime");
  await waitUntilGatewayAnswers(callGatewayFromCli);
  if (stopping) throw new Error("stopped before the turn was sent");
  agent = spawn(process.execPath, [launcher, "agent", "--json", ...agentArgs], {
    stdio: ["ignore", "pipe", process.stderr],
  });
  agent.stdout.setEncoding("utf8");
  agent.stdout.on("data", (chunk) => (stdout += chunk));
  status = await exited(agent);
  await waitUntilGatewayIdle(callGatewayFromCli, isGatewayClientRequestError);
} catch (error) {
  log(error.message);
  status ||= 1;
} finally {
  await stopGateway();
}
// A stopped turn has no result: the signal handler ends the process.
if (stopping) await new Promise(() => {});

// The Gateway prints {runId, status, summary, result}; `--local` prints the result alone.
let envelope = null;
try {
  const parsed = JSON.parse(stdout);
  envelope = parsed?.result && typeof parsed.result === "object" ? parsed.result : parsed;
} catch {
  // Not one JSON document: print what the command printed.
}
if (envelope && Array.isArray(envelope.payloads)) {
  try {
    const last = await lastRootAssistantMessage();
    if (last !== null) {
      const { text, stopReason } = last;
      envelope.payloads = text ? [{ text, mediaUrl: null }] : [];
      if (envelope.meta && typeof envelope.meta === "object") {
        envelope.meta.finalAssistantVisibleText = text;
        if (typeof stopReason === "string") envelope.meta.rootSessionStopReason = stopReason;
      }
    }
  } catch (error) {
    log(`could not read the root session's final message: ${error.message}`);
  }
}
process.stdout.write(envelope ? `${JSON.stringify(envelope, null, 2)}\n` : stdout, () => process.exit(status));
