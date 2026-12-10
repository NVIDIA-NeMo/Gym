// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Run one OpenClaw turn through a Gateway of its own, for sessions that offer sub-agents (the README's
// "Sub-agents" section says why). Starts `openclaw gateway run` on a free loopback port with a token it generates,
// sends the turn with `openclaw agent --json`, waits until the Gateway reports no active work, stops the Gateway
// and prints the turn's result in the shape `openclaw agent --local --json` prints, `{payloads, meta}`.
// The Gateway's log goes to stderr. A stop signal stops the turn and the Gateway; the exit status is the
// `openclaw agent` command's, or 1 when the Gateway did not start or the wait for it to finish failed.
//
// Usage: node run_gateway_turn.mjs <openclaw launcher> <agent arguments...>
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { realpath } from "node:fs/promises";
import { createRequire } from "node:module";
import { createServer } from "node:net";
import { pathToFileURL } from "node:url";

const GATEWAY_START_TIMEOUT_MS = 180_000;
const GATEWAY_STOP_TIMEOUT_MS = 10_000;
const POLL_MS = 500;
// Consecutive polls that must find only background commands running before the turn ends without a `ready` answer,
// which, unlike `ready`, does not close admission.
const SETTLED_POLLS = 2;
// Consecutive `gateway.suspend.prepare` requests that fail before the wait gives up. A status the Gateway answers
// with, `busy` included, starts the count again.
const MAX_POLL_FAILURES = 10;

const [launcher, ...agentArgs] = process.argv.slice(2);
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

async function waitUntilGatewayIdle(call) {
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

let status = 1;
let stdout = "";
try {
  const { callGatewayFromCli } = await sdk("gateway-runtime");
  await waitUntilGatewayAnswers(callGatewayFromCli);
  if (stopping) throw new Error("stopped before the turn was sent");
  agent = spawn(process.execPath, [launcher, "agent", "--json", ...agentArgs], {
    stdio: ["ignore", "pipe", process.stderr],
  });
  agent.stdout.setEncoding("utf8");
  agent.stdout.on("data", (chunk) => (stdout += chunk));
  status = await exited(agent);
  await waitUntilGatewayIdle(callGatewayFromCli);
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
process.stdout.write(envelope ? `${JSON.stringify(envelope, null, 2)}\n` : stdout, () => process.exit(status));
