// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createServer } from "node:http";
import { test } from "node:test";
import extension, { registerGymTools } from "../gym_mcp.mjs";

const GYM_MCP = JSON.stringify(new URL("../gym_mcp.mjs", import.meta.url).href);

// The deadline of the test servers' requests, which no test here waits for. A loaded runner can take over a second
// for a process's first request, even one refused at once, and a shorter deadline turns that into a TimeoutError.
const SERVER_TIMEOUT = 10000;

// A port that was just released refuses connections (fetch blocks low ports such as 1 outright).
async function closedPort() {
  const closed = createServer();
  await new Promise((resolve) => closed.listen(0, "127.0.0.1", resolve));
  const { port } = closed.address();
  await new Promise((resolve) => closed.close(resolve));
  return port;
}

function serversFile(t, servers) {
  const dir = mkdtempSync(join(tmpdir(), "gym-mcp-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "servers.json");
  writeFileSync(path, JSON.stringify(servers));
  return path;
}

async function fixture(t, handle) {
  const calls = [];
  const server = createServer(async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw);
    calls.push({ body, headers: req.headers });
    if (await handle?.(body, req, res)) return;
    let result;
    switch (body.method) {
      case "initialize": result = { protocolVersion: "2025-03-26", capabilities: {} }; break;
      case "notifications/initialized": res.writeHead(202).end(); return;
      case "tools/list": result = { tools: [{ name: "web_search", description: "Search", inputSchema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } }] }; break;
      case "tools/call": result = { content: [{ type: "text", text: req.headers["x-session"] + ":" + body.params.arguments.query }] }; break;
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.closeAllConnections(); server.close(); });
  return { calls, config: { url: `http://127.0.0.1:${server.address().port}/mcp`, headers: { "X-Session": "one" }, timeout: SERVER_TIMEOUT } };
}

// Registers the fixture's tools, then gives their calls `timeout`. Only the call's deadline is under test: discovery
// keeps the fixture's, which a loaded runner can need more than 100 ms of. Each call reads the timeout as it starts.
async function registerWithCallTimeout(pi, config, timeout) {
  const server = { ...config };
  await registerGymTools(pi, { tavily: server });
  server.timeout = timeout;
}

function agent() {
  const tools = [];
  return { tools, getAllTools: () => [{ name: "bash" }], registerTool: (tool) => tools.push(tool) };
}

test("discovers schemas and preserves separate rollout credentials and native tools", async (t) => {
  const f = await fixture(t);
  const a = agent(), b = agent();
  await Promise.all([
    registerGymTools(a, { tavily: f.config }),
    registerGymTools(b, { tavily: { ...f.config, headers: { "X-Session": "two" } } }),
  ]);
  assert.equal(a.tools[0].name, "tavily_web_search");
  assert.deepEqual(a.tools[0].parameters.required, ["query"]);
  const results = await Promise.all([a.tools[0].execute("a", { query: "first" }), b.tools[0].execute("b", { query: "second" })]);
  assert.equal(results[0].content[0].text, "one:first");
  assert.equal(results[1].content[0].text, "two:second");
  assert.ok(f.calls.every((c) => c.headers["mcp-protocol-version"] === "2025-03-26"));
  assert.equal(f.calls.filter((c) => c.body.method === "notifications/initialized").length, 2);
});

test("rejects authorization failures without leaking the response body", async (t) => {
  const f = await fixture(t, (_body, _req, res) => { res.writeHead(401).end("private-token"); return true; });
  const a = agent();
  await assert.rejects(registerGymTools(a, { tavily: f.config }), (error) => /HTTP 401/.test(error.message) && !error.message.includes("private-token"));
  assert.deepEqual(a.tools, []);
});

test("honors pagination and detects names colliding after namespacing", async (t) => {
  const f = await fixture(t, (body, _req, res) => {
    if (body.method !== "tools/list") return false;
    const second = body.params.cursor === "next";
    res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: {
      tools: [{ name: second ? "find_in_page" : "web_search", inputSchema: { type: "object" } }],
      ...(second ? {} : { nextCursor: "next" }),
    } }));
    return true;
  });
  const a = agent();
  await registerGymTools(a, { tavily: f.config });
  assert.deepEqual(a.tools.map((x) => x.name), ["tavily_web_search", "tavily_find_in_page"]);
  const collision = agent();
  collision.getAllTools = () => [{ name: "tavily_web_search" }];
  await assert.rejects(
    registerGymTools(collision, { tavily: f.config }),
    /^Error: tavily: Gym MCP tool name tavily_web_search is already taken at http:\/\/127\.0\.0\.1:\d+$/,
  );
  assert.deepEqual(collision.tools, []);
});

test("propagates MCP tool failures into Pi tool errors", async (t) => {
  const f = await fixture(t, (body, _req, res) => {
    if (body.method !== "tools/call") return false;
    res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { isError: true, content: [{ type: "text", text: "Tool unavailable" }] } }));
    return true;
  });
  const a = agent();
  await registerGymTools(a, { tavily: f.config });
  await assert.rejects(a.tools[0].execute("a", { query: "x" }), /Tool unavailable/);
});

test("tool calls have a deadline and honor cancellation", async (t) => {
  const f = await fixture(t, (body) => body.method === "tools/call");
  const a = agent();
  await registerWithCallTimeout(a, f.config, 100);
  await assert.rejects(a.tools[0].execute("a", {}), (e) => e.name === "TimeoutError");
  await assert.rejects(a.tools[0].execute("b", {}, AbortSignal.abort()), (e) => e.name === "AbortError");
});

test("a deadline that ends the response body is reported as a timeout", async (t) => {
  const f = await fixture(t, (body, _req, res) => {
    if (body.method !== "tools/call") return false;
    res.writeHead(200, { "content-type": "application/json" });
    res.write('{"jsonrpc": "2.0", '); // and never finish the body
    return true;
  });
  const a = agent();
  await registerWithCallTimeout(a, f.config, 100);
  await assert.rejects(a.tools[0].execute("a", { query: "x" }), (e) => e.name === "TimeoutError");
});

test("discovery waits its own deadline, which a server busy with other episodes may need, within a call's", async (t) => {
  const f = await fixture(t, async (body) => {
    if (body.method === "initialize") await new Promise((resolve) => setTimeout(resolve, 300));
    return false;
  });
  const timedOut = (e) => e.message.startsWith("tavily: TimeoutError at ");
  await assert.rejects(registerGymTools(agent(), { tavily: { ...f.config, discovery_timeout: 100 } }), timedOut);
  const a = agent();
  await registerGymTools(a, { tavily: { ...f.config, discovery_timeout: 1000 } });
  assert.deepEqual(a.tools.map((tool) => tool.name), ["tavily_web_search"]);
  // no request of discovery outwaits a tool call
  await assert.rejects(registerGymTools(agent(), { tavily: { ...f.config, timeout: 100, discovery_timeout: 1000 } }), timedOut);
});

test("does not connect disabled entries", async () => {
  const a = agent();
  await registerGymTools(a, { unused: { enabled: false } });
  assert.deepEqual(a.tools, []);
});

test("skips an unavailable optional server but not a required one", async (t) => {
  const f = await fixture(t);
  const down = await fixture(t, (_body, _req, res) => { res.writeHead(503).end(); return true; });
  const a = agent();
  const events = [];
  await registerGymTools(a, { tavily: f.config, extra: { ...down.config, required: false } }, { emit: (e) => events.push(e) });
  assert.deepEqual(a.tools.map((x) => x.name), ["tavily_web_search"]);
  const origin = new URL(down.config.url).origin;
  assert.deepEqual(events, [
    { type: "ng_gym_mcp_server_skipped", server: "extra", error: `Gym MCP initialize: HTTP 503 at ${origin}` },
  ]);
  const b = agent();
  await assert.rejects(registerGymTools(b, { tavily: f.config, extra: down.config }), /HTTP 503/);
  assert.deepEqual(b.tools, []);
});

test("an optional server whose tools collide registers none of them", async (t) => {
  const f = await fixture(t);
  const a = agent();
  a.getAllTools = () => [{ name: "tavily_web_search" }];
  const events = [];
  await registerGymTools(a, { tavily: { ...f.config, required: false } }, { emit: (e) => events.push(e) });
  assert.deepEqual(a.tools, []);
  assert.match(events[0].error, /^Gym MCP tool name tavily_web_search is already taken at /);
});

test("a terminal tool ends the run after a successful call", async (t) => {
  const f = await fixture(t);
  const a = agent();
  await registerGymTools(a, { tavily: { ...f.config, terminal_tools: ["web_search"] } });
  const ended = await a.tools[0].execute("a", { query: "x" });
  assert.equal(ended.terminate, true);
  assert.deepEqual(ended.details, { terminal: true });
  const b = agent();
  await registerGymTools(b, { tavily: f.config });
  const continued = await b.tools[0].execute("b", { query: "x" });
  assert.equal(continued.terminate, undefined);
  assert.deepEqual(continued.details, {});
});

test("a finish call from a reply cut at the output limit is not run", async (t) => {
  const f = await fixture(t);
  const config = serversFile(t, { tavily: { ...f.config, terminal_tools: ["web_search"] } });
  process.env.NEMO_GYM_PI_MCP_CONFIG = config;
  t.after(() => delete process.env.NEMO_GYM_PI_MCP_CONFIG);
  const handlers = {};
  const a = { ...agent(), on: (name, handler) => { handlers[name] = handler; } };
  extension(a);
  await handlers.session_start();
  const reply = async (stopReason, output, field = "max_tokens") => {
    handlers.before_provider_request({ payload: { [field]: 100 } });
    await handlers.message_end({ message: { role: "assistant", stopReason, usage: { output } } });
  };
  const finishCalls = () => f.calls.filter((c) => c.body.method === "tools/call").length;
  // Pi reports `length`; vLLM reports `tool_calls` (Pi's `toolUse`) but the reply used its whole budget, set as
  // max_tokens or as Pi's own max_completion_tokens (which output-limit.mjs turns into max_tokens in sessions).
  for (const [stopReason, output, field] of [["length", 40], ["toolUse", 100], ["toolUse", 100, "max_completion_tokens"]]) {
    await reply(stopReason, output, field);
    await assert.rejects(a.tools[0].execute("a", { query: "x" }), /output limit/);
  }
  assert.equal(finishCalls(), 0);
  await reply("toolUse", 99);
  assert.equal((await a.tools[0].execute("b", { query: "x" })).terminate, true);
  // Other tools still run.
  const b = agent();
  await registerGymTools(b, { tavily: f.config }, { replyCutOff: () => true });
  assert.equal((await b.tools[0].execute("c", { query: "x" })).content[0].text, "one:x");
});

test("the finish tool honors the smaller of the rollout and request caps", async (t) => {
  const f = await fixture(t);
  process.env.NEMO_GYM_PI_MCP_CONFIG = serversFile(t, { tavily: { ...f.config, terminal_tools: ["web_search"] } });
  process.env.NEMO_GYM_PI_ROLLOUT_CAP = "128";
  t.after(() => {
    delete process.env.NEMO_GYM_PI_MCP_CONFIG;
    delete process.env.NEMO_GYM_PI_ROLLOUT_CAP;
  });
  const handlers = {};
  const a = { ...agent(), on: (name, handler) => { handlers[name] = handler; } };
  extension(a);
  await handlers.session_start();
  for (const [payload, output] of [[{}, 128], [{ max_tokens: 256 }, 128], [{ max_completion_tokens: 64 }, 64]]) {
    handlers.before_provider_request({ payload });
    handlers.message_end({ message: { role: "assistant", stopReason: "toolUse", usage: { output } } });
    await assert.rejects(a.tools[0].execute("a", { query: "x" }), /output limit/);
  }
  assert.equal(f.calls.filter((c) => c.body.method === "tools/call").length, 0);
  handlers.before_provider_request({ payload: {} });
  handlers.message_end({ message: { role: "assistant", stopReason: "toolUse", usage: { output: 127 } } });
  assert.equal((await a.tools[0].execute("b", { query: "x" })).terminate, true);
});

test("a failed terminal tool call does not end the run", async (t) => {
  const f = await fixture(t, (body, _req, res) => {
    if (body.method !== "tools/call") return false;
    res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { isError: true, content: [{ type: "text", text: "Files do not exist" }] } }));
    return true;
  });
  const a = agent();
  await registerGymTools(a, { tavily: { ...f.config, terminal_tools: ["web_search"] } });
  await assert.rejects(a.tools[0].execute("a", { query: "x" }), /Files do not exist/);
});

test("names the failed server and reports a skipped optional one as an event", async (t) => {
  const port = await closedPort();
  const unreachable = { url: `http://127.0.0.1:${port}/mcp?key=secret`, headers: {}, timeout: SERVER_TIMEOUT };
  const cause = `TypeError (ECONNREFUSED) at http://127.0.0.1:${port}`;
  await assert.rejects(registerGymTools(agent(), { gdpval: unreachable }), (error) => error.message === `gdpval: ${cause}`);
  const events = [];
  await registerGymTools(agent(), { extra: { ...unreachable, required: false } }, { emit: (event) => events.push(event) });
  assert.deepEqual(events, [{ type: "ng_gym_mcp_server_skipped", server: "extra", error: cause }]);
});

test("a required server failure exits 78 and reports its cause past Pi's redirected stdout", async (t) => {
  const port = await closedPort();
  const resources = { url: `http://127.0.0.1:${port}/mcp`, headers: {}, timeout: SERVER_TIMEOUT };
  const config = serversFile(t, { resources });
  // Pi's JSON mode points process.stdout.write and console.log at stderr before it loads extensions.
  const script = `
    process.stdout.write = (chunk) => process.stderr.write(chunk);
    console.log = (...args) => process.stderr.write(args.join(" ") + "\\n");
    const { default: extension } = await import(${GYM_MCP});
    const handlers = {};
    extension({ on: (name, handler) => { handlers[name] = handler; }, getAllTools: () => [], registerTool: () => {} });
    await handlers.session_start();
    process.stderr.write("model call would start here\\n");
  `;
  const child = spawnSync(process.execPath, ["--input-type=module", "-e", script], {
    encoding: "utf8",
    env: { ...process.env, NEMO_GYM_PI_MCP_CONFIG: config },
    timeout: 20000,
  });
  assert.equal(child.status, 78, child.stderr);
  const event = { type: "ng_gym_mcp_setup_failed", error: `resources: TypeError (ECONNREFUSED) at http://127.0.0.1:${port}` };
  assert.equal(child.stdout, JSON.stringify(event) + "\n");
  assert.ok(!child.stderr.includes("model call would start here"));
});

test("the default event writer reaches stdout past Pi's redirect", async () => {
  const port = await closedPort();
  const script = `
    process.stdout.write = (chunk) => process.stderr.write(chunk);
    const { registerGymTools } = await import(${GYM_MCP});
    await registerGymTools(
      { getAllTools: () => [], registerTool: () => {} },
      { extra: { url: "http://127.0.0.1:${port}/mcp", headers: {}, timeout: ${SERVER_TIMEOUT}, required: false } },
    );
  `;
  const child = spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8", timeout: 20000 });
  assert.equal(child.status, 0, child.stderr);
  assert.equal(JSON.parse(child.stdout).type, "ng_gym_mcp_server_skipped");
});

test("a configured finish tool must be offered, and by one server only", async (t) => {
  const f = await fixture(t);
  const a = agent();
  await assert.rejects(
    registerGymTools(a, { tavily: { ...f.config, terminal_tools: ["finish"] } }),
    /^Error: No Gym MCP server offers the finish tools finish$/,
  );
  assert.deepEqual(a.tools, []);
  const port = await closedPort();
  const down = { url: `http://127.0.0.1:${port}/mcp`, headers: {}, timeout: SERVER_TIMEOUT, required: false, terminal_tools: ["finish"] };
  await assert.rejects(
    registerGymTools(agent(), { tavily: { ...f.config, terminal_tools: ["finish"] }, gdpval: down }, { emit: () => {} }),
    /^Error: No Gym MCP server offers the finish tools finish \(skipped optional servers: gdpval\)$/,
  );
  // Names are matched without the server, so either server's web_search would end the run.
  const b = agent();
  const search = { ...f.config, terminal_tools: ["web_search"] };
  await assert.rejects(
    registerGymTools(b, { tavily: search, web: search }),
    /^Error: The required Gym MCP servers tavily, web offer the same finish tools$/,
  );
  assert.deepEqual(b.tools, []);
  // As for grant names, an optional server is left out instead, so two optional ones leave no finish tool.
  const c = agent();
  const events = [];
  await registerGymTools(c, { web: { ...search, required: false }, tavily: search }, { emit: (e) => events.push(e) });
  assert.deepEqual(c.tools.map((tool) => tool.name), ["tavily_web_search"]);
  assert.deepEqual(events, [
    { type: "ng_gym_mcp_server_skipped", server: "web", error: "it shares finish tools with tavily" },
  ]);
  const optional = { ...search, required: false };
  await assert.rejects(
    registerGymTools(agent(), { web: optional, tavily: optional }, { emit: () => {} }),
    /^Error: No Gym MCP server offers the finish tools web_search \(skipped optional servers: web, tavily\)$/,
  );
});

test("setup errors never quote response bodies, header values or URL paths", async (t) => {
  const f = await fixture(t, (_body, _req, res) => {
    res.writeHead(200, { "content-type": "application/json" }).end("<html>secret-token</html>");
    return true;
  });
  const origin = new URL(f.config.url).origin;
  await assert.rejects(registerGymTools(agent(), { tavily: { ...f.config, url: `${f.config.url}?key=secret-token` } }), (error) =>
    error.message === `tavily: Gym MCP initialize: unreadable JSON response at ${origin}`);
  const header = { ...f.config, headers: { "X-Session": "secret-token\nInjected: 1" } };
  await assert.rejects(registerGymTools(agent(), { tavily: header }), (error) =>
    /^tavily: TypeError/.test(error.message) && !error.message.includes("secret-token"));
});

// A stdio MCP server in Node: one tool, `echo`, that answers with its argument, the server's MAGIC variable and its
// arguments. It asks the client for a ping before answering initialize, and writes a line that is not a message.
const STDIO_SERVER = `
  import { createInterface } from "node:readline";
  import { writeFileSync } from "node:fs";
  if (process.env.PID_FILE) writeFileSync(process.env.PID_FILE, String(process.pid));
  const send = (message) => process.stdout.write(JSON.stringify(message) + "\\n");
  let pinged;
  const lines = createInterface({ input: process.stdin });
  lines.on("close", () => process.exit(0));
  lines.on("line", (line) => {
    const message = JSON.parse(line);
    if (message.id === "ping-1") return pinged(message);
    if (message.method === "initialize") {
      process.stdout.write("starting up\\n");
      pinged = (reply) => send({ jsonrpc: "2.0", id: message.id, result: { protocolVersion: "2025-03-26", capabilities: {}, ping: reply } });
      send({ jsonrpc: "2.0", id: "ping-1", method: "ping" });
    } else if (message.method === "tools/list") {
      send({ jsonrpc: "2.0", id: message.id, result: { tools: [{ name: "echo", inputSchema: { type: "object" } }] } });
    } else if (message.method === "tools/call") {
      const text = [message.params.arguments.text, process.env.MAGIC, ...process.argv.slice(2)].join(" ");
      send({ jsonrpc: "2.0", id: message.id, result: { content: [{ type: "text", text }] } });
    }
  });
`;

function stdioServer(t, { env = {}, script = STDIO_SERVER } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "gym-mcp-stdio-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "server.mjs");
  writeFileSync(path, script);
  return { command: process.execPath, args: [path, "--flag"], env, timeout: 5000 };
}

test("starts a stdio server, answers its ping, and calls its tools over stdin and stdout", async (t) => {
  const a = agent();
  const server = stdioServer(t, { env: { MAGIC: "pineapple" } });
  await registerGymTools(a, { magic: server });
  assert.deepEqual(a.tools.map((tool) => tool.name), ["magic_echo"]);
  const result = await a.tools[0].execute("a", { text: "hello" });
  assert.equal(result.content[0].text, "hello pineapple --flag");
  // Calls in flight at once are told apart by their ids.
  const both = await Promise.all([a.tools[0].execute("b", { text: "one" }), a.tools[0].execute("c", { text: "two" })]);
  assert.deepEqual(both.map((r) => r.content[0].text.split(" ")[0]), ["one", "two"]);
});

test("a stdio server that cannot start or exits fails a required server and skips an optional one", async (t) => {
  const missing = { command: "/nonexistent/mcp-server", args: ["--token=secret"], env: {}, timeout: 5000 };
  await assert.rejects(registerGymTools(agent(), { magic: missing }), (error) =>
    error.message === 'magic: stdio server did not start (ENOENT) at stdio command "/nonexistent/mcp-server"');
  const exits = stdioServer(t, { script: "process.exit(3);" });
  const events = [];
  await registerGymTools(agent(), { magic: { ...exits, required: false } }, { emit: (e) => events.push(e) });
  assert.equal(events.length, 1);
  assert.equal(events[0].type, "ng_gym_mcp_server_skipped");
  // The command is quoted without its arguments, cut at 100 characters.
  assert.equal(events[0].error, `stdio server exited (status 3) at stdio command ${JSON.stringify(process.execPath.slice(0, 100))}`);
});

test("a stdio tool call has a deadline", async (t) => {
  const silent = STDIO_SERVER.replace('} else if (message.method === "tools/call") {', '} else if (false) {');
  const a = agent();
  await registerGymTools(a, { magic: { ...stdioServer(t, { script: silent }), timeout: 200 } });
  await assert.rejects(a.tools[0].execute("a", { text: "x" }), (e) => e.name === "TimeoutError");
});

test("a stdio server's discovery waits the discovery deadline, not a tool call's", async (t) => {
  // A server that starts but is not ready to answer initialize, as one still loading would be.
  const silent = STDIO_SERVER.replace('if (message.method === "initialize") {', 'if (false) {');
  const server = { ...stdioServer(t, { script: silent }), timeout: 60000, discovery_timeout: 200 };
  const started = Date.now();
  await assert.rejects(registerGymTools(agent(), { magic: server }), (e) =>
    e.message.startsWith("magic: TimeoutError at stdio command "));
  assert.ok(Date.now() - started < 10000);
});

test("a started stdio server is stopped when another required server fails setup", async (t) => {
  const pidDir = mkdtempSync(join(tmpdir(), "gym-mcp-pid-"));
  t.after(() => rmSync(pidDir, { recursive: true, force: true }));
  const pidFile = join(pidDir, "pid");
  const port = await closedPort();
  const down = { url: `http://127.0.0.1:${port}/mcp`, headers: {}, timeout: 1000 };
  await assert.rejects(
    registerGymTools(agent(), { magic: stdioServer(t, { env: { PID_FILE: pidFile } }), resources: down }),
    /^Error: resources: TypeError \(ECONNREFUSED\)/,
  );
  assert.equal(await stopsWithin(Number(readFileSync(pidFile, "utf8")), 5000), true);
});

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

// Whether the process is gone within `ms`; the system reaps a stopped server whose client has exited.
async function stopsWithin(pid, ms) {
  const deadline = Date.now() + ms;
  while (alive(pid) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
  return !alive(pid);
}

// A stdio MCP server that answers discovery, then stops reading its standard input, so the pipe fills and a large
// request's write waits for a reader that never comes. It ignores SIGTERM when IGNORE_SIGTERM is set.
const STALLED_SERVER = `
  import { createInterface } from "node:readline";
  import { writeFileSync } from "node:fs";
  writeFileSync(process.env.PID_FILE, String(process.pid));
  if (process.env.IGNORE_SIGTERM) process.on("SIGTERM", () => {});
  const send = (message) => process.stdout.write(JSON.stringify(message) + "\\n");
  const lines = createInterface({ input: process.stdin });
  lines.on("line", (line) => {
    const message = JSON.parse(line);
    if (message.method === "initialize") {
      send({ jsonrpc: "2.0", id: message.id, result: { protocolVersion: "2025-03-26", capabilities: {} } });
    } else if (message.method === "tools/list") {
      send({ jsonrpc: "2.0", id: message.id, result: { tools: [{ name: "echo", inputSchema: { type: "object" } }] } });
      lines.pause();
    }
  });
  setInterval(() => {}, 60000);
`;

for (const ignoresSigterm of [false, true]) {
  const outcome = ignoresSigterm ? "is killed when it ignores SIGTERM" : "is stopped";
  test(`at session shutdown, a stdio server that stopped reading ${outcome}, and Pi exits`, async (t) => {
    const dir = mkdtempSync(join(tmpdir(), "gym-mcp-stalled-"));
    const pidFile = join(dir, "pid");
    const script = join(dir, "server.mjs");
    writeFileSync(script, STALLED_SERVER);
    const env = { PID_FILE: pidFile, ...(ignoresSigterm ? { IGNORE_SIGTERM: "1" } : {}) };
    const servers = { stalled: { command: process.execPath, args: [script], env, timeout: 500 } };
    t.after(() => {
      // A server the client failed to stop outlives it; do not leave it running.
      try {
        process.kill(Number(readFileSync(pidFile, "utf8")), "SIGKILL");
      } catch {}
      rmSync(dir, { recursive: true, force: true });
    });
    // As in Pi's print mode: session_start, a tool call, then session_shutdown, and no process.exit after it.
    const client = `
      import assert from "node:assert/strict";
      const { default: extension } = await import(${GYM_MCP});
      const handlers = {};
      const tools = [];
      extension({ on: (name, handler) => { handlers[name] = handler; }, getAllTools: () => [], registerTool: (tool) => tools.push(tool) });
      await handlers.session_start();
      // 1 MiB is more than the pipe and the server's read buffer hold, so this write never completes.
      await assert.rejects(tools[0].execute("a", { text: "x".repeat(1 << 20) }), (e) => e.name === "TimeoutError");
      const started = Date.now();
      for (const _ of [1, 2]) await handlers.session_shutdown?.({ type: "session_shutdown", reason: "quit" });
      process.stderr.write("shutdown took " + (Date.now() - started) + " ms\\n");
    `;
    const child = spawnSync(process.execPath, ["--input-type=module", "-e", client], {
      encoding: "utf8",
      env: { ...process.env, NEMO_GYM_PI_MCP_CONFIG: serversFile(t, servers) },
      timeout: 10000,
    });
    assert.equal(child.signal, null, `the client did not exit by itself: ${child.stderr}`);
    assert.equal(child.status, 0, child.stderr);
    const took = Number(/shutdown took (\d+) ms/.exec(child.stderr)[1]);
    // SIGTERM stops the server at once; one that ignores it is sent SIGKILL after the 2 second grace.
    assert.ok(ignoresSigterm ? took >= 2000 : took < 2000, child.stderr);
    assert.equal(await stopsWithin(Number(readFileSync(pidFile, "utf8")), 5000), true);
  });
}

test("a timed-out stdio call leaves the shared server usable and its late answer unread", async (t) => {
  // `hold` is answered only when `release` arrives, first with the held answer, then with release's own.
  const holding = STDIO_SERVER.replace(
    '} else if (message.method === "tools/call") {',
    `} else if (message.params?.arguments?.text === "hold") {
      globalThis.held = message.id;
    } else if (message.params?.arguments?.text === "release") {
      send({ jsonrpc: "2.0", id: globalThis.held, result: { content: [{ type: "text", text: "late hold" }] } });
      send({ jsonrpc: "2.0", id: message.id, result: { content: [{ type: "text", text: "released" }] } });
    } else if (message.method === "tools/call") {`,
  );
  const pidDir = mkdtempSync(join(tmpdir(), "gym-mcp-pid-"));
  t.after(() => rmSync(pidDir, { recursive: true, force: true }));
  const pidFile = join(pidDir, "pid");
  const a = agent();
  // Long enough that the calls answered at once finish on a loaded machine; only `hold` waits out the timeout.
  const stop = await registerGymTools(a, {
    magic: { ...stdioServer(t, { script: holding, env: { PID_FILE: pidFile } }), timeout: 2000 },
  });
  t.after(stop);
  const [echo] = a.tools;
  const held = assert.rejects(echo.execute("a", { text: "hold" }), (e) => e.name === "TimeoutError");
  // Calls made while another waits are answered, each with its own result.
  const both = await Promise.all([echo.execute("b", { text: "one" }), echo.execute("c", { text: "two" })]);
  assert.deepEqual(both.map((r) => r.content[0].text.split(" ")[0]), ["one", "two"]);
  await held;
  // The timeout ends only that call: the server keeps running, and the answer to the timed-out call, arriving while
  // the next call waits, does not become that call's result.
  assert.equal(alive(Number(readFileSync(pidFile, "utf8"))), true);
  assert.equal((await echo.execute("d", { text: "release" })).content[0].text, "released");
  assert.equal((await echo.execute("e", { text: "again" })).content[0].text.split(" ")[0], "again");
});

test("stopping the kept stdio servers fails their waiting and later calls, and can be repeated", async (t) => {
  const silent = STDIO_SERVER.replace('} else if (message.method === "tools/call") {', '} else if (false) {');
  const a = agent();
  const stop = await registerGymTools(a, { magic: stdioServer(t, { script: silent }) });
  const waiting = assert.rejects(a.tools[0].execute("a", { text: "x" }), /^Error: stdio server was stopped$/);
  await Promise.all([stop(), stop()]);
  await waiting;
  await assert.rejects(a.tools[0].execute("b", { text: "x" }), /^Error: stdio server was stopped$/);
  await stop();
});
