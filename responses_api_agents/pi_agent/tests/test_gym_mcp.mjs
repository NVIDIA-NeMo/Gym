// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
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

// A task's own MCP server: the JSON-RPC replies of a server that offers one tool, `lookup`.
function ownServerReply(body) {
  switch (body.method) {
    case "initialize": return { protocolVersion: "2024-11-05", capabilities: {} };
    case "tools/list": return { tools: [{ name: "lookup", description: "Look up", inputSchema: { type: "object" } }] };
    case "tools/call": return { content: [{ type: "text", text: "found " + body.params.arguments.key }] };
  }
}

// A stdio MCP server, as a Node script: it answers on stdout, one message per line, and exits on `key: "exit"`.
const STDIO_SERVER = `
  const reply = ${ownServerReply};
  let buffer = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => {
    const lines = (buffer + chunk).split("\\n");
    buffer = lines.pop();
    for (const line of lines) {
      const body = JSON.parse(line);
      if (body.params?.arguments?.key === "exit") process.exit(3);
      if (body.id !== undefined) process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: reply(body) }) + "\\n");
    }
  });
`;

test("a task's stdio server is started and its tools are called over its stdin and stdout", async (t) => {
  const server = { transport: "stdio", command: process.execPath, args: ["-e", STDIO_SERVER], timeout: SERVER_TIMEOUT };
  const a = agent();
  await registerGymTools(a, { vault: server });
  assert.deepEqual(a.tools.map((tool) => tool.name), ["vault_lookup"]);
  assert.equal((await a.tools[0].execute("a", { key: "one" })).content[0].text, "found one");
  // A server that exits fails the call in flight and every later one, instead of leaving them to their deadline.
  await assert.rejects(a.tools[0].execute("b", { key: "exit" }), /server process exited \(3\)/);
  await assert.rejects(a.tools[0].execute("c", { key: "two" }), /server process exited \(3\)/);
});

test("a task's stdio server that cannot start names its command", async () => {
  const server = { transport: "stdio", command: "/nonexistent/mcp-server", args: [], timeout: SERVER_TIMEOUT };
  await assert.rejects(
    registerGymTools(agent(), { vault: server }),
    (error) => error.message === 'vault: Gym MCP server process: ENOENT at the command "/nonexistent/mcp-server"',
  );
});

// An MCP server on HTTP with SSE: replies go out on the stream of GET /sse, which first names the endpoint for the
// client's messages. `pings` collects the client's answers to the ping the server sends after each tools/list.
async function sseFixture(t, { endpoint = "/messages?session=one", status = 200 } = {}) {
  const posts = [];
  const pings = [];
  let stream;
  const server = createServer(async (req, res) => {
    if (req.method === "GET") {
      if (status !== 200) return void res.writeHead(status).end("private-token");
      res.writeHead(200, { "content-type": "text/event-stream" });
      // The endpoint event arrives split across two chunks, with CRLF line ends.
      res.write("event: endpoint\r\ndata: " + endpoint.slice(0, 4));
      setTimeout(() => res.write(endpoint.slice(4) + "\r\n\r\n"), 20);
      stream = res;
      return;
    }
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw);
    posts.push({ body, url: req.url, headers: req.headers });
    res.writeHead(202).end("Accepted");
    if (body.method === undefined) return void pings.push(body);
    if (body.id === undefined) return;
    stream.write(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: body.id, result: ownServerReply(body) })}\n\n`);
    if (body.method === "tools/list") stream.write(`data: ${JSON.stringify({ jsonrpc: "2.0", id: "p1", method: "ping" })}\n\n`);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.closeAllConnections(); server.close(); });
  const url = `http://127.0.0.1:${server.address().port}/sse`;
  return { posts, pings, close: () => stream.destroy(), config: { transport: "sse", url, headers: { "X-Session": "one" }, timeout: SERVER_TIMEOUT } };
}

test("a task's SSE server takes messages at its endpoint and answers on the stream", async (t) => {
  const f = await sseFixture(t);
  const a = agent();
  await registerGymTools(a, { browser: f.config });
  assert.deepEqual(a.tools.map((tool) => tool.name), ["browser_lookup"]);
  assert.equal((await a.tools[0].execute("a", { key: "one" })).content[0].text, "found one");
  assert.ok(f.posts.every((post) => post.url === "/messages?session=one" && post.headers["x-session"] === "one"));
  // The server's ping was answered, as a server may end a session whose client does not answer.
  assert.deepEqual(f.pings, [{ jsonrpc: "2.0", id: "p1", result: {} }]);
  // A stream that closes fails later calls instead of leaving them to their deadline.
  f.close();
  await assert.rejects(a.tools[0].execute("b", { key: "two" }), /event stream closed/);
});

test("an SSE server that refuses the stream or names another origin registers no tools", async (t) => {
  const refused = await sseFixture(t, { status: 401 });
  await assert.rejects(
    registerGymTools(agent(), { browser: refused.config }),
    (error) => /event stream: HTTP 401/.test(error.message) && !error.message.includes("private-token"),
  );
  const elsewhere = await sseFixture(t, { endpoint: "http://127.0.0.1:1/messages" });
  await assert.rejects(registerGymTools(agent(), { browser: elsewhere.config }), /endpoint at another origin/);
  assert.deepEqual(elsewhere.posts, []);
  const port = await closedPort();
  const down = { transport: "sse", url: `http://127.0.0.1:${port}/sse?key=secret`, timeout: SERVER_TIMEOUT };
  await assert.rejects(
    registerGymTools(agent(), { browser: down }),
    (error) => error.message === `browser: Gym MCP event stream: ECONNREFUSED at http://127.0.0.1:${port}`,
  );
});

test("a task's streamable HTTP server may keep a session and answer on an event stream", async (t) => {
  const f = await fixture(t, (body, req, res) => {
    if (body.method !== "initialize" && req.headers["mcp-session-id"] !== "session-7") {
      res.writeHead(400).end();
      return true;
    }
    if (body.id === undefined) return false;
    res.writeHead(200, { "content-type": "text/event-stream", "mcp-session-id": "session-7" });
    // A notification of the server's precedes the reply, and the stream stays open after it.
    res.write(`data: ${JSON.stringify({ jsonrpc: "2.0", method: "notifications/message", params: {} })}\n\n`);
    res.write(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: body.id, result: ownServerReply(body) })}\n\n`);
    return true;
  });
  const a = agent();
  await registerGymTools(a, { search: { ...f.config, transport: "streamable-http" } });
  assert.equal((await a.tools[0].execute("a", { key: "one" })).content[0].text, "found one");
  // The same replies from a grant's server are refused: Gym's own MCP server is stateless and answers in JSON.
  await assert.rejects(registerGymTools(agent(), { search: f.config }), /requires stateless JSON responses/);
});
