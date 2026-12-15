// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// A stdio MCP server that relays to an MCP server reached over HTTP with SSE: `node mcp_sse_bridge.mjs <sse-url>`.
//
// Codex starts an MCP server as a command (stdio) or connects to a streamable HTTP URL; it has no SSE client. A task
// that declares its own MCP server over SSE gets this relay as the server's command, run by the Codex runtime's
// Node. It uses Node's standard library only.
//
// The SSE transport: the client opens a GET stream; the server's first event, `endpoint`, names the URL that takes
// the client's JSON-RPC messages as POST requests; the server's own messages arrive as `message` events. Over stdio
// each message is one line of JSON. The relay changes no message.
import http from "node:http";
import https from "node:https";
import { createInterface } from "node:readline";

const sseUrl = process.argv[2];
if (!sseUrl) {
  console.error("usage: mcp_sse_bridge.mjs <sse-url>");
  process.exit(2);
}

let endpoint = null;
// Messages Codex wrote before the server named its endpoint.
const waiting = [];
// One POST at a time, so the server receives the messages in the order Codex wrote them.
let sending = Promise.resolve();

function fail(message) {
  console.error(`mcp_sse_bridge: ${message}`);
  process.exit(1);
}

function request(url, options, body) {
  const client = url.startsWith("https:") ? https : http;
  return new Promise((resolve, reject) => {
    const outgoing = client.request(url, options, resolve);
    outgoing.on("error", reject);
    outgoing.end(body);
  });
}

async function post(line) {
  let status;
  try {
    const reply = await request(
      endpoint,
      { method: "POST", headers: { "Content-Type": "application/json" } },
      line,
    );
    status = reply.statusCode;
    reply.resume();
  } catch (error) {
    status = `${error.code || error.message}`;
  }
  if (typeof status === "number" && status >= 200 && status < 300) {
    return;
  }
  // The server did not take the message. Answer a request so Codex does not wait for a reply that cannot come.
  let id;
  try {
    id = JSON.parse(line).id;
  } catch {
    id = undefined;
  }
  console.error(`mcp_sse_bridge: POST to ${endpoint} failed: ${status}`);
  if (id !== undefined && id !== null) {
    const error = { code: -32000, message: `The MCP server did not accept the request (${status})` };
    process.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id, error })}\n`);
  }
}

function send(line) {
  sending = sending.then(() => post(line));
}

function dispatch(event, data) {
  if (event === "endpoint") {
    endpoint = new URL(data.trim(), sseUrl).href;
    for (const line of waiting.splice(0)) {
      send(line);
    }
  } else if (event === "message" && data) {
    // One line per message: an SSE event may carry a JSON document over several data lines.
    let message;
    try {
      message = JSON.stringify(JSON.parse(data));
    } catch {
      console.error("mcp_sse_bridge: dropped a message event that is not JSON");
      return;
    }
    process.stdout.write(`${message}\n`);
  }
}

const stream = await request(sseUrl, { method: "GET", headers: { Accept: "text/event-stream" } }).catch((error) =>
  fail(`cannot connect to ${sseUrl}: ${error.code || error.message}`),
);
if (stream.statusCode !== 200) {
  fail(`${sseUrl} answered HTTP ${stream.statusCode}`);
}
stream.setEncoding("utf8");
let buffered = "";
let event = "message";
let data = [];
stream.on("data", (chunk) => {
  buffered += chunk;
  const lines = buffered.split(/\r\n|\n|\r/);
  // The last piece is an unfinished line, or a "\r" whose "\n" may still come.
  buffered = lines.pop();
  if (buffered === "" && chunk.endsWith("\r")) {
    buffered = `${lines.pop()}\r`;
  }
  for (const line of lines) {
    if (line === "") {
      if (data.length) {
        dispatch(event, data.join("\n"));
      }
      event = "message";
      data = [];
    } else if (!line.startsWith(":")) {
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
      if (field === "event") {
        event = value;
      } else if (field === "data") {
        data.push(value);
      }
    }
  }
});
stream.on("end", () => fail("the MCP server closed its event stream"));
stream.on("error", (error) => fail(`the event stream failed: ${error.code || error.message}`));

const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
input.on("line", (line) => {
  if (!line.trim()) {
    return;
  }
  if (endpoint === null) {
    waiting.push(line);
  } else {
    send(line);
  }
});
// Codex closed the server's stdin: deliver what it wrote, then end.
input.on("close", () => {
  sending.finally(() => process.exit(0));
});
