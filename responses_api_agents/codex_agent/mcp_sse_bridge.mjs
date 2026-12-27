// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Lets Codex, whose MCP client speaks stdio and streamable HTTP only, use an MCP server that speaks the SSE
// transport. Codex starts this script as a stdio MCP server; the script relays each JSON-RPC message between its own
// stdin/stdout and the SSE server. A message from the server is written as one line; nothing else in it changes.
//
//   node mcp_sse_bridge.mjs <SSE URL>
//
// The SSE transport: the client opens a GET stream on the URL; the server's first event, `endpoint`, names the URL
// the client posts its messages to; every later `message` event carries one JSON-RPC message from the server.
// Request headers for the server come as a JSON object in NEMO_GYM_MCP_SSE_HEADERS.

import http from "node:http";
import https from "node:https";
import { createInterface } from "node:readline";

const sseUrl = new URL(process.argv[2]);
const headers = JSON.parse(process.env.NEMO_GYM_MCP_SSE_HEADERS || "{}");

function fail(reason) {
  process.stderr.write(`mcp_sse_bridge: ${reason}\n`);
  process.exit(1);
}

// Messages Codex writes before the server has named its endpoint wait here.
let postUrl = null;
const waiting = [];

async function post(message) {
  const response = await fetch(postUrl, {
    method: "POST",
    headers: { ...headers, "content-type": "application/json" },
    body: message,
    // A redirect would carry the grant's headers to whatever server it names.
    redirect: "error",
  });
  await response.arrayBuffer();
  if (!response.ok) fail(`the server answered ${response.status} to a posted message`);
}

// One post at a time, so the server gets the messages in the order Codex wrote them.
let posting = Promise.resolve();

function send(message) {
  if (postUrl === null) waiting.push(message);
  else posting = posting.then(() => post(message)).catch((error) => fail(`could not post a message: ${error.message}`));
}

// Codex closing stdin ends the bridge, once the messages it wrote before that are posted.
let stdinEnded = false;

function finish() {
  posting.finally(() => process.exit(0));
}

// A server that never names its endpoint would hold the messages, and the bridge, forever.
const ENDPOINT_WAIT_MS = 30000;
const endpointWait = setTimeout(
  () => fail(`the server named no endpoint within ${ENDPOINT_WAIT_MS / 1000} seconds`),
  ENDPOINT_WAIT_MS,
);

function onEvent(name, data) {
  if (name === "endpoint") {
    clearTimeout(endpointWait);
    postUrl = new URL(data.trim(), sseUrl);
    // The grant's headers go only to the server the grant names.
    if (postUrl.origin !== sseUrl.origin) fail(`the server named an endpoint on another origin: ${postUrl.origin}`);
    for (const message of waiting.splice(0)) send(message);
    if (stdinEnded) finish();
  } else if (name === "message") {
    // The stdio transport ends a message at a newline. JSON holds a raw newline only between its tokens, so a
    // message spread over several data lines becomes one line without being parsed.
    process.stdout.write(data.replace(/\n/g, " ") + "\n");
  }
}

// node:http, not fetch: fetch ends a stream that is silent for five minutes, and an idle MCP server is silent.
const request = (sseUrl.protocol === "https:" ? https : http).get(
  sseUrl,
  { headers: { ...headers, accept: "text/event-stream" } },
  (response) => {
    if (response.statusCode !== 200) fail(`the server answered ${response.statusCode} to the SSE request`);
    response.setEncoding("utf8");
    let buffer = "";
    let afterReturn = false;
    response.on("data", (chunk) => {
      if (chunk === "") return;
      // A line ends at "\r\n", "\n" or "\r". A "\n" that opens a chunk after a closing "\r" is the second half of
      // one "\r\n".
      if (afterReturn && chunk.startsWith("\n")) chunk = chunk.slice(1);
      afterReturn = chunk.endsWith("\r");
      buffer += chunk.replace(/\r\n?/g, "\n");
      // A blank line ends an event; its `data:` lines are joined with a newline.
      for (let end = buffer.indexOf("\n\n"); end !== -1; end = buffer.indexOf("\n\n")) {
        let name = "message";
        const data = [];
        for (const line of buffer.slice(0, end).split("\n")) {
          if (line.startsWith("event:")) name = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
        }
        buffer = buffer.slice(end + 2);
        if (data.join("").trim()) onEvent(name, data.join("\n"));
      }
    });
    response.on("end", () => fail("the server closed the SSE stream"));
  },
);
request.on("error", (error) => fail(`could not open the SSE stream: ${error.message}`));

// One JSON-RPC message a line, as the stdio transport frames them.
const lines = createInterface({ input: process.stdin });
lines.on("line", (line) => {
  if (line.trim()) send(line);
});
lines.on("close", () => {
  stdinEnded = true;
  if (postUrl !== null) finish();
});
