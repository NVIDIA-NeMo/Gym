// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import { Writable } from "node:stream";

// Errors this adapter raises itself. Their messages never carry response bodies, header values or full URLs.
class GymMcpError extends Error {}

// Pi's JSON mode points process.stdout.write, which console.log uses, at stderr. The stream's own write
// still reaches stdout, where Gym's runner records events, as one whole line. It can pass lines Pi
// queued earlier, so Gym reads these events by type.
export function emitEvent(event, callback) {
  Writable.prototype.write.call(process.stdout, JSON.stringify(event) + "\n", callback);
}

function describe(error) {
  if (error instanceof GymMcpError) return error.message;
  // Other errors (fetch, headers, JSON) can quote what they failed on; keep only their kind.
  const code = error?.cause?.code ?? error?.cause?.errors?.[0]?.code;
  return `${error?.name ?? "Error"}${code ? ` (${code})` : ""}`;
}

// A name from a server, quoted for an error message: printable ASCII, at most 100 characters.
function quoted(name) {
  const json = JSON.stringify(String(name).slice(0, 100));
  return json.replace(/[^\x20-\x7e]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

// Scheme, host and port only: enough to tell an unreachable address, without the path or query.
function originOf(url) {
  try {
    return new URL(url).origin;
  } catch {
    return "an invalid URL";
  }
}

// Where a server is, for an error message: its origin, or the command that starts it.
function whereIs(server) {
  return server.transport === "stdio" ? `the command ${quoted(server.command)}` : originOf(server.url);
}

// Resolves or rejects as `promise` does, or rejects with the signal's reason once it aborts.
function until(promise, signal) {
  return new Promise((resolve, reject) => {
    const abort = () => reject(signal.reason);
    if (signal.aborted) return abort();
    signal.addEventListener("abort", abort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}

// Takes the chunks of an event stream and calls `onEvent(event, data)` for each complete event that has data.
function eventStreamParser(onEvent) {
  const decoder = new TextDecoder();
  let buffer = "";
  return (chunk) => {
    buffer += typeof chunk === "string" ? chunk : decoder.decode(chunk, { stream: true });
    // Lines end in LF, CRLF or CR. A CR that ends a chunk may be half of a CRLF, so it waits for the next chunk.
    const held = buffer.endsWith("\r") ? "\r" : "";
    const blocks = buffer.slice(0, buffer.length - held.length).replace(/\r\n?/g, "\n").split("\n\n");
    buffer = blocks.pop() + held;
    for (const block of blocks) {
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (data.length) onEvent(event, data.join("\n"));
    }
  };
}

// Streamable HTTP. Gym's own MCP server is stateless and answers in JSON, and a grant is held to that. A task's
// own server (`transport: "streamable-http"`) may also keep a session and answer a request on an event stream.
function httpTransport(server) {
  const ownServer = server.transport === "streamable-http";
  let sessionId;
  const transport = {
    protocolVersion: "2025-03-26",
    async request(body, signal) {
      const response = await fetch(server.url, {
        method: "POST",
        redirect: "error",
        headers: {
          ...server.headers,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
          "MCP-Protocol-Version": transport.protocolVersion,
          ...(sessionId ? { "Mcp-Session-Id": sessionId } : {}),
        },
        body: JSON.stringify(body),
        signal,
      });
      if (!response.ok) {
        await response.body?.cancel();
        throw new GymMcpError(`Gym MCP ${body.method}: HTTP ${response.status}`);
      }
      if (body.id === undefined) {
        await response.body?.cancel();
        return;
      }
      if (ownServer) sessionId = response.headers.get("mcp-session-id") ?? sessionId;
      const contentType = response.headers.get("content-type") ?? "";
      if (ownServer && contentType.includes("text/event-stream")) {
        // The reply is one event of the stream, which the server may leave open after it.
        let reply;
        const feed = eventStreamParser((event, data) => {
          let message;
          try {
            message = JSON.parse(data);
          } catch {
            return;
          }
          if (event === "message" && message?.id === body.id && message.method === undefined) reply = message;
        });
        for await (const chunk of response.body) {
          feed(chunk);
          if (reply) break;
        }
        if (!reply) throw new GymMcpError(`Gym MCP ${body.method}: no reply on the event stream`);
        return reply;
      }
      if (!contentType.includes("application/json")) {
        await response.body?.cancel();
        throw new GymMcpError("Gym MCP requires stateless JSON responses");
      }
      try {
        return await response.json();
      } catch (error) {
        // The deadline or a cancellation can also end the body read; report that, not the JSON.
        if (signal.aborted) throw error;
        throw new GymMcpError(`Gym MCP ${body.method}: unreadable JSON response`);
      }
    },
  };
  return transport;
}

// A session whose replies arrive apart from its requests (stdio, SSE). `post` sends one message. Each reply is
// matched to its request by id. The server's own pings are answered, because a server may end a session whose
// client does not answer them; its other requests are refused, and its notifications are ignored.
function duplexSession(post) {
  const pending = new Map();
  let failure;
  return {
    receive(text) {
      let message;
      try {
        message = JSON.parse(text);
      } catch {
        return;
      }
      if (typeof message?.method === "string") {
        if (message.id === undefined || message.id === null) return;
        const answer =
          message.method === "ping" ? { result: {} } : { error: { code: -32601, message: "Method not found" } };
        Promise.resolve()
          .then(() => post({ jsonrpc: "2.0", id: message.id, ...answer }, AbortSignal.timeout(30000)))
          .catch(() => {});
        return;
      }
      pending.get(message?.id)?.resolve(message);
    },
    // Ends the session: its pending and later requests fail with the first `error`.
    fail(error) {
      failure ??= error;
      for (const { reject } of pending.values()) reject(failure);
      pending.clear();
    },
    async request(body, signal) {
      if (failure) throw failure;
      if (body.id === undefined) return void (await post(body, signal));
      const reply = new Promise((resolve, reject) => pending.set(body.id, { resolve, reject }));
      // A session that ends while the request is still being sent rejects a reply nobody awaits yet.
      reply.catch(() => {});
      try {
        await post(body, signal);
        return await until(reply, signal);
      } finally {
        pending.delete(body.id);
      }
    },
  };
}

// HTTP with SSE, the transport of older MCP servers: the server sends its replies as events of one stream, whose
// first event names the endpoint that takes the client's messages.
function sseTransport(server) {
  let endpoint;
  const session = duplexSession(async (body, signal) => {
    const response = await fetch(endpoint, {
      method: "POST",
      redirect: "error",
      headers: { ...server.headers, "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    await response.body?.cancel();
    if (!response.ok) throw new GymMcpError(`Gym MCP ${body.method ?? "reply"}: HTTP ${response.status}`);
  });
  const opened = new Promise((resolve, reject) => {
    const end = (error) => {
      reject(error);
      session.fail(error);
    };
    let url;
    try {
      url = new URL(server.url);
    } catch {
      return end(new GymMcpError("Gym MCP event stream: invalid URL"));
    }
    // Not fetch, which ends a response whose body is silent for five minutes: this stream is silent between calls.
    const stream = (url.protocol === "https:" ? https : http).get(
      url,
      { headers: { ...server.headers, Accept: "text/event-stream" } },
      (response) => {
        if (response.statusCode !== 200) {
          response.destroy();
          return end(new GymMcpError(`Gym MCP event stream: HTTP ${response.statusCode}`));
        }
        // The stream stays open for the whole session and must not keep Pi from exiting.
        response.socket.unref();
        response.on(
          "data",
          eventStreamParser((event, data) => {
            if (event === "message") return session.receive(data);
            if (event !== "endpoint") return;
            let target;
            try {
              target = new URL(data, url);
            } catch {
              return end(new GymMcpError("Gym MCP event stream names an invalid endpoint"));
            }
            // The messages carry the server's headers, which are for its own origin only.
            if (target.origin !== url.origin) {
              return end(new GymMcpError("Gym MCP event stream names an endpoint at another origin"));
            }
            endpoint = target;
            resolve();
          }),
        );
        response.on("close", () => end(new GymMcpError("Gym MCP event stream closed")));
      },
    );
    stream.on("error", (error) => end(new GymMcpError(`Gym MCP event stream: ${error.code ?? error.name}`)));
  });
  opened.catch(() => {});
  return {
    async request(body, signal) {
      await until(opened, signal);
      return session.request(body, signal);
    },
  };
}

// A server this process starts and talks to on its stdin and stdout, one JSON message per line.
function stdioTransport(server) {
  const child = spawn(server.command, server.args ?? [], { stdio: ["pipe", "pipe", "inherit"] });
  const failed = (error) => new GymMcpError(`Gym MCP server process: ${error.code ?? error.name}`);
  // A command that cannot start reports why in its error event, after a write to it has already failed.
  const started = new Promise((resolve, reject) => {
    child.once("spawn", resolve);
    child.once("error", (error) => reject(failed(error)));
  });
  started.catch(() => {});
  const session = duplexSession(async (body) => {
    await started;
    await new Promise((resolve, reject) => {
      child.stdin.write(JSON.stringify(body) + "\n", (error) => (error ? reject(failed(error)) : resolve()));
    });
  });
  child.on("error", (error) => session.fail(failed(error)));
  child.on("exit", (code, signal) => session.fail(new GymMcpError(`Gym MCP server process exited (${signal ?? code})`)));
  // A write to a server that is gone fails the request; the stream's own error event must not end Pi.
  child.stdin.on("error", () => {});
  let buffer = "";
  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => {
    const lines = (buffer + chunk).split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line.trim()) session.receive(line);
  });
  // The server runs for the whole session, must not keep Pi from exiting, and ends with Pi.
  child.unref();
  child.stdin.unref?.();
  child.stdout.unref?.();
  process.once("exit", () => child.kill());
  return { request: session.request };
}

function connect(server) {
  if (server.transport === "stdio") return stdioTransport(server);
  if (server.transport === "sse") return sseTransport(server);
  return httpTransport(server);
}

// Gym's MCP server uses stateless Streamable HTTP with JSON responses, the only transport of a grant. A task's
// own MCP server names its transport: `stdio`, `sse` or `streamable-http`.
// A server marked `required: false` is skipped when its discovery fails; any other
// failure registers no tools. A tool listed in any server's `terminal_tools` is a finish
// tool: Pi ends the run after a turn whose calls were all successful finish calls. Each
// listed tool must be offered. The names are matched without the server, so as for grant
// names, an optional server offering a finish tool that another server offers is skipped,
// and two required ones fail setup. `emit` writes diagnostic events, and `replyCutOff`
// tells whether the model's latest reply was cut off at the output limit.
export async function registerGymTools(pi, servers, { emit = emitEvent, replyCutOff = () => false } = {}) {
  const names = new Set(pi.getAllTools().map((tool) => tool.name));
  const discovered = [];
  const enabled = Object.entries(servers).filter(([, server]) => server.enabled !== false);
  const terminal = new Set(enabled.flatMap(([, server]) => server.terminal_tools || []));
  const skipped = [];
  const skip = (serverName, cause) => {
    skipped.push(serverName);
    try {
      emit({ type: "ng_gym_mcp_server_skipped", server: serverName, error: cause });
    } catch {
      // A lost diagnostic must not fail a session that can run without this server.
    }
  };
  for (const [serverName, server] of enabled) {
    let tools, toolNames;
    try {
      ({ tools, toolNames } = await discoverTools(serverName, server, names, terminal, replyCutOff));
    } catch (error) {
      const cause = `${describe(error)} at ${whereIs(server)}`;
      if (server.required !== false) throw new GymMcpError(`${serverName}: ${cause}`);
      skip(serverName, cause);
      continue;
    }
    for (const tool of tools) names.add(tool.name);
    const finishTools = toolNames.filter((name) => terminal.has(name));
    discovered.push({ serverName, required: server.required !== false, tools, finishTools });
  }
  // Another server's tool of the same name would end the run too.
  const sharing = (entry) =>
    discovered.filter((other) => other !== entry && other.finishTools.some((name) => entry.finishTools.includes(name)));
  const kept = [];
  for (const entry of discovered) {
    const others = sharing(entry).map((other) => other.serverName);
    if (entry.required || !others.length) kept.push(entry);
    else skip(entry.serverName, `it shares finish tools with ${others.join(", ")}`);
  }
  const clashing = kept.filter((entry) => entry.required && sharing(entry).some((other) => other.required));
  if (clashing.length) {
    const clashed = clashing.map((entry) => entry.serverName).join(", ");
    throw new GymMcpError(`The required Gym MCP servers ${clashed} offer the same finish tools`);
  }
  const offered = new Set(kept.flatMap((entry) => entry.finishTools));
  const missing = [...terminal].filter((name) => !offered.has(name));
  if (missing.length) {
    // Without its finish tool a run never ends on submission, so the server offering it is required.
    const note = skipped.length ? ` (skipped optional servers: ${skipped.join(", ")})` : "";
    throw new GymMcpError(`No Gym MCP server offers the finish tools ${missing.join(", ")}${note}`);
  }
  // A failed discovery must not leave a partially registered tool set.
  for (const entry of kept) for (const tool of entry.tools) pi.registerTool(tool);
}

async function discoverTools(serverName, server, registered, terminal, replyCutOff) {
  if (!/^[A-Za-z0-9_-]+$/.test(serverName)) {
    throw new GymMcpError("Invalid Gym MCP server name");
  }
  const names = new Set(registered);
  const pending = [];
  const toolNames = [];
  const transport = connect(server);
  let requestId = 0;
  async function rpc(method, params, signal, notification = false) {
    const id = ++requestId;
    const timeout = method === "tools/call" ? server.timeout : Math.min(server.timeout, 30000);
    const deadline = AbortSignal.timeout(timeout);
    // Neither the deadline nor an open stdio or SSE session keeps Pi's process alive, so a pending request does.
    const hold = setInterval(() => {}, 2 ** 30);
    let message;
    try {
      message = await transport.request(
        { jsonrpc: "2.0", ...(notification ? {} : { id }), method, params },
        signal ? AbortSignal.any([signal, deadline]) : deadline,
      );
    } finally {
      clearInterval(hold);
    }
    if (notification) return;
    if (message.jsonrpc !== "2.0" || message.id !== id || message.error || !message.result) {
      // Do not include response bodies or authentication headers in diagnostics.
      throw new GymMcpError(`Gym MCP ${method}: invalid or unsuccessful response`);
    }
    return message.result;
  }
  const initialized = await rpc("initialize", {
    protocolVersion: "2025-03-26",
    capabilities: {},
    clientInfo: { name: "nemo-gym-pi", version: "1" },
  });
  if (typeof initialized.protocolVersion !== "string") throw new GymMcpError("Missing MCP protocol version");
  transport.protocolVersion = initialized.protocolVersion;
  await rpc("notifications/initialized", {}, undefined, true);
  let cursor;
  const cursors = new Set();
  do {
    const result = await rpc("tools/list", cursor ? { cursor } : {});
    for (const tool of result.tools) {
      const name = `${serverName}_${tool.name}`;
      if (typeof tool.name !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(name)) {
        throw new GymMcpError(
          `Gym MCP tool name ${quoted(name)} is not usable ` +
            "(letters, digits, '-' and '_', at most 64 characters with the server prefix)",
        );
      }
      if (names.has(name)) throw new GymMcpError(`Gym MCP tool name ${name} is already taken`);
      names.add(name);
      toolNames.push(tool.name);
      pending.push({
        name,
        label: name,
        description: tool.description || tool.name,
        parameters: tool.inputSchema,
        async execute(_callId, params, signal) {
          if (terminal.has(tool.name) && replyCutOff()) {
            // Pi runs none of the calls of a `length` reply, but vLLM reports `tool_calls` for a reply cut at the
            // output limit that it parsed a call from. Pi runs that call with whatever arguments it could parse,
            // and a finish call gives the model no turn to correct them.
            throw new Error(
              "Not run: the reply with this call hit the output limit, so its arguments may be cut off. " +
                "Call it again in a shorter reply.",
            );
          }
          const result = await rpc("tools/call", { name: tool.name, arguments: params }, signal);
          const content = result.content.map((item) =>
            item.type === "text" || item.type === "image"
              ? item
              : { type: "text", text: JSON.stringify(item) },
          );
          if (result.isError) {
            throw new Error(content.filter((item) => item.type === "text").map((item) => item.text).join("\n"));
          }
          // `terminate` skips the follow-up model call; `details.terminal` tells Gym the run ended here.
          return terminal.has(tool.name)
            ? { content, details: { terminal: true }, terminate: true }
            : { content, details: {} };
        },
      });
    }
    cursor = result.nextCursor;
    if (cursor && cursors.has(cursor)) throw new GymMcpError("Repeated Gym MCP tools/list cursor");
    cursors.add(cursor);
  } while (cursor);
  return { tools: pending, toolNames };
}

export default function (pi) {
  // Pi gives extensions each request before sending it, and each reply's message_end before it runs
  // that reply's tool calls. Loaded after output-limit.mjs, this sees the request's final max_tokens.
  let maxTokens;
  let cutOff = false;
  pi.on("before_provider_request", (event) => {
    maxTokens = event.payload?.max_tokens ?? event.payload?.max_completion_tokens;
  });
  pi.on("message_end", (event) => {
    const message = event.message;
    if (message?.role !== "assistant") return;
    // vLLM reports `tool_calls`, not `length`, for a reply it parsed a tool call from even when the
    // reply stopped at max_tokens, so a reply that used its whole output budget is cut off too.
    cutOff =
      message.stopReason === "length" || (Number.isSafeInteger(maxTokens) && message.usage?.output >= maxTokens);
  });
  // getAllTools() needs a bound runtime; session_start runs before inference.
  pi.on("session_start", async () => {
    try {
      let servers;
      try {
        servers = JSON.parse(readFileSync(process.env.NEMO_GYM_PI_MCP_CONFIG, "utf8"));
      } catch {
        // A parse error would quote the file, which holds the session tokens.
        throw new GymMcpError("unreadable Gym MCP configuration");
      }
      await registerGymTools(pi, servers, { replyCutOff: () => cutOff });
    } catch (error) {
      // Pi normally tolerates extension errors. Required Gym tools must instead
      // fail the rollout, rather than silently run without them.
      const cause = describe(error);
      process.stderr.write(`Required Gym MCP tools could not be initialized: ${cause}\n`);
      // Pi waits for this handler, so no model call starts before the exit. Exit once the
      // event is written, or after a bound if the write fails or stalls.
      await new Promise((resolve) => {
        setTimeout(resolve, 5000);
        try {
          emitEvent({ type: "ng_gym_mcp_setup_failed", error: cause }, resolve);
        } catch {
          resolve();
        }
      });
      process.exit(78); // EX_CONFIG: setup failure, not a scored agent execution failure.
    }
  });
}
