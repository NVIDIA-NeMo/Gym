// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { readFileSync } from "node:fs";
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

// Gym's MCP server uses stateless Streamable HTTP with JSON responses. This
// adapter deliberately does not implement arbitrary MCP transports or SSE.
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
      const cause = `${describe(error)} at ${originOf(server.url)}`;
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
  let requestId = 0;
  let protocolVersion = "2025-03-26";
  async function rpc(method, params, signal, notification = false) {
    const id = ++requestId;
    // Discovery waits its own deadline, 30 s unless the configuration sets one, and never longer than a tool call.
    const timeout = method === "tools/call" ? server.timeout : Math.min(server.timeout, server.discovery_timeout ?? 30000);
    const deadline = AbortSignal.timeout(timeout);
    const response = await fetch(server.url, {
      method: "POST",
      redirect: "error",
      headers: {
        ...server.headers,
        "Content-Type": "application/json",
        Accept: "application/json, text/event-stream",
        "MCP-Protocol-Version": protocolVersion,
      },
      body: JSON.stringify({ jsonrpc: "2.0", ...(notification ? {} : { id }), method, params }),
      signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new GymMcpError(`Gym MCP ${method}: HTTP ${response.status}`);
    }
    if (notification) {
      await response.body?.cancel();
      return;
    }
    if (!response.headers.get("content-type")?.includes("application/json")) {
      await response.body?.cancel();
      throw new GymMcpError("Gym MCP requires stateless JSON responses");
    }
    let message;
    try {
      message = await response.json();
    } catch (error) {
      // The deadline or a cancellation can also end the body read; report that, not the JSON.
      if (deadline.aborted || signal?.aborted) throw error;
      throw new GymMcpError(`Gym MCP ${method}: unreadable JSON response`);
    }
    if (message.jsonrpc !== "2.0" || message.id !== id || message.error || !message.result) {
      // Do not include response bodies or authentication headers in diagnostics.
      throw new GymMcpError(`Gym MCP ${method}: invalid or unsuccessful response`);
    }
    return message.result;
  }
  const initialized = await rpc("initialize", {
    protocolVersion,
    capabilities: {},
    clientInfo: { name: "nemo-gym-pi", version: "1" },
  });
  if (typeof initialized.protocolVersion !== "string") throw new GymMcpError("Missing MCP protocol version");
  protocolVersion = initialized.protocolVersion;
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
  const rolloutCap = Number(process.env.NEMO_GYM_PI_ROLLOUT_CAP);
  let maxTokens;
  let cutOff = false;
  pi.on("before_provider_request", (event) => {
    // A rollout cap is applied downstream, even when remaining-context.mjs removed both fields.
    const limits = [event.payload?.max_tokens, event.payload?.max_completion_tokens, rolloutCap]
      .filter((value) => Number.isSafeInteger(value) && value > 0);
    maxTokens = Math.min(...limits);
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
