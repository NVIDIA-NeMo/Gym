// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";

function copyToolCall(call) {
  return { ...call, arguments: structuredClone(call.arguments) };
}

function copyAssistant(message) {
  return {
    ...message,
    // Text/thinking strings are immutable; avoid copying cumulative generation
    // text for every event. Only arguments need a deep copy for runtime repairs.
    content: message.content.map((block) => (block.type === "toolCall" ? copyToolCall(block) : { ...block })),
  };
}

function preserveModelOutput(streamFn) {
  // This state belongs to this prepared stream, never the plugin registry or
  // transcript. A missing baseline (including a restarted CLI) changes nothing.
  const sessions = new Map();
  const wrapped = async (model, context, options) => {
    if (model.api !== "openai-completions" || !options?.sessionId) return streamFn(model, context, options);
    const key = JSON.stringify([options.sessionId, model.provider, model.id, model.baseUrl]);
    let history = sessions.get(key);
    if (!history) sessions.set(key, (history = new Map()));
    const observed = new WeakSet();
    const remember = (message) => {
      if (observed.has(message)) return;
      observed.add(message);
      if (message.role !== "assistant" || message.stopReason !== "toolUse") return;
      const calls = message.content.filter((block) => block.type === "toolCall");
      if (!calls.length || calls.some((call) => typeof call.id !== "string" || !call.id)) return;
      const texts = message.content.filter((block) => block.type === "text").map((block) => block.text);
      const snapshot = {
        calls: structuredClone(calls),
        text: texts.join("\n"),
        replayText: texts.filter((text) => text.trim()).join("\n"),
      };
      // Reused IDs are ambiguous, even if the arguments happen to agree.
      for (const call of calls) history.set(call.id, history.has(call.id) ? null : snapshot);
    };
    const restore = (payload) => {
      for (const message of payload?.messages ?? []) {
        if (message.role !== "assistant" || !message.tool_calls?.length) continue;
        const snapshot = history.get(message.tool_calls[0].id);
        if (!snapshot || snapshot.calls.length !== message.tool_calls.length) continue;
        if ((message.content ?? "") !== snapshot.replayText) continue;
        const matches = message.tool_calls.every((call, index) => {
          const original = snapshot.calls[index];
          if (history.get(call.id) !== snapshot || call.id !== original.id || call.type !== "function") return false;
          if (call.function?.name !== (original.name === "bash" ? "exec" : original.name)) return false;
          return call.function.arguments === JSON.stringify(original.arguments);
        });
        if (!matches) continue;
        // Change only the two known lossy transformations. Never replay a
        // removed/changed call or overwrite nonempty visible content.
        if (snapshot.text && !snapshot.text.trim()) message.content = snapshot.text;
        message.tool_calls.forEach((call, index) => {
          if (snapshot.calls[index].name === "bash") call.function.name = "bash";
        });
      }
      return payload;
    };
    const stream = await streamFn(model, context, {
      ...options,
      onPayload: async (payload, currentModel) => restore((await options.onPayload?.(payload, currentModel)) ?? payload),
    });
    return {
      async *[Symbol.asyncIterator]() {
        for await (const event of stream) {
          if (event.type === "done") remember(event.message);
          // OpenClaw normalizes tool names in place, including partial events.
          // Keep the provider's source objects intact until completion.
          const copy = { ...event };
          for (const field of ["partial", "message", "error"]) {
            if (event[field]) copy[field] = copyAssistant(event[field]);
          }
          if (event.toolCall) copy.toolCall = copyToolCall(event.toolCall);
          yield copy;
        }
      },
      async result() {
        const message = await stream.result();
        remember(message);
        return copyAssistant(message);
      },
    };
  };
  wrapped.preservesGenericCompatibility = true;
  return wrapped;
}

function withMcpAliases({ tools, config }, reserved) {
  if (!config?.mcp?.servers) return tools;
  // The pinned CLI normalizes native tools first, then policy-filtered MCP tools.
  // Keep the actual dispatch names from both passes within this session.
  for (const tool of tools) reserved.add(tool.name.toLowerCase());
  if (!tools.some((tool) => tool.name.includes("__"))) return tools;
  // Session plugins live outside the installation. Read metadata from the CLI's
  // own SDK so it shares the registry used to materialize the granted tools.
  const { getPluginToolMeta } = createRequire(process.argv[1])("openclaw/plugin-sdk/agent-harness-runtime");
  const aliases = new Map();
  for (const tool of tools) {
    const mcp = getPluginToolMeta(tool)?.mcp;
    if (mcp?.operation !== "tool" || !Object.hasOwn(config.mcp.servers, mcp.serverName)) continue;
    if (mcp.deniedBySession || mcp.excludedFromOpenClawCatalog) continue;
    const name = mcp.toolName;
    if (!/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(name)) continue;
    const key = name.toLowerCase();
    if (reserved.has(key)) continue;
    aliases.set(key, aliases.has(key) ? null : { ...tool, name });
  }
  const uniqueAliases = [...aliases.values()].filter(Boolean);
  return tools.concat(uniqueAliases);
}

// Gym accepts the provider's tool IDs unchanged. OpenClaw's generic custom-provider
// policy strips punctuation, breaking the join to the captured model response.
export default {
  id: "nemo-gym",
  name: "NeMo Gym model identity",
  register(api) {
    // These two spellings already resolve to native OpenClaw tools.
    const reserved = new Set(["bash", "apply-patch"]);
    api.registerProvider({
      id: "nemo",
      label: "NeMo Gym",
      auth: [],
      wrapStreamFn({ streamFn }) {
        return streamFn ? preserveModelOutput(streamFn) : undefined;
      },
      normalizeToolSchemas(context) {
        return withMcpAliases(context, reserved);
      },
      buildReplayPolicy() {
        // Newer CLIs execute a staged copy of this module in their plugin cache.
        writeFileSync(process.env.NEMO_GYM_OPENCLAW_REPLAY_RECEIPT, "nemo-gym-replay-v1\n");
        // Matches OpenClaw's buildOpenAICompatibleReplayPolicy("openai-completions", { sanitizeToolCallIds: false,
        // dropReasoningFromHistory: false }): tool-call IDs and reasoning replay unchanged, and the
        // openai-completions turn repairs of the generic policy stay on.
        return {
          sanitizeToolCallIds: false,
          dropReasoningFromHistory: false,
          applyAssistantFirstOrderingFix: true,
          validateGeminiTurns: true,
          validateAnthropicTurns: true,
        };
      },
    });
  },
};
