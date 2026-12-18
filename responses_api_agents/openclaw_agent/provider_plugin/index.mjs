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

import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";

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
