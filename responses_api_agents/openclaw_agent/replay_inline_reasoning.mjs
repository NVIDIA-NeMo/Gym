// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Patch the published OpenClaw Chat Completions transports in memory, including read-only installs.
// Original transport files: src/agents/openai-transport-stream.ts (June) and
// packages/ai/src/transports/openai-completions-stream.ts (November).
// Upstream: https://github.com/openclaw/openclaw (MIT)
// 2026.6.5  5181e4f7c82bd373cb215a5619b0fa03c13862b7
// 2026.6.11 e085fa1a3ffd32d0ea6917e1e6fb4ecbffbb77d2
// 2026.11.5 e13cf15ece9bbd969b7362927c315362c90c97ff
import { registerHooks } from "node:module";

const transports = new Map([
  ["/openclaw/dist/openai-transport-stream-iDKSQw7Q.js", "appendRoutedContentDelta(replay);"],
  ["/openclaw/dist/openai-transport-stream-Dj78Cdnf.js", "appendRoutedContentDelta(replay);"],
  ["/@openclaw/ai/dist/openai-completions-transport-DHTFq-BM.mjs", "appendReasoningDeltas([replay]);"],
]);

registerHooks({
  load(url, context, nextLoad) {
    const loaded = nextLoad(url, context);
    for (const [file, append] of transports) {
      if (!url.endsWith(file)) continue;
      const source = Buffer.from(loaded.source).toString("utf8");
      const marker = "const appendPartitionedVisibleDelta = (delta) => {";
      if (source.split(marker).length !== 2) throw new Error(`Unexpected OpenClaw transport in ${url}`);
      // The upstream parser already separates inline thinking from visible text. Keep its stream ordering.
      const body = `
        if ((model.provider === "nemo" || model.provider === "custom") &&
            compat.requiresReasoningContentOnAssistantMessages && delta.kind === "thinking") {
          const replay = { ...delta, signature: "reasoning_content" };
          ${append}
        }`;
      return { ...loaded, source: source.replace(marker, marker + body) };
    }
    return loaded;
  },
});
