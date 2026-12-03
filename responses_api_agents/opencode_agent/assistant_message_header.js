// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { appendFileSync } from "node:fs";

// OpenCode 1.17's classic runner publishes the saved assistant before calling
// chat.headers, whose input.message is the user message rather than the reply.
export const AssistantMessageHeader = () => {
  const active = new Map();
  return {
    async config(config) {
      const file = process.env.NEMO_GYM_REPLY_IDS_FILE;
      if (!file) return;
      const { replyIds } = await import(new URL("./reply_ids.mjs", import.meta.url));
      const options = config.provider.nemo_gym.options;
      const upstream = options.fetch ?? globalThis.fetch.bind(globalThis);
      options.fetch = async (input, init) => {
        const headers = new Headers(input instanceof Request ? input.headers : undefined);
        new Headers(init?.headers).forEach((value, key) => headers.set(key, value));
        const session = headers.get("x-session-id");
        const assistant = headers.get("x-opencode-assistant-message-id");
        const response = await upstream(input, init);
        if (!session || !assistant || response.status !== 200 || !response.body) return response;
        const ids = replyIds();
        return new Response(response.body.pipeThrough(new TransformStream({
          transform(chunk, controller) { ids.feed(chunk); controller.enqueue(chunk); },
          flush() {
            const reply = ids.finish();
            if (reply) {
              try { appendFileSync(file, JSON.stringify({ ...reply, invocation_id: session, assistant_message_id: assistant }) + "\n"); }
              catch { /* Missing identity evidence leaves a turn unresolved. */ }
            }
          },
        })), { status: response.status, statusText: response.statusText, headers: response.headers });
      };
    },
    // OpenCode does not await event hooks; update this map before any await.
    event({ event }) {
      const p = event.properties;
      if (event.type === "session.idle" || event.type === "session.deleted" ||
          (event.type === "session.status" && p.status?.type === "idle")) {
        active.delete(p.sessionID);
        return;
      }
      if (event.type === "message.removed") {
        active.get(p.sessionID)?.delete(p.messageID);
        return;
      }
      if (event.type !== "message.updated" || p.info?.role !== "assistant") return;
      const m = p.info;
      if (m.time?.completed !== undefined) {
        active.get(m.sessionID)?.delete(m.id);
        return;
      }
      let replies = active.get(m.sessionID);
      if (!replies) active.set(m.sessionID, replies = new Map());
      replies.set(m.id, {
        id: m.id, parentID: m.parentID, agent: m.agent,
        modelID: m.modelID, providerID: m.providerID,
      });
    },
    "chat.headers"(input, output) {
      const activation = process.env.NEMO_GYM_OPENCODE_ACTIVATION_ID;
      if (activation || process.env.NEMO_GYM_REPLY_IDS_FILE) {
        output.headers["X-Session-Id"] = activation ? `${activation}:${input.sessionID}` : input.sessionID;
      }
      const candidates = [...(active.get(input.sessionID)?.values() ?? [])].filter(m =>
        m.parentID === input.message.id && m.agent === input.agent &&
        m.modelID === input.model.id && m.providerID === input.model.providerID);
      // Title calls have no saved assistant; never guess when ownership is ambiguous.
      if (candidates.length === 1) {
        output.headers["X-OpenCode-Assistant-Message-Id"] = candidates[0].id;
      }
    },
  };
};
