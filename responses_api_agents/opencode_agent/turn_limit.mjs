// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { appendFileSync, existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

// The agent server's max_policy_turns for an OpenCode 1 sandbox session. OpenCode saves each answered model call as
// an assistant message and publishes it with its finish reason once the call's tools ran; the plugin counts the main
// session's answered calls. Once there are max_policy_turns of them, the next call is refused before OpenCode sends
// it: the plugin throws, OpenCode records the refusal as that call's error and `opencode run` stops. OpenCode's
// compaction and title calls, and the calls of subagents, which run inside one of the main session's calls, are
// neither counted nor refused. The counts are kept in OpenCode's data directory: a relaunch of the session keeps
// them, and a relaunch that sets the conversation aside sets them aside with it.
const SETTINGS = new URL("./turn_limit.json", import.meta.url);
const UNCOUNTED_AGENTS = new Set(["compaction", "title"]);

// A set of IDs kept one per line in a file of OpenCode's data directory.
function savedIds(name) {
  const file = join(process.env.XDG_DATA_HOME, name);
  const ids = new Set(existsSync(file) ? readFileSync(file, "utf8").split("\n").filter(Boolean) : []);
  return {
    ids,
    add(id) {
      if (!ids.has(id)) {
        ids.add(id);
        appendFileSync(file, `${id}\n`);
      }
    },
  };
}

export const TurnLimit = async () => {
  const { max_policy_turns: limit, refusal } = JSON.parse(readFileSync(SETTINGS, "utf8"));
  const answered = savedIds("turn_limit_answered.txt");
  const subagentSessions = savedIds("turn_limit_subagent_sessions.txt");
  return {
    // OpenCode runs this hook while it publishes the event, before its session loop makes the next call.
    event: async ({ event }) => {
      const info = event.properties?.info;
      if (event.type === "session.created" && info?.parentID) {
        subagentSessions.add(info.id);
      } else if (
        event.type === "message.updated" &&
        info?.role === "assistant" &&
        info.finish &&
        info.finish !== "error" &&
        info.summary !== true &&
        !UNCOUNTED_AGENTS.has(info.agent) &&
        !subagentSessions.ids.has(info.sessionID)
      ) {
        answered.add(info.id);
      }
    },
    "chat.params": async (input) => {
      if (
        !UNCOUNTED_AGENTS.has(input.agent) &&
        !subagentSessions.ids.has(input.sessionID) &&
        answered.ids.size >= limit
      ) {
        throw new Error(refusal);
      }
    },
  };
};
