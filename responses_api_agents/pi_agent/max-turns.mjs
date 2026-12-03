// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
import { Writable } from "node:stream";

// max_turns: a run makes at most this many model calls, as Stirrup's runs stop at agent_max_turns. Before the next
// one it ends instead: the turns it made are the conversation, and the request is aborted before Pi sends it. The
// adapter writes the cap beside this extension (max-turns.json). Load it first, so no other extension acts for a call
// it refuses.
export default function maxTurns(pi) {
  const { max_turns: limit } = JSON.parse(readFileSync(new URL("./max-turns.json", import.meta.url), "utf8"));
  if (!Number.isSafeInteger(limit) || limit <= 0) throw new Error("max-turns.json must hold a positive max_turns");
  let calls = 0;
  let ended = false;
  pi.on("before_provider_request", (_event, ctx) => {
    if (ended || ctx.signal?.aborted) return;
    if (calls < limit) {
      calls += 1;
      return;
    }
    ended = true;
    // An adapter event in JSON mode, never a message sent to the model (outcome.mjs explains the write).
    Writable.prototype.write.call(process.stdout, JSON.stringify({ type: "ng_pi_max_turns", max_turns: limit }) + "\n");
    ctx.abort();
  });
}
