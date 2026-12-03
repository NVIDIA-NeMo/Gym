// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFileSync, renameSync, writeFileSync } from "node:fs";

// max_turns: a run makes at most this many model calls (run-limits.json), as Pi's max-turns.mjs holds Pi's runs.
// OpenCode asks every plugin's chat.params before it sends a model call, so throwing there sends nothing to the model
// server: OpenCode records the error on the assistant message it had opened for the call, and the run ends.
// The run's record (run-stop.json: why it stopped, null until then; the calls sent; the cap) lets the adapter take
// that message for the cap rather than for a failure. The adapter stages the record as null and the plugin writes it
// when it loads, so a record still null after the run shows a plugin that did not load: OpenCode logs that and runs
// on without it, past the cap.
const here = (name) => new URL(`./${name}`, import.meta.url);

export const RunLimits = async () => {
  const { max_turns: limit } = JSON.parse(readFileSync(here("run-limits.json"), "utf8"));
  if (!Number.isSafeInteger(limit) || limit <= 0) throw new Error("run-limits.json must hold a positive max_turns");
  let calls = 0;
  let reason = null;
  const record = () => {
    // Replace rather than write in place: a reader never sees a partial record, and the adapter's upload may own
    // the staged file as another user.
    const staged = here(`run-stop.json.${process.pid}`);
    writeFileSync(staged, JSON.stringify({ reason, calls, max_turns: limit }));
    renameSync(staged, here("run-stop.json"));
  };
  record();
  return {
    "chat.params": async () => {
      if (reason === null) {
        if (calls < limit) {
          calls += 1;
          return;
        }
        reason = "max_turns";
        record();
      }
      throw new Error(`Model call limit reached (${limit} calls); no further call is sent.`);
    },
  };
};
