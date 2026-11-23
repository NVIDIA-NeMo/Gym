// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFileSync, renameSync, writeFileSync } from "node:fs";

// OpenCode renders today's date into every system prompt. Keep each session's first date line for all its calls,
// across launches through the store file. The receipt shows the plugin loaded with a readable store; it does not
// show that OpenCode called the hook.
// Only OpenCode's own line ("  Today's date: " + Date.toDateString()), not the same words in task instructions.
const DATE_LINE = /^( *)(Today's date: [A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{4})$/m;

// Replace rather than write in place: the file is either the old or the new content, never partial.
const writeJson = (path, value) => {
  const staged = `${path}.${process.pid}`;
  writeFileSync(staged, JSON.stringify(value));
  renameSync(staged, path);
};

const readStore = (path) => {
  let text;
  try {
    text = readFileSync(path, "utf8");
  } catch (error) {
    if (error.code === "ENOENT") return {};
    throw error;
  }
  const dates = JSON.parse(text);
  if (dates === null || typeof dates !== "object" || Array.isArray(dates)) {
    throw new Error(`Stable date store ${path} is not a JSON object`);
  }
  return dates;
};

export const StableDate = async () => {
  const store = process.env.NEMO_GYM_OPENCODE_STABLE_DATES;
  const receipt = process.env.NEMO_GYM_OPENCODE_STABLE_DATE_RECEIPT;
  // An unreadable store throws here, so OpenCode skips the plugin and no receipt is written.
  const dates = new Map(Object.entries(store ? readStore(store) : {}));
  // Each session's date line as sent this launch; null when its prompt had no date line.
  const confirmed = {};
  if (receipt) writeJson(receipt, confirmed);
  return {
    "experimental.chat.system.transform": async (input, output) => {
      const sessionID = input?.sessionID;
      if (!sessionID || !Array.isArray(output?.system)) return;
      const line = output.system.find((text) => typeof text === "string" && DATE_LINE.test(text))?.match(DATE_LINE);
      let date = null;
      if (line) {
        if (!dates.has(sessionID)) {
          dates.set(sessionID, line[2]);
          if (store) writeJson(store, Object.fromEntries(dates));
        }
        date = dates.get(sessionID);
        // OpenCode keeps using the array it passed in, so change it in place.
        output.system.forEach((text, i) => {
          if (typeof text === "string") output.system[i] = text.replace(DATE_LINE, (_, indent) => indent + date);
        });
      }
      // A session's recorded date stays; a later prompt without a date line does not reset it to null.
      if (!Object.hasOwn(confirmed, sessionID) || (date !== null && confirmed[sessionID] !== date)) {
        confirmed[sessionID] = date;
        if (receipt) writeJson(receipt, confirmed);
      }
    },
  };
};
