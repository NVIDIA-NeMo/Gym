// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFileSync, writeFileSync } from "node:fs";

// OpenCode 1 states "Today's date: <the machine's clock>" in the system prompt of every model call, recomputed per
// call: a date the task does not live in, and one that changes when the clock crosses midnight. This states the
// task's date there instead, the same on every call, through the experimental.chat.system.transform hook: the day
// the adapter wrote beside this plugin (task-date.json), as Date.toDateString() states a date, as OpenCode's line
// does. The adapter requires task-date.ready: OpenCode logs a plugin that fails to load and runs on without it.
const here = (name) => new URL(`./${name}`, import.meta.url);
const DAY = /^[A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{4}$/;
// Also the wording that announces a new day ("Today's date is now: ...").
const LINE = /Today's date( is now)?: [A-Z][a-z]{2} [A-Z][a-z]{2} \d{2} \d{4}/g;

export const TaskDate = async () => {
  const { day } = JSON.parse(readFileSync(here("task-date.json"), "utf8"));
  if (typeof day !== "string" || !DAY.test(day)) {
    throw new Error("task-date.json must hold day: a date as Date.toDateString() states it");
  }
  writeFileSync(here("task-date.ready"), "ready\n");
  return {
    "experimental.chat.system.transform": async (_input, output) => {
      output.system.forEach((text, index) => {
        if (typeof text === "string") {
          output.system[index] = text.replace(LINE, (_match, now) => `Today's date${now ?? ""}: ${day}`);
        }
      });
    },
  };
};
