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
import assert from "node:assert/strict";
import { copyFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

const environment = (date, workdir = "/workspace/repo", newline = "\n") =>
  ["<env>", `  Working directory: ${workdir}`, `  Today's date: ${date}`, "</env>"].join(newline);

// The plugin saves the session's date beside itself, so each session gets its own copy in a temporary session root.
const session = async (t) => {
  const root = await mkdtemp(join(tmpdir(), "cached-date-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const plugin = join(root, "cached_date.mjs");
  await copyFile(new URL("../cached_date.mjs", import.meta.url), plugin);
  const { CachedDate } = await import(pathToFileURL(plugin).href);
  return { root, CachedDate };
};

test("keeps the prompt prefix stable across midnight, including subagents", async (t) => {
  const { CachedDate } = await session(t);
  const hooks = await CachedDate();
  const transform = hooks["experimental.chat.system.transform"];
  const first = ["Instructions\n" + environment("Wed Nov 25 2026")];
  await transform({ sessionID: "parent" }, { system: first });
  for (const sessionID of ["parent", "child"]) {
    const system = ["Instructions\n" + environment("Thu Nov 26 2026")];
    const output = { system };
    await transform({ sessionID }, output);
    assert.strictEqual(output.system, system);
    assert.deepEqual(system, first);
  }
});

test("caches only the environment date and preserves other prompt changes", async (t) => {
  const { CachedDate } = await session(t);
  const hooks = await CachedDate();
  const transform = hooks["experimental.chat.system.transform"];
  const withoutDate = ["Today's date: custom instruction", "<env>\nPlatform: linux\n</env>"];
  await transform({}, { system: withoutDate });
  assert.deepEqual(withoutDate, ["Today's date: custom instruction", "<env>\nPlatform: linux\n</env>"]);

  await transform({}, { system: [environment("Wed Nov 25 2026")] });
  const system = ["Today's date: Thu Nov 26 2026", environment("Thu Nov 26 2026", "/workspace/other", "\r\n")];
  await transform({}, { system });
  assert.deepEqual(system, [
    "Today's date: Thu Nov 26 2026",
    environment("Wed Nov 25 2026", "/workspace/other", "\r\n"),
  ]);
});

test("a later activation of the session keeps the saved date", async (t) => {
  const { CachedDate } = await session(t);
  const first = await CachedDate();
  await first["experimental.chat.system.transform"]({}, { system: [environment("Wed Nov 25 2026")] });
  // Each activation runs its own OpenCode process, which initializes the plugin again.
  const later = await CachedDate();
  const system = [environment("Thu Nov 26 2026")];
  await later["experimental.chat.system.transform"]({}, { system });
  assert.deepEqual(system, [environment("Wed Nov 25 2026")]);
});

test("a new session gets its own date", async (t) => {
  const first = await session(t);
  await (await first.CachedDate())["experimental.chat.system.transform"]({}, {
    system: [environment("Wed Nov 25 2026")],
  });
  const second = await session(t);
  const system = [environment("Thu Nov 26 2026")];
  await (await second.CachedDate())["experimental.chat.system.transform"]({}, { system });
  assert.deepEqual(system, [environment("Thu Nov 26 2026")]);
});

test("a date that cannot be saved is still kept for the process", async (t) => {
  const { root, CachedDate } = await session(t);
  // A directory where the saved date belongs can be neither read nor replaced.
  await mkdir(join(root, "cached-date.txt"));
  const hooks = await CachedDate();
  const transform = hooks["experimental.chat.system.transform"];
  await transform({}, { system: [environment("Wed Nov 25 2026")] });
  const system = [environment("Thu Nov 26 2026")];
  await transform({}, { system });
  assert.deepEqual(system, [environment("Wed Nov 25 2026")]);
});
