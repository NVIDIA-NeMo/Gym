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

import { readFile, rename, writeFile } from "node:fs/promises";

// Keep OpenCode's first rendered date (including its timezone) for the session (cache_prompt_date).
// A midnight change near the start of the prompt invalidates the whole cached prefix.
// Each activation of a session runs its own OpenCode process, so the date is saved beside this plugin, in the
// session root that every activation shares and a checkpoint keeps.
const saved = new URL("./cached-date.txt", import.meta.url);

export const CachedDate = async () => {
  // Best effort, like saving below: without a saved date, this process keeps the first date it renders.
  let date = (await readFile(saved, "utf8").catch(() => "")) || undefined;
  return {
    "experimental.chat.system.transform": async (_input, output) => {
      const first = date === undefined;
      // OpenCode retains this array, so mutate its entries rather than replacing it.
      for (let i = 0; i < output.system.length; i++) {
        output.system[i] = output.system[i].replace(/<env>[\s\S]*?<\/env>/g, (environment) =>
          environment.replace(/^([ \t]*Today's date: )([^\r\n]+)/gm, (_line, prefix, current) => {
            date ??= current;
            return prefix + date;
          }),
        );
      }
      if (first && date !== undefined) {
        // Replace rather than write in place, so a later activation never reads a partial date.
        const staged = new URL(`./cached-date.txt.${process.pid}`, import.meta.url);
        await writeFile(staged, date)
          .then(() => rename(staged, saved))
          .catch(() => {});
      }
    },
  };
};
