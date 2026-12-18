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

import { readFile, writeFile } from "node:fs/promises";

// OpenCode keeps its own database/config isolated, but task commands must use
// the same home and XDG directories as the benchmark verifier.
export const TaskEnvironment = async () => {
  const env = JSON.parse(await readFile(new URL("./task-env.json", import.meta.url), "utf8"));
  for (const key of ["HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"]) {
    if (typeof env?.[key] !== "string" || !env[key].startsWith("/")) {
      throw new Error(`Invalid task directory: ${key}`);
    }
  }
  const hooks = {
    "shell.env": async (_input, output) => {
      Object.assign(output.env, env);
    },
  };
  // OpenCode logs plugin initialization failures and continues without the hook.
  // The adapter requires this receipt before it accepts the episode for grading.
  await writeFile(new URL("./task-environment.ready", import.meta.url), "ready\n");
  return hooks;
};
