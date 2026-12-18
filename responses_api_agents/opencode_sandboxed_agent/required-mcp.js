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
import { writeFileSync } from "node:fs";

export default async function requiredMcp({ client }) {
  const required = JSON.parse(process.env.NEMO_GYM_REQUIRED_MCP_SERVERS || "[]");
  let checked = false;
  return {
    "chat.params": async () => {
      if (checked || required.length === 0) return;
      try {
        const { data, error } = await client.mcp.status();
        if (error || required.some((name) => data?.[name]?.status !== "connected")) {
          throw new Error("Required Gym MCP tools could not be initialized");
        }
        checked = true;
      } catch {
        // The host distinguishes setup failure from a scored execution failure.
        writeFileSync("/tmp/nemo-gym-mcp-setup-error", "Required Gym MCP tools could not be initialized\n");
        throw new Error("Required Gym MCP tools could not be initialized");
      }
    },
  };
}
