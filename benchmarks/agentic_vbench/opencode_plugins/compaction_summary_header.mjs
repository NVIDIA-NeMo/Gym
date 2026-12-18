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
//
// Name the OpenCode agent that makes each model call in a request header, so Gym's vllm_model can tell the
// compaction summary call from the build agent's calls: with `compaction_summary_max_tokens` set it bounds the
// summary's output and retries a summary it cannot use. OpenCode runs the summary under its `compaction` agent.

export const HEADER = "X-NeMo-Gym-OpenCode-Agent";

export default async function CompactionSummaryHeader() {
  return {
    "chat.headers"(input, output) {
      if (typeof input.agent === "string" && input.agent) {
        output.headers[HEADER] = input.agent;
      }
    },
  };
}
