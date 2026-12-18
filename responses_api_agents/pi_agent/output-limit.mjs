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

// Pi's model maxTokens is metadata; apply it to each serialized inference request.
export default function outputLimit(pi) {
  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.provider !== "nemo" || ctx.model?.api !== "openai-completions") return;
    const payload = { ...event.payload };
    const limits = [ctx.model.maxTokens, payload.max_tokens, payload.max_completion_tokens]
      .filter((value) => Number.isSafeInteger(value) && value > 0);
    // Preserve a smaller upstream cap, including requests made for compaction.
    payload.max_tokens = Math.min(...limits);
    delete payload.max_completion_tokens;
    return payload;
  });
}
