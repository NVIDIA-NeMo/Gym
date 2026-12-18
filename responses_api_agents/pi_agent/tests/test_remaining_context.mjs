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
import test from "node:test";
import remainingContext from "../remaining-context.mjs";

let handler;
remainingContext({ on(event, callback) {
  assert.equal(event, "before_provider_request");
  handler = callback;
} });

test("omits both caps on every turn while preserving history and sampling", () => {
  for (const length of [1, 2, 10]) {
    const messages = Array.from({ length }, () => ({ role: "user", content: "history" }));
    const payload = { messages, temperature: 0.7, max_tokens: 131072, max_completion_tokens: 131072 };
    const result = handler({ payload }, { model: { provider: "nemo", api: "openai-completions" } });
    assert.deepEqual(result, { messages, temperature: 0.7 });
    assert.equal(payload.max_tokens, 131072);
  }
});

test("leaves other providers and APIs unchanged", () => {
  for (const model of [undefined, { provider: "other", api: "openai-completions" },
                       { provider: "nemo", api: "openai-responses" }]) {
    assert.equal(handler({ payload: { max_tokens: 123 } }, { model }), undefined);
  }
});
