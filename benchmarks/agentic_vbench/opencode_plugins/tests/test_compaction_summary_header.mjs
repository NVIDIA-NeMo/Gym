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

import CompactionSummaryHeader, { HEADER } from "../compaction_summary_header.mjs";

const hooks = await CompactionSummaryHeader();
assert.equal(HEADER, "X-NeMo-Gym-OpenCode-Agent");
const output = { headers: { "X-Other": "kept" } };
hooks["chat.headers"]({ agent: "compaction", sessionID: "ses_a" }, output);
assert.deepEqual(output.headers, { "X-Other": "kept", [HEADER]: "compaction" });
const build = { headers: {} };
hooks["chat.headers"]({ agent: "build" }, build);
assert.deepEqual(build.headers, { [HEADER]: "build" });
// A call without an agent name gets no header rather than a guess.
const none = { headers: {} };
hooks["chat.headers"]({}, none);
hooks["chat.headers"]({ agent: "" }, none);
assert.deepEqual(none.headers, {});
console.log("ok compaction_summary_header");
