# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import setup  # noqa: F401


def test_fetch_hook_records_only_delivered_owned_reply_ids(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required")
    root = Path(__file__).resolve().parents[3]
    plugin = tmp_path / "assistant_message_header.mjs"
    shutil.copyfile(root / "responses_api_agents/opencode_agent/assistant_message_header.js", plugin)
    shutil.copyfile(root / "nemo_gym/agents/utils/reply_ids.mjs", tmp_path / "reply_ids.mjs")
    receipts = tmp_path / "ids.jsonl"
    script = (
        f"import {{ AssistantMessageHeader }} from {json.dumps(plugin.as_uri())};\n"
        + r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
process.env.NEMO_GYM_REPLY_IDS_FILE = process.argv.at(-1);
const text = 'data: ' + JSON.stringify({object:'chat.completion.chunk',id:'served-parent',choices:[{finish_reason:'stop',delta:{content:'private answer'}}]}) + '\n\n';
const config = {provider:{nemo_gym:{options:{fetch: async () => new Response(text)}}}};
await AssistantMessageHeader().config(config);
const fetch = config.provider.nemo_gym.options.fetch;
const headers = {'X-Session-Id':'parent','X-OpenCode-Assistant-Message-Id':'kept'};
const reply = await fetch('http://policy/v1/chat/completions',{headers});
assert.equal(await reply.text(),text);
await (await fetch('http://policy/v1/chat/completions',{headers:{}})).text();
const rows = readFileSync(process.argv.at(-1),'utf8').trim().split('\n').map(JSON.parse);
assert.deepEqual(rows,[{response_id:'served-parent',output_item_ids:[],tool_call_ids:[],invocation_id:'parent',assistant_message_id:'kept'}]);
assert.equal(JSON.stringify(rows).includes('private'),false);
"""
    )
    subprocess.run([node, "--input-type=module", "-", str(receipts)], input=script, text=True, check=True, timeout=10)


async def test_reply_receipts_and_scored_parent_survive_checkpoint_restore(setup):
    from responses_api_agents.opencode_agent.tests.test_checkpoint import _checkpoint, _open_session, _restore

    agent, _ = setup
    state = _open_session(agent)
    state.reply_receipts = [{"response_id": "parent", "invocation_id": "root", "assistant_message_id": "kept"}]
    state.terminal_response_id = "parent"
    saved = await _checkpoint(agent)
    replacement = type(agent)(config=agent.config, server_client=agent.server_client)
    restored = await _restore(replacement, saved)
    assert restored.reply_receipts == state.reply_receipts
    assert restored.terminal_response_id == "parent"
    assert restored.request.episode_id.capture_key == "r-a2"
