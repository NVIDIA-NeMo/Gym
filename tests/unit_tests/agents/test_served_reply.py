# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from nemo_gym.agents.utils.served_reply import served_reply_id


@pytest.mark.parametrize("damage", [None, "foreign", "duplicate", "same_reply_twice", "missing"])
@pytest.mark.parametrize("kind", ["assistant", "item", "tool"])
def test_reply_join_requires_one_exact_owned_receipt(damage, kind):
    row = {
        "response_id": "served",
        "invocation_id": "root",
        "assistant_message_id": "label",
        "output_item_ids": ["label"],
        "tool_call_ids": ["label"],
    }
    rows = [row]
    if damage == "foreign":
        row["invocation_id"] = "child"
    elif damage == "duplicate":
        rows.append(dict(row, response_id="retry"))
    elif damage == "same_reply_twice":
        rows.append(dict(row, assistant_message_id="other", output_item_ids=["other"], tool_call_ids=["other"]))
    elif damage == "missing":
        row["response_id"] = None
    assert served_reply_id(rows, invocation_id="root", identity="label", kind=kind) == (
        "served" if damage is None else None
    )


def test_id_observer_handles_fragmented_chat_and_responses_without_payload_receipts():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required")
    module = Path(__file__).resolve().parents[3] / "nemo_gym/agents/utils/reply_ids.mjs"
    script = (
        f"import {{ replyIds }} from {json.dumps(module.as_uri())};\n"
        + r"""
import assert from 'node:assert/strict';
const encode = value => new TextEncoder().encode(value);
const observe = events => {
  const ids = replyIds();
  const bytes = encode(events.map(value => 'data: ' + JSON.stringify(value) + '\n\n').join(''));
  for (const byte of bytes) ids.feed(Uint8Array.of(byte));
  return ids.finish();
};
assert.deepEqual(observe([
  {object:'chat.completion.chunk',id:'chat',choices:[{delta:{content:'private body'}}]},
  {object:'chat.completion.chunk',id:'chat',choices:[{finish_reason:'stop'}]},
]), {response_id:'chat',output_item_ids:[],tool_call_ids:[]});
const events = [
  {type:'response.created',response:{id:'response',status:'in_progress'}},
  {type:'response.output_item.done',item:{id:'item',type:'function_call',call_id:'tool',arguments:'private'}},
  {type:'response.completed',response:{id:'response',status:'completed',output:[]}},
];
assert.deepEqual(observe(events), {response_id:'response',output_item_ids:['item'],tool_call_ids:['tool']});
assert.equal(observe(events.slice(0,2)), null);
const calls = [];
const framed = replyIds(() => calls.push('item'));
framed.feed(encode('data: ' + JSON.stringify(events[1]) + '\n'));
assert.deepEqual(calls, []);
framed.feed(encode('\n'));
assert.deepEqual(calls, ['item']);
framed.feed(encode('data: ' + JSON.stringify({type:'response.completed',response:{id:'response',status:'completed',output:[events[1].item]}}) + '\n\n'));
assert.deepEqual(calls, ['item']);

assert.equal(observe([...events,{type:'response.failed',response:{id:'response',status:'failed'}}]), null);
assert.equal(observe([...events,{type:'response.created',response:{id:'foreign'}}]), null);
"""
    )
    subprocess.run([node, "--input-type=module"], input=script, text=True, check=True, timeout=10)
