# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import time
from pathlib import Path
from typing import Any

from nemo_gym.models.reasoning_items_store import (
    REASONING_ITEMS_KEY,
    THINKING_BLOCKS_KEY,
    ReasoningItemsStore,
    reasoning_items_of,
    strip_reasoning_items,
)


def _call(call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": "{}"}}


def _items(tag: str) -> list[dict[str, Any]]:
    return [{"id": f"rs_{tag}", "type": "reasoning", "summary": [], "encrypted_content": f"blob-{tag}"}]


def _reply(tag: str, *call_ids: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [_call(i) for i in call_ids],
        "reasoning_items": _items(tag),
    }


def _history(*call_ids: str) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": [_call(i) for i in call_ids]}


def test_items_return_to_the_turn_that_made_the_tool_call(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600)
    assert store.save("0-0", _reply("a", "call_a"))
    assert store.save("0-0", _reply("b", "call_b1", "call_b2"))

    # Another worker process of the same server reads what this one saved.
    messages = [
        {"role": "user", "content": "go"},
        _history("call_a"),
        {"role": "tool", "tool_call_id": "call_a", "content": "ok"},
        _history("call_b1", "call_b2"),
        {"role": "tool", "tool_call_id": "call_b1", "content": "ok"},
    ]
    assert ReasoningItemsStore(str(tmp_path), 3600).attach("0-0", messages) == 2
    assert messages[1]["reasoning_items"] == _items("a")
    assert messages[3]["reasoning_items"] == _items("b")
    assert "reasoning_items" not in messages[0] and "reasoning_items" not in messages[2]


def test_sessions_do_not_share_items_and_unknown_turns_stay_as_sent(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600)
    store.save("0-0", _reply("a", "call_a"))

    other = [_history("call_a")]
    assert store.attach("1-0", other) == 0
    unknown = [_history("call_x"), {"role": "assistant", "content": "done"}]
    assert store.attach("0-0", unknown) == 0
    assert all("reasoning_items" not in message for message in other + unknown)


def test_a_reply_split_over_two_messages_gets_its_items_once(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600)
    store.save("0-0", _reply("b", "call_b1", "call_b2"))

    messages = [_history("call_b1"), _history("call_b2")]
    assert store.attach("0-0", messages) == 1
    assert messages[0]["reasoning_items"] == _items("b")
    assert "reasoning_items" not in messages[1]


def test_a_turn_that_already_carries_items_keeps_them(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600)
    store.save("0-0", _reply("a", "call_a"))

    sent = {**_history("call_a"), "reasoning_items": _items("from-the-harness")}
    assert store.attach("0-0", [sent]) == 0
    assert sent["reasoning_items"] == _items("from-the-harness")


def test_replies_without_items_or_tool_calls_are_not_kept(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path / "store"), 3600)
    assert not store.save("0-0", _history("call_a"))
    assert not store.save("0-0", {"role": "assistant", "content": "done", "reasoning_items": _items("a")})
    assert not store.save("0-0", None)
    assert not (tmp_path / "store").exists()


def test_a_cut_line_is_skipped(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600)
    store.save("0-0", _reply("a", "call_a"))
    (file,) = tmp_path.iterdir()
    with open(file, "a", encoding="utf-8") as handle:
        handle.write('{"tool_call_ids": ["call_b"], "reasoning_it')

    messages = [_history("call_a"), _history("call_b")]
    assert store.attach("0-0", messages) == 1
    assert messages[0]["reasoning_items"] == _items("a")


def test_idle_sessions_are_removed(tmp_path: Path) -> None:
    ReasoningItemsStore(str(tmp_path), 3600).save("old", _reply("a", "call_a"))
    (old_file,) = tmp_path.iterdir()
    past = time.time() - 7200
    os.utime(old_file, (past, past))

    store = ReasoningItemsStore(str(tmp_path), 3600)
    store.save("live", _reply("b", "call_b"))

    assert not old_file.exists()
    assert store.attach("live", [message := _history("call_b")]) == 1
    assert message["reasoning_items"] == _items("b")


def test_items_are_read_from_provider_specific_fields_too() -> None:
    message = {"role": "assistant", "provider_specific_fields": {"reasoning_items": _items("a")}}
    assert reasoning_items_of(message) == _items("a")
    assert reasoning_items_of({"role": "assistant", "reasoning_items": []}) is None


def test_strip_removes_the_items_from_every_message() -> None:
    messages = [{"role": "user", "content": "go"}, _reply("a", "call_a")]
    strip_reasoning_items(messages)
    assert messages == [{"role": "user", "content": "go"}, _history("call_a")]


BOTH_KEYS = (REASONING_ITEMS_KEY, THINKING_BLOCKS_KEY)


def _blocks(tag: str) -> list[dict[str, Any]]:
    return [{"type": "thinking", "thinking": "", "signature": f"sig-{tag}"}]


def _thinking_reply(tag: str, *call_ids: str) -> dict[str, Any]:
    return {**_history(*call_ids), "reasoning_content": "a summary", "thinking_blocks": _blocks(tag)}


def test_thinking_blocks_return_unchanged_to_the_turn_that_made_the_tool_call(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600, BOTH_KEYS)
    assert store.save("0-0", _thinking_reply("a", "call_a"))
    # The gateway may name the blocks only under provider_specific_fields.
    assert store.save("0-0", {**_history("call_b"), "provider_specific_fields": {"thinking_blocks": _blocks("b")}})

    messages = [_history("call_a"), _history("call_b"), {"role": "assistant", "content": "done"}]
    assert ReasoningItemsStore(str(tmp_path), 3600, BOTH_KEYS).attach("0-0", messages) == 2
    assert messages[0]["thinking_blocks"] == _blocks("a")
    assert messages[1]["thinking_blocks"] == _blocks("b")
    assert "thinking_blocks" not in messages[2] and "reasoning_items" not in messages[0]


def test_thinking_blocks_are_not_kept_unless_the_store_is_made_for_them(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path / "store"), 3600)
    assert not store.save("0-0", _thinking_reply("a", "call_a"))
    assert not (tmp_path / "store").exists()

    # A file another worker wrote with both fields: this store reads its own field only.
    ReasoningItemsStore(str(tmp_path), 3600, BOTH_KEYS).save(
        "0-0", {**_reply("a", "call_a"), "thinking_blocks": _blocks("a")}
    )
    ReasoningItemsStore(str(tmp_path), 3600, BOTH_KEYS).save("0-0", _thinking_reply("b", "call_b"))
    messages = [_history("call_a"), _history("call_b")]
    assert ReasoningItemsStore(str(tmp_path), 3600).attach("0-0", messages) == 1
    assert messages == [{**_history("call_a"), "reasoning_items": _items("a")}, _history("call_b")]


def test_thinking_blocks_the_harness_sent_back_stay_as_sent(tmp_path: Path) -> None:
    store = ReasoningItemsStore(str(tmp_path), 3600, BOTH_KEYS)
    store.save("0-0", _thinking_reply("a", "call_a"))

    sent = {**_history("call_a"), "thinking_blocks": _blocks("from-the-harness")}
    assert store.attach("0-0", [sent]) == 0
    assert sent["thinking_blocks"] == _blocks("from-the-harness")


def test_strip_removes_the_named_fields_only() -> None:
    messages = [{**_reply("a", "call_a"), "thinking_blocks": _blocks("a")}]
    strip_reasoning_items(messages)
    assert messages == [{**_history("call_a"), "thinking_blocks": _blocks("a")}]
    strip_reasoning_items(messages, BOTH_KEYS)
    assert messages == [_history("call_a")]
