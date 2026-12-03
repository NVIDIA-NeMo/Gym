# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Join harness-kept identities to ID-only receipts from its configured model transport."""

from typing import Literal


def served_reply_id(
    receipts: list[dict[str, object]],
    *,
    invocation_id: str,
    identity: str,
    kind: Literal["assistant", "item", "tool"],
) -> str | None:
    """Return a unique delivered reply ID, without choosing by text, time or retry order.

    This identifies a producer reply; the training consumer separately checks capture custody.
    """
    if not invocation_id or not identity:
        return None
    matches = []
    for receipt in receipts:
        if receipt.get("invocation_id") != invocation_id:
            continue
        field = {"assistant": "assistant_message_id", "item": "output_item_ids", "tool": "tool_call_ids"}[kind]
        value = receipt.get(field)
        matched = value == identity if kind == "assistant" else isinstance(value, list) and value.count(identity) == 1
        if matched:
            matches.append(receipt)
    if len(matches) != 1:
        return None
    reply = matches[0].get("response_id")
    if not isinstance(reply, str) or not reply:
        return None
    return reply if sum(row.get("response_id") == reply for row in receipts) == 1 else None
