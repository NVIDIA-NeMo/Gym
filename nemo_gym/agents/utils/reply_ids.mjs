// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Observe provider IDs in delivered bytes; retain no model text in the receipt. */
export function replyIds(onItem = () => {}) {
  const decoder = new TextDecoder();
  let pending = "", oversized = false, completed = false, failed = false, delivered = false;
  const replies = new Set(), items = new Set(), tools = new Set();
  const identity = (value, target) => {
    if (typeof value === "string" && value) target.add(value);
  };
  function item(value) {
    if (!value || typeof value !== "object") return;
    identity(value.id, items);
    identity(value.call_id, tools);
    if (!delivered) { delivered = true; onItem(); }
  }
  function accept(value) {
    if (!value || typeof value !== "object") return;
    if (value.error || value.type === "response.failed" || value.type === "error") failed = true;
    if (value.object?.startsWith("chat.completion")) {
      identity(value.id, replies);
      if (value.choices?.some(choice => choice.finish_reason != null)) completed = true;
    }
    const response = value.response ?? (value.object === "response" ? value : null);
    if (response) {
      identity(response.id, replies);
      if (response.status === "failed" || response.error) failed = true;
      if (["completed", "incomplete"].includes(response.status)) {
        completed = true;
        for (const output of response.output ?? []) item(output);
      }
    }
    if (value.type === "response.output_item.done") item(value.item);
  }
  function line(text) {
    const data = text.startsWith("data:") ? text.slice(5).trim() : text.trim();
    if (!data || data === "[DONE]") return;
    try { accept(JSON.parse(data)); } catch { /* SSE event labels and unsupported frames carry no IDs. */ }
  }
  return {
    feed(chunk) {
      const text = decoder.decode(chunk, { stream: true });
      for (const part of text.split(/(?<=\n)/)) {
        if (!oversized && pending.length + part.length <= 4 * 1024 * 1024) pending += part;
        else oversized = true;
        if (part.endsWith("\n")) {
          if (!oversized) line(pending);
          else failed = true;
          pending = ""; oversized = false;
        }
      }
    },
    finish() {
      pending += decoder.decode();
      if (!oversized) line(pending);
      if (oversized || failed || !completed || replies.size !== 1) return null;
      return { response_id: [...replies][0], output_item_ids: [...items], tool_call_ids: [...tools] };
    },
  };
}
