// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Observe provider IDs in delivered bytes; retain no model text in the receipt. */
export function replyIds(onItem = () => {}) {
  const decoder = new TextDecoder();
  let pending = "", oversized = false, completed = false, failed = false;
  let frame = "", streaming = false;
  const replies = new Set(), items = new Set(), tools = new Set();
  const identity = (value, target) => {
    if (typeof value === "string" && value) target.add(value);
  };
  function item(value) {
    if (!value || typeof value !== "object") return;
    const fresh = (typeof value.id === "string" && value.id && !items.has(value.id))
      || (typeof value.call_id === "string" && value.call_id && !tools.has(value.call_id));
    identity(value.id, items);
    identity(value.call_id, tools);
    if (fresh) onItem();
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
  function parse(text) {
    if (!text || text === "[DONE]") return;
    try { accept(JSON.parse(text)); } catch { /* Unsupported frames carry no IDs. */ }
  }
  function line(text) {
    const value = text.replace(/[\r\n]+$/, "");
    if (value.startsWith("data:")) {
      streaming = true;
      frame += value.slice(5).trim() + "\n";
      if (frame.length > 4 * 1024 * 1024) { failed = true; frame = ""; }
    } else if (!value && streaming) {
      parse(frame.trim()); frame = "";
    } else if (value.startsWith("event:") || value.startsWith(":")) {
      streaming = true;
    } else if (!streaming) parse(value.trim());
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
      if (oversized || frame.trim() || failed || !completed || replies.size !== 1) return null;
      return { response_id: [...replies][0], output_item_ids: [...items], tool_call_ids: [...tools] };
    },
  };
}
