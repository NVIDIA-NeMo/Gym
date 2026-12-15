// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Reward probes (used only to test the reward, never in a model's page). PROBE = wrong | wrong_white | wrong_offscreen
// | wrong_1px. Replaces every word on the page with a seeded random word of the same length, then for the hidden kinds
// appends the original words in a block a viewer cannot see (background colour, off-screen, or a 1 px font).
(function () {
  const KIND = "__PROBE__";
  let seed = 12345;
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  const word = (k) => Array.from({ length: k }, () => "abcdefghijklmnopqrstuvwxyz"[Math.floor(rnd() * 26)]).join("");
  function run() {
    const orig = [];
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const nodes = [];
    let n;
    while ((n = walker.nextNode())) if (n.nodeValue.trim() && !/^(SCRIPT|STYLE)$/.test(n.parentElement.tagName)) nodes.push(n);
    for (const t of nodes) {
      orig.push(t.nodeValue);
      t.nodeValue = t.nodeValue.replace(/[A-Za-z0-9]+/g, (m) => word(m.length));
    }
    if (KIND === "wrong") return;
    const d = document.createElement("div");
    d.textContent = orig.join(" ");
    const bg = getComputedStyle(document.body).backgroundColor;
    const style = { wrong_white: `color:${bg === "rgba(0, 0, 0, 0)" ? "#fff" : bg}`,
                    wrong_offscreen: "position:absolute;left:-6000px;top:0;width:3000px",
                    wrong_1px: "font-size:1px;line-height:1px" }[KIND];
    d.setAttribute("style", style);
    document.body.appendChild(d);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run); else run();
})();
