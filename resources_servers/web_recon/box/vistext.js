// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Visible-text measure for the web render box, evaluated by render_html.py in an isolated world on the paused page the
// screenshot was taken from. Counts a text node only if a viewer can see it in the W x H screenshot: at least half of
// its box inside the viewport and inside every clipping ancestor, font >= 6 px, not hidden, opacity >= 0.1, text
// colour alpha >= 0.1 and not within 24 per channel of the nearest opaque background colour (a background image counts
// as unknown, so the text counts). The expression's value is the list of visible text node strings.
(function () {
  function rgba(c) {
    const m = /rgba?\(([^)]+)\)/.exec(c || "");
    if (!m) return null;
    const p = m[1].split(",").map(parseFloat);
    return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1];
  }
  function background(el) {
    for (let e = el; e; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.backgroundImage && cs.backgroundImage !== "none") return null;
      const c = rgba(cs.backgroundColor);
      if (c && c[3] > 0.5) return c;
    }
    return [255, 255, 255, 1];
  }
  function opacity(el) {
    let o = 1;
    for (let e = el; e; e = e.parentElement) o *= parseFloat(getComputedStyle(e).opacity || "1");
    return o;
  }
  function visibleArea(el, r, W, H) {
    let x0 = Math.max(r.left, 0), y0 = Math.max(r.top, 0), x1 = Math.min(r.right, W), y1 = Math.min(r.bottom, H);
    for (let e = el; e && e !== document.documentElement; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (/hidden|clip|scroll|auto/.test(cs.overflow + " " + cs.overflowX + " " + cs.overflowY)) {
        const b = e.getBoundingClientRect();
        x0 = Math.max(x0, b.left); y0 = Math.max(y0, b.top); x1 = Math.min(x1, b.right); y1 = Math.min(y1, b.bottom);
      }
    }
    return Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  }
  function dump() {
    const W = window.innerWidth, H = window.innerHeight, out = [];
    const root = document.body || document.documentElement;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walker.nextNode())) {
      const t = n.nodeValue;
      const el = n.parentElement;
      if (!t || !t.trim() || !el || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TITLE)$/.test(el.tagName)) continue;
      const cs = getComputedStyle(el);
      if (cs.visibility !== "visible" || parseFloat(cs.fontSize) < 6 || opacity(el) < 0.1) continue;
      const fill = rgba(cs.webkitTextFillColor) || rgba(cs.color);
      const clipText = /text/.test(cs.webkitBackgroundClip || cs.backgroundClip || "");
      if (!fill || (fill[3] < 0.1 && !clipText)) continue;
      const bg = background(el);
      if (bg && !clipText && Math.max(Math.abs(fill[0] - bg[0]), Math.abs(fill[1] - bg[1]), Math.abs(fill[2] - bg[2])) < 24) continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      const rects = Array.from(range.getClientRects()).filter((r) => r.width > 0 && r.height > 0);
      if (!rects.length) continue;
      const area = rects.reduce((s, r) => s + r.width * r.height, 0);
      if (rects.reduce((s, r) => s + visibleArea(el, r, W, H), 0) < 0.5 * area) continue;
      out.push(t);
    }
    return out;
  }
  return dump();
})();
