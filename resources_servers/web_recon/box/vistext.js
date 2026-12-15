// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Visible-text measure for the web render box, evaluated by render_html.py in an isolated world on the paused page the
// screenshot was taken from. A text node is a candidate if it is not hidden, its font is at least 6 px, and at least
// half of its box is inside the viewport and inside every clipping ancestor. Its words then count only if their glyphs
// show in the screenshot and differ from what is behind them (htmlink.js, inkvis.js), so text under other content,
// transparent text and text in its background's colour do not count. The expression's value is the candidates grouped
// by element: [{words: [{w: word, rects: [[x0, y0, x1, y1], ...]}]}]. It also keeps globalThis.__vt.paint(colours),
// which hides the candidates' glyphs (null) or fills each element's with its colour ([[r, g, b], ...]).
(function () {
  const MAX_WORDS = 5000;
  const SVG = "http://www.w3.org/2000/svg";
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
  function wordRects(node, W, H) {  // each whitespace-separated word of the node with its boxes, clipped to the window
    const out = [], re = /\S+/g, t = node.nodeValue;
    let m;
    while ((m = re.exec(t))) {
      const range = document.createRange();
      range.setStart(node, m.index);
      range.setEnd(node, m.index + m[0].length);
      const rects = Array.from(range.getClientRects())
        .map((q) => [Math.max(0, Math.floor(q.left)), Math.max(0, Math.floor(q.top)),
                     Math.min(W, Math.ceil(q.right)), Math.min(H, Math.ceil(q.bottom))])
        .filter((q) => q[2] > q[0] && q[3] > q[1]);
      if (rects.length) out.push({ w: m[0], rects });
    }
    return out;
  }
  const W = window.innerWidth, H = window.innerHeight, items = new Map();
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let n, count = 0;
  while ((n = walker.nextNode()) && count < MAX_WORDS) {
    const t = n.nodeValue;
    const el = n.parentElement;
    if (!t || !t.trim() || !el || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TITLE)$/.test(el.tagName)) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility !== "visible" || parseFloat(cs.fontSize) < 6) continue;
    const range = document.createRange();
    range.selectNodeContents(n);
    const rects = Array.from(range.getClientRects()).filter((r) => r.width > 0 && r.height > 0);
    if (!rects.length) continue;
    const area = rects.reduce((s, r) => s + r.width * r.height, 0);
    if (rects.reduce((s, r) => s + visibleArea(el, r, W, H), 0) < 0.5 * area) continue;
    const words = wordRects(n, W, H).slice(0, MAX_WORDS - count);
    count += words.length;
    if (!items.has(el)) items.set(el, { clip: /text/.test(cs.webkitBackgroundClip || cs.backgroundClip || ""), words: [] });
    items.get(el).words.push(...words);
  }
  // Only the fill of the candidates' glyphs differs between paints. Their shadows, strokes, decorations and
  // glyph-clipped backgrounds are off in every paint, and every other element inside a candidate keeps its own computed
  // fill instead of inheriting the candidate's.
  const pins = [];
  for (const el of items.keys()) {
    for (const d of el.querySelectorAll("*")) {
      if (!items.has(d)) pins.push([d, getComputedStyle(d).webkitTextFillColor, getComputedStyle(d).fill]);
    }
  }
  const set = (el, name, value) => el.style.setProperty(name, value, "important");
  globalThis.__vt = {
    paint(colours) {
      for (const [d, fill, svgFill] of pins) {
        set(d, "-webkit-text-fill-color", fill);
        if (d.namespaceURI === SVG) set(d, "fill", svgFill);
      }
      let j = 0;
      for (const [el, item] of items) {
        const c = colours ? `rgb(${colours[j].join(",")})` : "transparent";
        j++;
        set(el, "text-shadow", "none");
        for (const p of ["-webkit-text-stroke-color", "text-decoration-color", "text-emphasis-color"]) set(el, p, "transparent");
        set(el, "-webkit-text-fill-color", c);
        if (el.namespaceURI === SVG) { set(el, "fill", c); set(el, "stroke", "transparent"); }
        if (item.clip) { set(el, "background-image", "none"); set(el, "background-color", "transparent"); }
      }
    },
  };
  return Array.from(items.values(), (item) => ({ words: item.words }));
})();
