// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Visible-text candidates of the paused page, evaluated by render_html.py in an isolated world: text nodes that are not
// hidden, at least 6 px, and at least half inside the viewport and every clipping ancestor. Returns
// [{words: [{w, rects: [[x0, y0, x1, y1], ...]}]}] per element, and keeps __vt.paint(colours), which hides the
// candidates' glyphs (null) or fills each element's glyphs with its colour.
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
  // Only the candidates' glyph fill differs between paints, and descendants keep their own fill. The paints go through
  // a constructed style sheet with structural selectors, so no node or attribute changes and the page's own selectors
  // match the same in every capture.
  const path = (el) => {
    let s = "";
    for (let e = el; e.parentElement; e = e.parentElement) {
      s = `>:nth-child(${Array.prototype.indexOf.call(e.parentElement.children, e) + 1})${s}`;
    }
    return ":root" + s;
  };
  const rule = (el, decls) =>
    `${path(el)}{${Object.entries(decls).map(([k, v]) => `${k}:${v}!important`).join(";")}}`;
  const pins = [];
  for (const el of items.keys()) {
    for (const d of el.querySelectorAll("*")) {
      if (items.has(d)) continue;
      const cs = getComputedStyle(d), decls = { "-webkit-text-fill-color": cs.webkitTextFillColor };
      if (d.namespaceURI === SVG) decls.fill = cs.fill;
      pins.push(rule(d, decls));
    }
  }
  const sheet = new CSSStyleSheet();
  globalThis.__vt = {
    paint(colours) {
      const rules = Array.from(items, ([el, item], j) => {
        const c = colours ? `rgb(${colours[j].join(",")})` : "transparent";
        const decls = { "text-shadow": "none", "-webkit-text-stroke-color": "transparent",
                        "text-decoration-color": "transparent", "text-emphasis-color": "transparent",
                        "-webkit-text-fill-color": c };
        if (el.namespaceURI === SVG) Object.assign(decls, { fill: c, stroke: "transparent" });
        if (item.clip) Object.assign(decls, { "background-image": "none", "background-color": "transparent" });
        return rule(el, decls);
      });
      sheet.replaceSync(pins.concat(rules).join("\n"));
      if (!document.adoptedStyleSheets.includes(sheet)) document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
    },
  };
  return Array.from(items.values(), (item) => ({ words: item.words }));
})();
