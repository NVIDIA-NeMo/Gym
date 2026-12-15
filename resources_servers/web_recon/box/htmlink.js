// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The HTML side of the glyph visibility measure (inkvis.js), evaluated by render_html.py in a fresh blank page that
// holds nothing of the candidate's. Captures arrive as base64 PNG. `items` are vistext.js candidates:
// [{words: [{w, rects: [[x0, y0, x1, y1], ...]}]}].
globalThis.decodePng = async function (b64) {
  const blob = await (await fetch("data:image/png;base64," + b64)).blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const g = new OffscreenCanvas(bmp.width, bmp.height).getContext("2d");
  g.drawImage(bmp, 0, 0);
  return g.getImageData(0, 0, bmp.width, bmp.height);
};
// One ID colour per item, far from the mean colour of the `bg` capture under its words.
globalThis.pickColours = async function (items, bg) {
  const b = await decodePng(bg);
  return items.map((item) => {
    const s = [0, 0, 0];
    let n = 0;
    for (const { rects } of item.words) {
      for (const q of rects) {
        for (let y = q[1]; y < Math.min(q[3], b.height); y += 2) {
          for (let x = q[0]; x < Math.min(q[2], b.width); x += 2) {
            const i = (y * b.width + x) * 4;
            s[0] += b.data[i]; s[1] += b.data[i + 1]; s[2] += b.data[i + 2]; n++;
          }
        }
      }
    }
    return idColour(n ? s.map((v) => v / n) : null);
  });
};
// The words whose own ink covers at least `share` of their box (and 2 pixels) in the `ink` capture.
globalThis.shownWords = async function (items, colours, real, bg, ink, share) {
  const [r, b, k] = await Promise.all([decodePng(real), decodePng(bg), decodePng(ink)]);
  const W = b.width, H = b.height;
  const union = (rects) => rects.reduce((u, q) => [Math.min(u[0], q[0]), Math.min(u[1], q[1]),
                                                    Math.max(u[2], q[2]), Math.max(u[3], q[3])], [W, H, 0, 0]);
  const hits = (u, v) => u[0] < v[2] && v[0] < u[2] && u[1] < v[3] && v[1] < u[3];
  const boxes = items.map((item) => union(item.words.flatMap((x) => x.rects)));
  const out = [];
  items.forEach((item, j) => {
    for (const { w, rects } of item.words) {
      const u = union(rects);
      const others = colours.filter((_, m) => m !== j && hits(boxes[m], u));
      let n = 0, area = 0;
      for (const q of rects) {
        const v = [q[0], q[1], Math.min(q[2], W), Math.min(q[3], H)];
        if (v[2] <= v[0] || v[3] <= v[1]) continue;
        n += inkCount(b.data, k.data, r.data, W, colours[j], others, v);
        area += (v[2] - v[0]) * (v[3] - v[1]);
      }
      if (area && n >= Math.max(2, share * area)) out.push(w);
    }
  });
  return out;
};
