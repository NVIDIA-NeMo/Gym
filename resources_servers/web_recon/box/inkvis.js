// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Glyph visibility for the web render box, shared by render_html.py (HTML) and exwrap.html (Excalidraw). Each draws
// the page twice more, changing only the measured text: once with it hidden (`bg`) and once with each measured piece
// filled with its own ID colour (`ink`). Everything else, including whatever is drawn over the text, is the same in
// both, so a pixel shows a piece's glyphs where `ink` departs from `bg` towards that piece's colour more than towards
// the colour of any other piece drawn there. The pixel also has to differ from `bg` in the real render (`real`), so
// text drawn in its background's colour, or too faint to see, does not count.
// inkCount(bg, ink, real, width, colour, others, [x0, y0, x1, y1]) counts those pixels in the box (RGBA data, `width`
// pixels wide; `others` are the ID colours of the other pieces drawn in the box).
globalThis.inkCount = function (bg, ink, real, width, c, others, box) {
  const cosine = (d, dd, e0, e1, e2) => {
    const ee = e0 * e0 + e1 * e1 + e2 * e2;
    return ee < 2304 ? -1 : (d[0] * e0 + d[1] * e1 + d[2] * e2) / Math.sqrt(dd * ee);
  };
  let n = 0;
  const d = [0, 0, 0];
  for (let y = box[1]; y < box[3]; y++) {
    for (let x = box[0], i = (y * width + x) * 4; x < box[2]; x++, i += 4) {
      const b0 = bg[i], b1 = bg[i + 1], b2 = bg[i + 2];
      if (Math.max(Math.abs(real[i] - b0), Math.abs(real[i + 1] - b1), Math.abs(real[i + 2] - b2)) < 24) continue;
      d[0] = ink[i] - b0; d[1] = ink[i + 1] - b1; d[2] = ink[i + 2] - b2;
      const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      if (dd < 576) continue;
      const own = cosine(d, dd, c[0] - b0, c[1] - b1, c[2] - b2);
      if (own < 0.6) continue;
      if (others.every((o) => cosine(d, dd, o[0] - b0, o[1] - b1, o[2] - b2) < own)) n++;
    }
  }
  return n;
};
// A random colour at least 160 away from `bg` ([r, g, b], white when unknown), so its ink stands out from it.
globalThis.idColour = function (bg) {
  const b = bg || [255, 255, 255], r = new Uint8Array(3);
  for (let k = 0; k < 64; k++) {
    crypto.getRandomValues(r);
    if ((r[0] - b[0]) ** 2 + (r[1] - b[1]) ** 2 + (r[2] - b[2]) ** 2 >= 160 * 160) return [r[0], r[1], r[2]];
  }
  return b.map((v) => (v < 128 ? 255 : 0));
};
