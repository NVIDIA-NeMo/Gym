# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""web_recon rewards (numpy, scipy, Pillow).

visual (websites, diagrams, and paintings with painting_visual: edge): edge F0.5 between Sobel edge maps (1 px
tolerance) at widths 640, 320 and 160, times a colour score (1 - mean CIELAB distance on a 32 px grid / 40). A flat,
blank or blurred candidate has no matching edges and scores about 0.
flat_baseline (paintings with painting_visual: flat_baseline): 0.5 colour + 0.5 luma SSIM at three scales, each
normalised so the reference's own flat mean colour scores 0 (a flat reference keeps the raw scores, so an exact match
scores 1).
text: word-bag F1 between the text a viewer can see in the candidate and in the reference (both read in the render
box). Websites and diagrams score visual x text F1.
"""

import re
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.ndimage import gaussian_filter


WIDTHS = (640, 320, 160)
EDGE_THRESHOLD = 0.08
BETA = 0.5


def load_rgb(path_or_img, size):
    im = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    im = im.convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.BOX if im.size[0] >= size[0] else Image.BICUBIC)
    return np.asarray(im, np.float64) / 255.0


def resize(a, width):
    h = max(2, round(a.shape[0] * width / a.shape[1]))
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(im.resize((width, h), Image.BOX), np.float64) / 255.0


def luma(a):
    return a @ np.array([0.2126, 0.7152, 0.0722])


def ssim(x, y, sigma=1.5):
    c1, c2 = 0.01**2, 0.03**2
    mx, my = gaussian_filter(x, sigma), gaussian_filter(y, sigma)
    vx = gaussian_filter(x * x, sigma) - mx * mx
    vy = gaussian_filter(y * y, sigma) - my * my
    cxy = gaussian_filter(x * y, sigma) - mx * my
    m = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(m.mean())


def srgb_to_lab(a):
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _norm(s, s0):
    """`s` rescaled so the flat baseline's score `s0` maps to 0 and an exact match to 1. A reference that is one flat
    colour is its own baseline (`s0` is 1), so there is no range to rescale and `s` is kept as it is."""
    if s0 >= 1.0 - 1e-6:
        return float(np.clip(s, 0, 1))
    return float(np.clip((s - s0) / (1 - s0), 0, 1))


def _slide_metrics(ref, cand):
    st = float(np.mean([ssim(luma(resize(ref, w)), luma(resize(cand, w)), sigma=1.0) for w in (320, 160, 80)]))
    de = np.linalg.norm(srgb_to_lab(resize(ref, 32)) - srgb_to_lab(resize(cand, 32)), axis=-1).mean()
    return st, float(max(0.0, 1 - de / 40))


def slide_reward(ref, cand):
    st, co = _slide_metrics(ref, cand)
    st0, co0 = _slide_metrics(ref, np.broadcast_to(ref.mean((0, 1)), ref.shape).copy())  # flat mean colour earns 0
    return 0.5 * _norm(co, co0) + 0.5 * _norm(st, st0)


def _edges(gray):
    return np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)) / 4.0 > EDGE_THRESHOLD


def edge_f(ref, cand, width):
    a, b = _edges(luma(resize(ref, width))), _edges(luma(resize(cand, width)))
    if not a.any() or not b.any():
        return float(a.any() == b.any())
    precision = (b & ndimage.binary_dilation(a)).sum() / b.sum()
    recall = (a & ndimage.binary_dilation(b)).sum() / a.sum()
    b2 = BETA * BETA
    return float(0.0 if precision + recall == 0 else (1 + b2) * precision * recall / (b2 * precision + recall))


def colour_score(ref, cand):
    de = np.linalg.norm(srgb_to_lab(resize(ref, 32)) - srgb_to_lab(resize(cand, 32)), axis=-1).mean()
    return float(max(0.0, 1 - de / 40))


def edge_visual(ref, cand):
    return float(np.mean([edge_f(ref, cand, w) for w in WIDTHS])) * colour_score(ref, cand)


def words(texts):
    return Counter(w for t in texts for w in re.findall(r"\w+", str(t).lower()))


def text_f1(cand, ref):
    if not ref or not cand:
        return float(not ref and not cand)
    hit = sum((cand & ref).values())
    precision, recall = hit / sum(cand.values()), hit / sum(ref.values())
    return 0.0 if hit == 0 else 2 * precision * recall / (precision + recall)
