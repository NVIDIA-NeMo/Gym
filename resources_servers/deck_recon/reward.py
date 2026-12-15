# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deck reward: per slide 0.5 colour + 0.5 structure, each normalised so the slide's own flat mean colour earns 0 and an
exact match earns 1. A slide that is one flat colour is its own flat baseline, so its terms are the raw scores: an
exact match still earns 1. The deck score is the mean over max(n_ref, n_rendered) slides, so a missing or extra slide
scores 0."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


SCORE = (320, 180)


def load_rgb(path_or_img, size: tuple[int, int]) -> np.ndarray:
    im = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    im = im.convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.BOX if im.size[0] >= size[0] else Image.BICUBIC)
    return np.asarray(im, np.float64) / 255.0


def resize(a: np.ndarray, width: int) -> np.ndarray:
    h = max(2, round(a.shape[0] * width / a.shape[1]))
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(im.resize((width, h), Image.BOX), np.float64) / 255.0


def luma(a: np.ndarray) -> np.ndarray:
    return a @ np.array([0.2126, 0.7152, 0.0722])


def ssim(x: np.ndarray, y: np.ndarray, sigma: float = 1.5) -> float:
    c1, c2 = 0.01**2, 0.03**2
    mx, my = gaussian_filter(x, sigma), gaussian_filter(y, sigma)
    vx = gaussian_filter(x * x, sigma) - mx * mx
    vy = gaussian_filter(y * y, sigma) - my * my
    cxy = gaussian_filter(x * y, sigma) - mx * my
    m = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(m.mean())


def srgb_to_lab(a: np.ndarray) -> np.ndarray:
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _norm(s: float, s0: float) -> float:
    if s0 >= 1.0 - 1e-6:  # the reference is its own flat baseline: nothing to normalise against
        return float(np.clip(s, 0, 1))
    return float(np.clip((s - s0) / (1 - s0), 0, 1))


def slide_metrics(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float]:
    st = float(np.mean([ssim(luma(resize(ref, w)), luma(resize(cand, w)), sigma=1.0) for w in (320, 160, 80)]))
    de = np.linalg.norm(srgb_to_lab(resize(ref, 32)) - srgb_to_lab(resize(cand, 32)), axis=-1).mean()
    return st, float(max(0.0, 1 - de / 40))


def slide_reward(ref: np.ndarray, cand: np.ndarray) -> float:
    st, co = slide_metrics(ref, cand)
    st0, co0 = slide_metrics(ref, np.broadcast_to(ref.mean((0, 1)), ref.shape).copy())  # flat mean colour earns 0
    return 0.5 * _norm(co, co0) + 0.5 * _norm(st, st0)


def deck_reward(ref_pngs: list, cand_pngs: list, *, slides_rendered: int | None = None) -> tuple[float, list[float]]:
    """Mean slide reward over the larger of the reference and rendered slide counts. `slides_rendered` counts every
    page the candidate's deck converted to, also those past `cand_pngs`, which holds only the first pages."""
    per = [slide_reward(load_rgb(r, SCORE), load_rgb(c, SCORE)) for r, c in zip(ref_pngs, cand_pngs)]
    rendered = len(cand_pngs) if slides_rendered is None else slides_rendered
    n = max(len(ref_pngs), rendered, 1)
    return float(sum(per) / n), per
