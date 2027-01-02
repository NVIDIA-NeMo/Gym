# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pixel-match metrics between a reference frame and a rendered frame. numpy + scipy + PIL only."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


SCORE_WIDTH = 192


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


def frame_metrics(ref, cand):
    """ref, cand: float RGB arrays of the same shape (score resolution)."""
    mse = float(((ref - cand) ** 2).mean())
    out = {"psnr": 10 * np.log10(1.0 / max(mse, 1e-10))}
    out["ssim_full"] = ssim(luma(ref), luma(cand))
    out["ssim_low"] = float(
        np.mean([ssim(luma(resize(ref, w)), luma(resize(cand, w)), sigma=1.0) for w in (96, 48, 24)])
    )
    de = np.linalg.norm(srgb_to_lab(resize(ref, 24)) - srgb_to_lab(resize(cand, 24)), axis=-1).mean()
    out["de24"] = float(de)
    out["color"] = float(max(0.0, 1.0 - de / 40.0))
    return out
