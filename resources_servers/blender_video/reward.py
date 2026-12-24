# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reward for one rollout: mean over the matched frames of a pixel-match score, each part normalised so the anchor
image (flat gray, or the reference's flat mean colour) earns 0 and an exact match earns 1."""

import numpy as np

from resources_servers.blender_video.metrics import frame_metrics, load_rgb


W_COLOR, W_STRUCT = 0.5, 0.5
ANCHOR = "gray"


def _norm(s, s0):
    """`s` rescaled so the anchor's score `s0` maps to 0 and an exact match to 1 (`s` itself for a flat reference)."""
    if s0 >= 1.0 - 1e-6:
        return float(np.clip(s, 0.0, 1.0))
    return float(np.clip((s - s0) / (1.0 - s0), 0.0, 1.0))


def anchor_image(ref, anchor):
    return np.full_like(ref, 0.5) if anchor == "gray" else np.broadcast_to(ref.mean((0, 1)), ref.shape).copy()


def frame_reward(ref, cand, anchor=None):
    m = frame_metrics(ref, cand)
    base = frame_metrics(ref, anchor_image(ref, anchor or ANCHOR))
    color, struct = _norm(m["color"], base["color"]), _norm(m["ssim_low"], base["ssim_low"])
    return W_COLOR * color + W_STRUCT * struct, {**m, "color_norm": color, "struct_norm": struct}


def rollout_reward(ref_paths, cand_paths, size, anchor=None):
    per = []
    for rp, cp in zip(ref_paths, cand_paths):
        r, d = frame_reward(load_rgb(rp, size), load_rgb(cp, size), anchor)
        per.append({"reward": r, **d})
    return float(np.mean([p["reward"] for p in per])), per
