# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render an XYZ file as a labelled ball-and-stick picture (runs inside the agent sandbox, matplotlib only).

usage: python render_xyz.py XYZ STATE_JSON OUT_PNG LEFT_RIGHT_DEG UP_DOWN_DEG RESET(0|1)
The view is a rotation matrix kept in STATE_JSON, so each call turns the molecule relative to the last view.
A fresh view puts the molecule's largest extent across the picture.
"""

import json
import os
import sys

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.data import atomic_numbers, covalent_radii  # noqa: E402
from ase.data.colors import jmol_colors  # noqa: E402


def rotation(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main(xyz, state, png, left_right, up_down, reset):
    lines = open(xyz).read().splitlines()
    rows = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    elements = [r[0].capitalize() for r in rows]
    pos = np.array([[float(v) for v in r[1:4]] for r in rows])
    pos -= pos.mean(axis=0)
    if os.path.exists(state) and not reset:
        view = np.array(json.load(open(state))).reshape(3, 3)
    else:
        _, _, axes = np.linalg.svd(pos, full_matrices=False) if len(pos) > 2 else (None, None, np.eye(3))
        view = axes if np.linalg.det(axes) > 0 else axes * np.array([[1], [1], [-1]])
    view = rotation("x", up_down) @ rotation("y", left_right) @ view
    json.dump(view.ravel().tolist(), open(state, "w"))

    p = pos @ view.T
    z = [atomic_numbers.get(e, 0) for e in elements]
    radius = np.array([covalent_radii[n] for n in z])
    fig = plt.figure(figsize=(10, 10), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("white")
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if np.linalg.norm(p[i] - p[j]) < 1.2 * (radius[i] + radius[j]):
                ax.plot(p[[i, j], 0], p[[i, j], 1], color="0.45", lw=3, zorder=min(p[i, 2], p[j, 2]))
    for i in np.argsort(p[:, 2]):
        ax.scatter(
            p[i, 0], p[i, 1], s=900 * radius[i] ** 2, color=jmol_colors[z[i]], edgecolors="black", zorder=p[i, 2]
        )
        ax.text(
            p[i, 0],
            p[i, 1],
            f"{elements[i]}:{i}",
            fontsize=9,
            ha="center",
            va="center",
            zorder=p[i, 2] + 1e-3,
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "alpha": 0.6, "lw": 0},
        )
    span = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]), 1.0) / 2 + 1.5
    cx, cy = (p[:, 0].max() + p[:, 0].min()) / 2, (p[:, 1].max() + p[:, 1].min()) / 2
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(png)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], float(a[3]), float(a[4]), a[5] == "1")
