# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoviePy resizes and exports with Stirrup's Pillow dependency."""

from pathlib import Path


def test_moviepy_resizes_and_exports(tmp_path: Path) -> None:
    from moviepy import ColorClip
    from PIL import Image

    output = tmp_path / "frame.png"
    with ColorClip(size=(8, 8), color=(255, 0, 0), duration=1) as clip:
        resized = clip.resized((4, 4))
        try:
            resized.save_frame(str(output), t=0)
        finally:
            resized.close()
    with Image.open(output) as frame:
        assert frame.size == (4, 4)
        assert frame.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
