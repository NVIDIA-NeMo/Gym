# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import base64
import io

from PIL import Image

from nemo_gym.core import split_tool_output_images
from resources_servers.moldraft.app import ConstraintXtbRequest, cut_middle, png_data_url, xcontrol


def _png(width, height):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format="PNG")
    return buf.getvalue()


def _size(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


def test_png_data_url_cap_is_optional():
    assert _size(png_data_url(_png(4000, 1000), 2048)) == (2048, 512)
    assert _size(png_data_url(_png(4000, 1000), None)) == (4000, 1000)


def test_cut_middle_keeps_head_and_tail():
    text = "a" * 60 + "b" * 60
    out = cut_middle(text, 100)
    assert out.startswith("a" * 50) and "[... OMITTED ~5 TOKENS ...]" in out and "b" * 50 in out
    assert cut_middle("short", 100) == "short"


def test_xcontrol_is_one_based():
    body = ConstraintXtbRequest(
        input_xyz="a.xyz",
        output_xyz="b.xyz",
        force_constant=0.5,
        distance_constraints=[{"atoms": [0, 1], "value": 1.5}],
        dihedral_constraints=[{"atoms": [0, 1, 2, 3], "value": 180.0}],
    )
    assert (
        xcontrol(body)
        == "$constrain\n  force constant=0.5\n  distance: 1, 2, 1.5\n  dihedral: 1, 2, 3, 4, 180.0\n$end\n"
    )


def test_image_replies_use_the_tool_output_images_key():
    url = png_data_url(_png(8, 8), None)
    rest, images = split_tool_output_images({"text": "[image]", "tool_output_images": [{"image_url": url}]})
    assert rest == {"text": "[image]"} and [image.image_url for image in images] == [url]
