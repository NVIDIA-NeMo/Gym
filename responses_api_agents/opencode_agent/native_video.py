# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recover the exact native-video tool observations persisted by OpenCode's bridge."""

import hashlib
import json
from typing import Any


METADATA_KEY = "nemo_gym.native_video.v1"


def native_video_tool_output(state: dict[str, Any], fallback: str) -> str | list[dict[str, Any]]:
    """Restore media in the exported transcript, respecting OpenCode's compaction marker."""
    metadata = state.get("metadata")
    observation = metadata.get(METADATA_KEY) if isinstance(metadata, dict) else None
    if observation is None or state.get("status") != "completed" or state.get("time", {}).get("compacted") is not None:
        return fallback
    if not isinstance(observation, dict) or observation.get("version") != 1:
        raise ValueError("Invalid persisted OpenCode native-video observation")
    parts = observation.get("content")
    if not isinstance(parts, list):
        raise ValueError("OpenCode native-video observation has no ordered content")
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) > 2 * 1024**3 or hashlib.sha256(encoded).hexdigest() != observation.get("id"):
        raise ValueError("OpenCode native-video observation digest or size is invalid")
    converted = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("OpenCode native-video observation has an invalid content part")
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            converted.append({"type": "input_text", "text": part["text"]})
        elif part.get("type") in {"image_url", "video_url"}:
            kind = part["type"]
            source = part.get(kind)
            url = source.get("url") if isinstance(source, dict) else None
            if not isinstance(url, str) or not url:
                raise ValueError("OpenCode native-video observation has an invalid media URL")
            if kind == "image_url":
                converted.append({"type": "input_image", "image_url": url, "detail": source.get("detail", "auto")})
            else:
                if not url.startswith("data:video/mp4;base64,"):
                    raise ValueError("OpenCode native-video observation requires an embedded MP4")
                converted.append({"type": "input_video", "video_url": url})
        else:
            raise ValueError("OpenCode native-video observation has an unsupported content part")
    if not any(part["type"] == "input_video" for part in converted):
        raise ValueError("OpenCode native-video observation contains no video")
    return converted
