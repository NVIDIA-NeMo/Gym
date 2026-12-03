# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest

from nemo_gym.core import NeMoGymFunctionCallOutput
from responses_api_agents.opencode_agent.native_video import METADATA_KEY, native_video_tool_output


def observation(parts):
    return {
        "version": 1,
        "id": hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "content": parts,
    }


def test_export_restores_native_clip_crop_clip_in_original_order():
    parts = [
        {"type": "text", "text": "source_start_time_s=18; vidéo"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,Yg=="}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,Yw=="}},
    ]
    state = {"status": "completed", "metadata": {METADATA_KEY: observation(parts)}}
    restored = native_video_tool_output(state, "private transport marker")
    result = NeMoGymFunctionCallOutput(call_id="observe", output=restored)
    assert [part["type"] for part in result.output] == ["input_text", "input_video", "input_image", "input_video"]
    assert result.output[0]["text"].endswith("vidéo")
    assert "private transport marker" not in str(result.output)


@pytest.mark.parametrize("state", [{}, {"status": "running"}, {"metadata": {"other": 1}}])
def test_ordinary_tool_outputs_keep_the_existing_path(state):
    assert native_video_tool_output(state, "ordinary tool output") == "ordinary tool output"


def test_compacted_tool_output_does_not_reattach_cleared_native_video():
    state = {"status": "completed", "metadata": {METADATA_KEY: observation([])}, "time": {"compacted": 123}}
    assert native_video_tool_output(state, "[Old tool result content cleared]") == "[Old tool result content cleared]"


@pytest.mark.parametrize(
    "parts,match",
    [
        ([{"type": "video_url", "video_url": {"url": "file:///mutable.mp4"}}], "embedded MP4"),
        ([{"type": "video_url", "video_url": {"url": ""}}], "invalid media URL"),
        ([{"type": "audio_url"}], "unsupported content"),
        ([{"type": "text", "text": "video disappeared"}], "contains no video"),
    ],
)
def test_invalid_export_observations_are_not_silently_converted_to_text(parts, match):
    with pytest.raises(ValueError, match=match):
        native_video_tool_output({"status": "completed", "metadata": {METADATA_KEY: observation(parts)}}, "marker")


def test_export_refuses_modified_observation_bytes():
    content = observation([{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,YQ=="}}])
    content["content"][0]["video_url"]["url"] += "changed"
    with pytest.raises(ValueError, match="digest"):
        native_video_tool_output({"status": "completed", "metadata": {METADATA_KEY: content}}, "marker")
