# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from responses_api_models.audio_transcription_model import app as app_module
from responses_api_models.audio_transcription_model.app import AudioTranscriptionModel, AudioTranscriptionModelConfig


AUDIO = b"RIFF\x00\x00\x00\x00WAVEfake"
DATA_URI = "data:audio/wav;base64," + base64.b64encode(AUDIO).decode()
SSE = (
    'data: {"choices":[{"delta":{"content":"Hallo"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"  Welt. "}}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":5,"total_tokens":6}}\n\n'
    "data: [DONE]\n\n"
)


def _server(**overrides) -> AudioTranscriptionModel:
    config = AudioTranscriptionModelConfig(
        host="0.0.0.0",
        port=8081,
        entrypoint="",
        name="",
        base_url="http://asr:8000/v1/",
        model="asr-model",
        **overrides,
    )
    return AudioTranscriptionModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))


def _fake_response(*, text: str | None = None, payload: dict | None = None) -> MagicMock:
    response = MagicMock()
    response.ok = True
    response.text = AsyncMock(return_value=text)
    response.json = AsyncMock(return_value=payload)
    return response


def _multipart_fields(body: bytes) -> dict[str, bytes]:
    """name -> raw value of each part (the file part included)."""
    fields = {}
    for part in body.split(b"--nemo-gym-")[1:]:
        if b'name="' not in part:
            continue
        name = part.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        fields[name] = part.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]
    return fields


class TestAudioTranscriptionModel:
    def test_streamed_request_returns_transcript_and_usage(self, monkeypatch) -> None:
        sent = {}

        async def fake_request(method, url, **kwargs):
            sent.update(method=method, url=url, **kwargs)
            return _fake_response(text=SSE)

        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        client = TestClient(_server(default_language="de").setup_webserver())

        response = client.post("/v1/responses", json={"input": "transcribe", "metadata": {"audio_data": DATA_URI}})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "completed"
        assert body["output"][0]["content"][0]["text"] == "Hallo Welt."  # whitespace collapsed and trimmed
        assert body["usage"]["input_tokens"] == 1
        assert body["usage"]["output_tokens"] == 5
        assert sent["method"] == "POST"
        assert sent["url"] == "http://asr:8000/v1/audio/transcriptions"
        fields = _multipart_fields(sent["data"])
        assert fields["model"] == b"asr-model"
        assert fields["language"] == b"de"  # default_language, since the row has none
        assert fields["stream"] == b"true"
        assert fields["file"] == AUDIO

    def test_row_language_overrides_default(self, monkeypatch) -> None:
        sent = {}

        async def fake_request(method, url, **kwargs):
            sent.update(kwargs)
            return _fake_response(text=SSE)

        monkeypatch.setattr(app_module, "request", fake_request)
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        client = TestClient(_server(default_language="de").setup_webserver())

        client.post("/v1/responses", json={"input": "x", "metadata": {"audio_data": DATA_URI, "language": "ja"}})

        assert _multipart_fields(sent["data"])["language"] == b"ja"

    def test_json_mode_reports_no_token_usage(self, monkeypatch) -> None:
        payload = {"text": "hello world", "usage": {"type": "duration", "seconds": 3}}
        monkeypatch.setattr(app_module, "request", AsyncMock(return_value=_fake_response(payload=payload)))
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        client = TestClient(_server(stream_for_usage=False).setup_webserver())

        body = client.post("/v1/responses", json={"input": "x", "metadata": {"audio_data": DATA_URI}}).json()

        assert body["output"][0]["content"][0]["text"] == "hello world"
        assert body["usage"] is None

    def test_audio_path_resolves_against_audio_root(self, tmp_path) -> None:
        (tmp_path / "clip.flac").write_bytes(AUDIO)
        audio, filename, content_type = _server(audio_root=str(tmp_path))._load_audio({"audio_path": "clip.flac"})
        assert (audio, filename, content_type) == (AUDIO, "clip.flac", "audio/flac")

    @pytest.mark.parametrize(
        "metadata",
        [
            {},
            {"audio_data": DATA_URI, "audio_path": "/x.wav"},
            {"audio_data": "not-a-data-uri"},
            {"audio_path": "rel.wav"},
        ],
    )
    def test_invalid_audio_metadata_is_rejected(self, metadata) -> None:
        with pytest.raises(HTTPException) as error:
            _server()._load_audio(metadata)
        assert error.value.status_code == 422

    def test_stream_error_event_raises(self) -> None:
        with pytest.raises(HTTPException) as error:
            AudioTranscriptionModel._parse_stream('data: {"error": {"message": "boom"}}\n\n')
        assert error.value.status_code == 502

    def test_chat_completions_transcribes_input_audio(self, monkeypatch) -> None:
        monkeypatch.setattr(app_module, "request", AsyncMock(return_value=_fake_response(text=SSE)))
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        client = TestClient(_server().setup_webserver())
        part = {"type": "input_audio", "input_audio": {"data": base64.b64encode(AUDIO).decode(), "format": "wav"}}

        response = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": [part]}], "model": "asr-model"}
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["choices"][0]["message"]["content"] == "Hallo Welt."
        assert body["usage"]["completion_tokens"] == 5
        assert json.loads(json.dumps(body))  # serializable
