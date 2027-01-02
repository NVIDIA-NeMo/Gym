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
"""Model server for speech-recognition endpoints that implement OpenAI `POST /v1/audio/transcriptions`.

Unlike `vllm_model`, which splices audio into a chat request for an audio LLM, this server sends the row's audio as a
multipart upload to a transcription endpoint (for example `vllm serve` of a transcription-only ASR model) and returns
the transcript as the assistant message.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import os
import re
from asyncio import Semaphore
from time import time
from typing import Optional
from uuid import uuid4

from aiohttp import ClientTimeout
from fastapi import HTTPException, Request

from nemo_gym.client import raise_for_status, request
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models import BaseResponsesAPIModelConfig, Body, SimpleResponsesAPIModel


_AUDIO_KEYS = ("audio_data", "audio_path")
_DATA_URI = re.compile(r"^data:(?P<mime>[^;,]+)?(?:;[^,]*)?;base64,(?P<data>.*)$", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")


class AudioTranscriptionModelConfig(BaseResponsesAPIModelConfig):
    base_url: str
    model: str
    api_key: Optional[str] = None
    # Language sent with every request whose row carries no `metadata.language` (ISO-639-1 code, for example "en").
    # Unset: the endpoint's own default (for multilingual prompt models, automatic language identification).
    default_language: Optional[str] = None
    # Directory that relative `metadata.audio_path` values resolve against.
    audio_root: Optional[str] = None
    num_concurrent_requests: int = 32
    request_timeout_s: float = 600.0
    # Collapse runs of whitespace and trim the transcript. Endpoints that drop special tokens (such as language tags)
    # from the text can leave doubled or trailing spaces behind.
    collapse_whitespace: bool = True
    # Request the streamed form (`stream=true`, `stream_include_usage=true`). vLLM reports token usage only there;
    # the plain JSON response carries audio duration only, which leaves Gym's token-count health check without data.
    stream_for_usage: bool = True


class AudioTranscriptionModel(SimpleResponsesAPIModel):
    config: AudioTranscriptionModelConfig

    def model_post_init(self, context) -> None:
        self._semaphore = Semaphore(self.config.num_concurrent_requests)
        return super().model_post_init(context)

    def _mints_response_ids(self) -> bool:
        return True

    # ------------------------------------------------------------------ audio input
    def _load_audio(self, metadata: dict) -> tuple[bytes, str, str]:
        """Return (bytes, filename, content type) for the row's `metadata.audio_data` or `metadata.audio_path`."""
        present = [key for key in _AUDIO_KEYS if metadata.get(key)]
        if len(present) != 1:
            raise HTTPException(
                422, f"Exactly one of metadata.{' / metadata.'.join(_AUDIO_KEYS)} is required, got {present}."
            )
        if present[0] == "audio_data":
            match = _DATA_URI.match(metadata["audio_data"])
            if match is None:
                raise HTTPException(422, "metadata.audio_data must be a base64 data URI.")
            try:
                audio = base64.b64decode(match["data"], validate=False)
            except binascii.Error as error:
                raise HTTPException(422, f"metadata.audio_data is not valid base64: {error}") from error
            mime = match["mime"] or "application/octet-stream"
            return audio, "audio" + (mimetypes.guess_extension(mime) or ""), mime
        path = metadata["audio_path"]
        if not os.path.isabs(path):
            if not self.config.audio_root:
                raise HTTPException(422, f"metadata.audio_path={path!r} is relative but audio_root is not set.")
            path = os.path.join(self.config.audio_root, path)
        try:
            with open(path, "rb") as stream:
                audio = stream.read()
        except OSError as error:
            raise HTTPException(422, f"Could not read metadata.audio_path {path!r}: {error}") from error
        return audio, os.path.basename(path), mimetypes.guess_type(path)[0] or "application/octet-stream"

    @staticmethod
    def _multipart(fields: dict[str, str], audio: bytes, filename: str, content_type: str) -> tuple[bytes, str]:
        """Encode a multipart/form-data body as bytes, so a retried request can resend it."""
        boundary = f"nemo-gym-{uuid4().hex}"
        parts = []
        for name, value in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode()
        )
        parts.append(audio)
        parts.append(f"\r\n--{boundary}--\r\n".encode())
        return b"".join(parts), f"multipart/form-data; boundary={boundary}"

    @staticmethod
    def _parse_stream(body: str) -> tuple[str, Optional[dict]]:
        """Join the `choices[].delta.content` of an OpenAI transcription SSE stream; return (text, usage or None)."""
        text, usage = [], None
        for line in body.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise HTTPException(502, f"transcription stream error: {event['error']}")
            for choice in event.get("choices") or []:
                text.append((choice.get("delta") or {}).get("content") or "")
            if event.get("usage"):
                usage = event["usage"]
        return "".join(text), usage

    async def _transcribe(
        self, audio: bytes, filename: str, content_type: str, language: Optional[str]
    ) -> tuple[str, Optional[dict]]:
        """Return (transcript, usage). Usage is `{prompt_tokens, completion_tokens, ...}` when the endpoint reports it."""
        fields = {"model": self.config.model, "response_format": "json"}
        if language:
            fields["language"] = language
        if self.config.stream_for_usage:
            fields["stream"] = "true"
            fields["stream_include_usage"] = "true"
        body, multipart_type = self._multipart(fields, audio, filename, content_type)
        headers = {"Content-Type": multipart_type}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        async with self._semaphore:
            response = await request(
                "POST",
                f"{self.config.base_url.rstrip('/')}/audio/transcriptions",
                data=body,
                headers=headers,
                timeout=ClientTimeout(total=self.config.request_timeout_s),
            )
            await raise_for_status(response)
            if self.config.stream_for_usage:
                text, usage = self._parse_stream(await response.text())
            else:
                payload = await response.json()
                text = payload.get("text", "") if isinstance(payload, dict) else ""
                usage = payload.get("usage") if isinstance(payload, dict) else None
        if self.config.collapse_whitespace:
            text = _WHITESPACE.sub(" ", text).strip()
        if not usage or "completion_tokens" not in usage:
            usage = None  # e.g. {"type": "duration", ...}: no token counts
        return text, usage

    # ------------------------------------------------------------------ Gym model server API
    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        metadata = dict(body.metadata or {})
        audio, filename, content_type = self._load_audio(metadata)
        text, usage = await self._transcribe(
            audio, filename, content_type, metadata.get("language") or self.config.default_language
        )
        return NeMoGymResponse(
            id=f"resp_{uuid4().hex}",
            created_at=int(time()),
            model=self.config.model,
            object="response",
            status="completed",  # scorers such as audio_eval score only completed responses
            output=[
                {
                    "id": f"msg_{uuid4().hex}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            tool_choice=body.tool_choice if "tool_choice" in body else "auto",
            parallel_tool_calls=body.parallel_tool_calls,
            tools=body.tools,
            temperature=body.temperature,
            top_p=body.top_p,
            max_output_tokens=body.max_output_tokens,
            metadata=body.metadata,
            instructions=body.instructions,
            usage=None
            if usage is None
            else {
                "input_tokens": usage.get("prompt_tokens", 0),
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": usage["completion_tokens"],
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": usage.get("total_tokens", usage.get("prompt_tokens", 0) + usage["completion_tokens"]),
            },
        )

    async def chat_completions(
        self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        """Transcribe the last `audio_url` / `input_audio` part of the chat messages."""
        audio_metadata: dict = {}
        for message in body.messages:
            content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
            for part in content if isinstance(content, list) else []:
                part = part if isinstance(part, dict) else part.model_dump()
                if part.get("type") == "audio_url":
                    audio_metadata = {"audio_data": part["audio_url"]["url"]}
                elif part.get("type") == "input_audio":
                    fmt = part["input_audio"].get("format", "wav")
                    audio_metadata = {"audio_data": f"data:audio/{fmt};base64,{part['input_audio']['data']}"}
        audio, filename, content_type = self._load_audio(audio_metadata)
        language = (body.metadata or {}).get("language") if getattr(body, "metadata", None) else None
        text, usage = await self._transcribe(audio, filename, content_type, language or self.config.default_language)
        return NeMoGymChatCompletion.model_validate(
            {
                "id": f"chatcmpl_{uuid4().hex}",
                "object": "chat.completion",
                "created": int(time()),
                "model": self.config.model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                **({"usage": usage} if usage else {}),
            }
        )


if __name__ == "__main__":
    AudioTranscriptionModel.run_webserver()
