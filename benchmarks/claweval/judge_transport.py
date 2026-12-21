# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep ClawEval judging intact while preserving NVIDIA Inference Hub model routes."""

from __future__ import annotations

import logging
from urllib.parse import quote, urlsplit

import httpx
from claw_eval.graders.llm_judge import LLMJudge


LOGGER = logging.getLogger(__name__)


class NvidiaInferenceGeminiJudge(LLMJudge):
    """A Gemini judge on NVIDIA Inference Hub, asked through the Hub's chat completions route.

    Inference Hub serves a Gemini model on ``/v1/chat/completions`` under its full model ID and refuses the
    ``generateContent`` route. An LLMJudge that takes the ``generateContent`` route for every model named "gemini"
    would have each request refused, retry until it gives up and return no result, which a grader scores as 0
    with no error. So ``evaluate`` and ``evaluate_visual`` always take the chat completions route here.
    Evaluation prompts, generation settings, parsing, retries, and score computation remain LLMJudge's.

    ``_call_gemini`` stays for a caller that asks for the ``generateContent`` route by name.
    """

    def __init__(self, *, model_id: str, api_key: str, base_url: str) -> None:
        endpoint = urlsplit(base_url)
        if (
            endpoint.scheme != "https"
            or endpoint.hostname != "inference-api.nvidia.com"
            or endpoint.path.rstrip("/") not in {"", "/v1"}
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("NVIDIA Gemini judge requires an HTTPS Inference Hub root or /v1 base URL")
        self.gemini_endpoint = f"https://{endpoint.netloc}/v1beta/models/{quote(model_id, safe='/')}:generateContent"
        self._hub_api_key = api_key
        super().__init__(model_id=model_id, api_key=api_key, base_url=f"https://{endpoint.netloc}/v1")
        # Whatever the LLMJudge at hand decided from the model name: scored requests go to chat completions.
        self._use_gemini = False

    def _call_gemini(
        self,
        system_prompt: str,
        user_content: str | list[dict],
        *,
        json_mode: bool = False,
        max_tokens: int = 8192,
    ) -> str:
        """One ``generateContent`` call. Returns the answer text without thought parts, empty when the reply has
        none or the prompt was blocked (``promptFeedback.blockReason``): judging an empty answer is the caller's
        job. HTTP and transport errors raise, and so does a reply with neither candidates nor a block reason.

        ``json_mode`` asks for a JSON reply (``generationConfig.responseMimeType``).
        """
        if isinstance(user_content, str):
            parts = [{"text": user_content}]
        else:
            parts = []
            for item in user_content:
                if item.get("type") == "text":
                    parts.append({"text": item["text"]})
                elif item.get("type") == "image_url":
                    url = item["image_url"]["url"]
                    if not url.startswith("data:"):
                        raise ValueError("ClawEval visual evidence must be inline image data")
                    metadata, data = url.split(",", 1)
                    parts.append({"inline_data": {"mime_type": metadata.split(":")[1].split(";")[0], "data": data}})
                else:
                    raise ValueError("Unsupported ClawEval Gemini evidence part")
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
        }
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if system_prompt:
            body["system_instruction"] = {"parts": [{"text": system_prompt}]}
        response = httpx.post(
            self.gemini_endpoint,
            json=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._hub_api_key}"},
            timeout=300.0,
        )
        response.raise_for_status()
        reply = response.json()
        candidates = reply.get("candidates")
        if not candidates:
            # A blocked prompt gets no candidates, only a block reason. The graded content can cause it, so it is an
            # empty answer for the caller to judge, not a failure to retry.
            block_reason = (reply.get("promptFeedback") or {}).get("blockReason")
            if not block_reason:
                raise ValueError("NVIDIA Gemini judge reply has neither candidates nor a block reason")
            LOGGER.warning("NVIDIA Gemini judge blocked the prompt (%s); returning an empty answer", block_reason)
            return ""
        candidate = candidates[0]
        return "".join(
            part.get("text", "") for part in candidate.get("content", {}).get("parts", []) if not part.get("thought")
        )


def create_judge(*, model_id: str, api_key: str, base_url: str) -> LLMJudge:
    """Select the Hub route adapter only for NVIDIA-hosted Gemini judges."""
    if urlsplit(base_url).hostname == "inference-api.nvidia.com" and "gemini" in model_id.lower():
        return NvidiaInferenceGeminiJudge(model_id=model_id, api_key=api_key, base_url=base_url)
    return LLMJudge(model_id=model_id, api_key=api_key, base_url=base_url)
