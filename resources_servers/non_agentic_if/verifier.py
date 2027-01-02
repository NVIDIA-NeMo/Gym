# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify one captured turn against the frozen request and private criteria."""

import fcntl
import json
from pathlib import Path

from benchmarks.non_agentic_if.prepare import digest, records, write_private_bytes
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models import reconstruct_upstream_chat_completion
from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse

from .delivery import (
    canonical_bytes,
    canonical_hash,
    judge_projection,
    policy_request,
    response_params,
    stored_capture,
    visible_delivery,
)
from .judge import DeferredJudgeError, assess, judge_settings


class VerifyRequest(BaseVerifyRequest):
    task_id: str
    verifier_metadata: dict[str, str]


class VerifyResponse(BaseVerifyResponse):
    task_id: str
    grade: str | None
    status: str
    judge_attempt: int | None = None


class Verifier:
    def __init__(self, dataset: Path, receipts: Path, captures: Path, profile: str):
        self.dataset, self.receipts, self.captures, self.profile = dataset, receipts, captures, profile
        self.requests = {row["id"]: row for row in records(dataset / "requests.jsonl")}
        self.criteria = {row["id"]: row["criteria"] for row in records(dataset / "criteria.jsonl")}

    async def evaluate(self, payload: dict, work: Path) -> dict:
        return await assess(payload, self.dataset, work / "judge", profile=self.profile)

    async def verify(self, body: VerifyRequest) -> VerifyResponse:
        task = body.task_id
        binding = json.loads((self.receipts / "run-binding.json").read_bytes())
        if (
            task not in binding["requested_ids"]
            or body.verifier_metadata != {"task_id": task}
            or binding["judge_profile"] != judge_settings(self.profile)
            or binding["release"] != digest(self.dataset / "release_manifest.json")
        ):
            raise ValueError("Verification does not match the selected task or scoring profile")
        work = self.receipts / canonical_hash(task)
        row = self.requests[task]
        wire, raw, capture = stored_capture(body.response.model_dump(mode="json"), self.captures)
        request = policy_request(row, binding["model"]["id"])
        count = json.loads((work / "profile.json").read_bytes())["count"]
        caps = list(
            dict.fromkeys(
                min(cap, binding["model"]["max_model_len"] - count)
                for cap in binding["release_profile"]["context_bounded_output_caps"]
            )
        )
        cap = body.responses_create_params.max_output_tokens
        if cap not in caps or cap <= 0:
            raise ValueError("Output limit is outside the frozen schedule")
        request.update(max_tokens=cap, stream=False)
        expected = NeMoGymResponseCreateParamsNonStreaming.model_validate(response_params(request))
        if (
            body.responses_create_params != expected
            or any(wire.get(key) != value for key, value in request.items() if key != "stream")
            or wire.keys()
            - request.keys()
            - {"logprobs", "top_logprobs", "return_token_ids", "return_tokens_as_token_ids", "stream_options"}
        ):
            raise ValueError("Stock model server changed a frozen request field")
        completion = reconstruct_upstream_chat_completion(raw)
        if body.response.id != completion["id"] or completion["model"] != wire["model"]:
            raise ValueError("Delivery belongs to a different policy response")

        def result(status: str, grade: str | None = None, attempt: int | None = None) -> VerifyResponse:
            return VerifyResponse(
                task_id=task,
                responses_create_params=body.responses_create_params,
                response=body.response,
                status=status,
                grade=grade,
                judge_attempt=attempt,
                reward=float(grade == "pass"),
                mask_sample=grade is None,
                failure_kind=f"non_agentic_if:{status}" if grade is None else None,
            )

        try:
            version, visible = visible_delivery(completion, row["membership"])
        except ValueError:
            return result("unscored_delivery")
        if body.response.output_text != (visible.get("content") or ""):
            raise ValueError("Response text differs from the captured delivery")
        if version not in {"v2.2", "v2.4-native-action"} and cap != caps[-1]:
            return result("retry_larger_cap")
        run_hash = canonical_hash(binding)
        selection = {"item_id": task, "capture_sha256": capture, "profile": run_hash}
        payload, receipt = judge_projection(
            row=row,
            criteria=self.criteria[task],
            wire_request=wire,
            raw=raw,
            manifest_sha256=run_hash,
            selection_sha256=canonical_hash(selection),
            capture_sha256=capture,
            source_verifier_sha256=digest(Path(__file__).with_name("delivery.py")),
        )
        # The relay can resend /verify after a disconnect. Never dispatch a second judge concurrently.
        with (work / ".verify.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return result("judge_deferred")
            path = work / "selection.json"
            if path.exists() and json.loads(path.read_bytes()) != selection:
                raise ValueError("The selected response changed")
            write_private_bytes(path, canonical_bytes(selection) + b"\n")
            if receipt is not None:
                write_private_bytes(work / "delivery.json", canonical_bytes(receipt) + b"\n")
            try:
                grade = await self.evaluate(payload, work)
            except DeferredJudgeError:
                return result("judge_deferred")
            except (RuntimeError, ValueError, KeyError):
                # Preserve the generated answer and its observations before stopping admission.
                return result("judge_interrupted")
            return result(grade["status"], grade["grade"], grade.get("attempt") if "response" in grade else None)
