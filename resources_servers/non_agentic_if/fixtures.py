# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline verification using fictional tasks and captured streams."""

import tempfile
from hashlib import sha256
from pathlib import Path

from nemo_gym.verification.verifier_fixture import VerifierFixture

from .delivery import canonical_bytes, canonical_hash
from .judge import DIRECT_CODEX_PROFILE, judge_settings
from .verifier import Verifier, VerifyRequest


class FixtureVerifier(Verifier):
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        messages = [{"role": "user", "content": "Reply with Cedar."}]
        request = {"model": "fixture", "messages": messages, "temperature": 0.7, "seed": 17, "max_tokens": 32768}
        tasks = {"positive": "Cedar.", "negative": "Maple."}
        (root / "release_manifest.json").write_bytes(b"{}")
        (root / "run-binding.json").write_bytes(
            canonical_bytes(
                {
                    "release": canonical_hash({}),
                    "requested_ids": list(tasks),
                    "judge_profile": judge_settings(DIRECT_CODEX_PROFILE),
                    "model": {"id": "fixture", "max_model_len": 65536},
                    "release_profile": {"context_bounded_output_caps": [32768]},
                }
            )
        )
        for task, text in tasks.items():
            directory = root / canonical_hash(task)
            directory.mkdir()
            (directory / "profile.json").write_bytes(b'{"count": 1}')
            with (root / "requests.jsonl").open("ab") as requests:
                requests.write(
                    canonical_bytes(
                        {
                            "id": task,
                            "baseline_request": request,
                            "membership": {},
                            "baseline_provenance": {"input_sha256": canonical_hash({"messages": messages})},
                        }
                    )
                    + b"\n"
                )
            with (root / "criteria.jsonl").open("ab") as criteria:
                criteria.write(
                    canonical_bytes({"id": task, "criteria": [{"criterion_id": "tree", "mechanical_checks": []}]})
                    + b"\n"
                )
            event = {
                "id": task,
                "object": "chat.completion.chunk",
                "created": 2026,
                "model": "fixture",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }
            raw = b"data: " + canonical_bytes(event) + b"\n\ndata: [DONE]\n\n"
            stream = sha256(raw).hexdigest()
            receipt = {"request": request | {"stream": True}, "response_sha256": stream}
            (root / f"{stream}.sse").write_bytes(raw)
            (root / f"{canonical_hash(receipt)}.json").write_bytes(canonical_bytes(receipt))
        super().__init__(root, root, root, DIRECT_CODEX_PROFILE)

    async def evaluate(self, payload: dict, work: Path) -> dict:
        return {"status": "graded", "grade": "pass" if payload["new_response"]["content"] == "Cedar." else "fail"}


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=FixtureVerifier,
    request_model=VerifyRequest,
    cases_path=Path(__file__).parent / "tests/verifier_cases.jsonl",
)
