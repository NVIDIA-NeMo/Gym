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
"""Capture usage telemetry events in tests, and check them against Gym's copy of the central schema."""

import json
from collections.abc import Callable
from pathlib import Path

import jsonschema
import pytest

from nemo_gym.client import usage_telemetry


# Gym's event definitions copied from the central NeMo telemetry schema. The endpoint answers a payload that does
# not match with an HTTP 400 that the sender drops, so this check is the only place a mismatch shows up.
SCHEMA = json.loads(
    (
        Path(__file__).resolve().parents[1] / "unit_tests" / "client" / "fixtures" / "usage_telemetry_schema.json"
    ).read_text()
)


def assert_matches_schema(event_name: str, parameters: dict) -> None:
    validator = jsonschema.Draft7Validator(
        {"definitions": SCHEMA["definitions"], "$ref": f"#/definitions/events/{event_name}"}
    )
    validator.validate(parameters)


def isolate_usage_telemetry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Clear the opt-out and CI variables, keep the install ID under ``tmp_path``, and reset the run record."""
    for name in (
        "DO_NOT_TRACK",
        "NEMO_TELEMETRY_ENABLED",
        "NEMO_TELEMETRY_ENDPOINT",
        "NEMO_DEPLOYMENT_TYPE",
        usage_telemetry.TRAINING_LIB_ENV_VAR,
        *usage_telemetry._CI_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(usage_telemetry._SERVER_PROCESS_ENV_VAR, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(usage_telemetry, "_run", None)
    monkeypatch.setattr(usage_telemetry, "_pending_task_sources", {})
    monkeypatch.setattr(usage_telemetry, "_pending_tasksets", {})
    monkeypatch.setattr(usage_telemetry, "_in_cli_command", False)


def capture_sent(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict], list[Callable[[], None]]]:
    """Collect sent payloads instead of posting them, and atexit callbacks instead of registering them.

    The fake sender returns an object, as a started sender process would, so ``send_event`` also logs the payload.
    """
    payloads: list[dict] = []
    exit_callbacks: list[Callable[[], None]] = []

    def fake_sender(payload: dict) -> object:
        payloads.append(payload)
        return object()

    monkeypatch.setattr(usage_telemetry, "_spawn_sender", fake_sender)
    monkeypatch.setattr(usage_telemetry.atexit, "register", exit_callbacks.append)
    return payloads, exit_callbacks


def run_events(payloads: list[dict]) -> list[dict]:
    """The parameters of every ``gym_run`` event in ``payloads``, each checked against the schema."""
    events = [event for payload in payloads for event in payload["events"] if event["name"] == "gym_run"]
    for event in events:
        assert_matches_schema("gym_run", event["parameters"])
    return [event["parameters"] for event in events]
