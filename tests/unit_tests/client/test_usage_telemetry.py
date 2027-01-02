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
import json
import os
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import jsonschema
import pytest
from pytest import MonkeyPatch

import nemo_gym.cli.main as cli_main
from nemo_gym.client import usage_telemetry
from nemo_gym.client.usage_telemetry import (
    build_cli_command_parameters,
    get_or_create_install_id,
    record_cli_command,
    reportable_exception_type,
    telemetry_enabled,
    telemetry_endpoint,
)


# Gym's event definitions copied from the central NeMo telemetry schema. The endpoint answers a payload that does
# not match with an HTTP 400 that the sender drops, so this check is the only place a mismatch shows up.
SCHEMA = json.loads((Path(__file__).parent / "fixtures" / "usage_telemetry_schema.json").read_text())


def assert_matches_schema(event_name: str, parameters: dict) -> None:
    validator = jsonschema.Draft7Validator(
        {"definitions": SCHEMA["definitions"], "$ref": f"#/definitions/events/{event_name}"}
    )
    validator.validate(parameters)


class UserDefinedError(Exception):
    pass


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "DO_NOT_TRACK",
        "NEMO_TELEMETRY_ENABLED",
        "NEMO_TELEMETRY_ENDPOINT",
        "NEMO_DEPLOYMENT_TYPE",
        *usage_telemetry._CI_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture
def sent(monkeypatch: MonkeyPatch) -> list[dict]:
    payloads: list[dict] = []

    def fake_sender(payload: dict) -> object:
        payloads.append(payload)
        return object()

    monkeypatch.setattr(usage_telemetry, "_spawn_sender", fake_sender)
    return payloads


class TestOptOut:
    def test_off_by_default(self) -> None:
        assert usage_telemetry.ENABLED_BY_DEFAULT is False
        assert telemetry_enabled() is False

    def test_nemo_telemetry_enabled_turns_it_on_and_off(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        assert telemetry_enabled() is True
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "false")
        assert telemetry_enabled() is False

    def test_do_not_track_wins(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        assert telemetry_enabled() is False

    def test_nothing_is_sent_when_off(self, sent: list[dict]) -> None:
        record_cli_command(command="env start", exit_code=0, exc=None, duration_sec=1.0)
        assert sent == []
        assert not usage_telemetry.sent_events_log_path().exists()


class TestEndpoint:
    def test_default_is_the_nvidia_endpoint(self) -> None:
        assert telemetry_endpoint() == usage_telemetry.DEFAULT_ENDPOINT

    @pytest.mark.parametrize(
        "endpoint, allowed",
        [
            ("https://example.com/events", True),
            ("http://127.0.0.1:9000/events", True),
            ("http://localhost:9000/events", True),
            ("http://example.com/events", False),
            ("file:///tmp/events", False),
        ],
    )
    def test_override_must_be_https_or_localhost(self, monkeypatch: MonkeyPatch, endpoint: str, allowed: bool) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENDPOINT", endpoint)
        assert (telemetry_endpoint() == endpoint) is allowed

    def test_disallowed_override_sends_nothing(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setenv("NEMO_TELEMETRY_ENDPOINT", "http://example.com/events")
        record_cli_command(command="env start", exit_code=0, exc=None, duration_sec=1.0)
        assert sent == []


class TestSentEventsLog:
    def _read_log(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_every_sent_payload_is_logged(self, monkeypatch: MonkeyPatch, sent: list[dict], tmp_path: Path) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        record_cli_command(command="env start", exit_code=0, exc=None, duration_sec=1.0)
        record_cli_command(command="eval run", exit_code=1, exc=None, duration_sec=2.0)

        log_path = usage_telemetry.sent_events_log_path()
        assert log_path == tmp_path / "config" / "nemo_gym" / "telemetry_sent_events.jsonl"
        assert self._read_log(log_path) == sent

    def test_a_payload_the_sender_did_not_take_is_not_logged(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setattr(usage_telemetry, "_spawn_sender", lambda payload: None)
        usage_telemetry.send_event({"events": []})
        assert not usage_telemetry.sent_events_log_path().exists()

    def test_log_starts_a_new_file_past_the_size_cap(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setattr(usage_telemetry, "SENT_EVENTS_LOG_MAX_BYTES", 1)
        usage_telemetry.send_event({"n": 1})
        usage_telemetry.send_event({"n": 2})

        log_path = usage_telemetry.sent_events_log_path()
        assert self._read_log(log_path) == [{"n": 2}]
        assert self._read_log(log_path.with_name(f"{log_path.name}.1")) == [{"n": 1}]

    def test_an_unwritable_log_never_breaks_sending(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, sent: list[dict]
    ) -> None:
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(blocker))
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        usage_telemetry.send_event({"n": 1})
        assert sent == [{"n": 1}]

    def test_send_event_honors_the_opt_out(self, sent: list[dict]) -> None:
        usage_telemetry.send_event({"n": 1})
        assert sent == []
        assert not usage_telemetry.sent_events_log_path().exists()

    def test_log_is_private_to_the_user(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        usage_telemetry.send_event({"n": 1})
        assert usage_telemetry.sent_events_log_path().stat().st_mode & 0o777 == 0o600

    def test_existing_log_is_made_private(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        path = usage_telemetry.sent_events_log_path()
        path.parent.mkdir(parents=True)
        path.write_text("")
        path.chmod(0o644)
        usage_telemetry.send_event({"n": 1})
        assert path.stat().st_mode & 0o777 == 0o600

    def test_event_is_logged_when_chmod_is_refused(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        def refuse_chmod(fd: int, mode: int) -> None:
            raise PermissionError("chmod not supported on this mount")

        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setattr(usage_telemetry.os, "fchmod", refuse_chmod, raising=False)
        usage_telemetry.send_event({"n": 1})
        assert self._read_log(usage_telemetry.sent_events_log_path()) == [{"n": 1}]

    def test_event_is_logged_when_another_process_rolled_over_first(
        self, monkeypatch: MonkeyPatch, sent: list[dict]
    ) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setattr(usage_telemetry, "SENT_EVENTS_LOG_MAX_BYTES", 1)
        usage_telemetry.send_event({"n": 1})

        def already_rolled_over(src: object, dst: object) -> None:
            raise FileNotFoundError(src)

        monkeypatch.setattr(usage_telemetry.os, "replace", already_rolled_over)
        usage_telemetry.send_event({"n": 2})
        assert self._read_log(usage_telemetry.sent_events_log_path())[-1] == {"n": 2}


class TestInstallId:
    def test_first_call_creates_and_later_calls_reuse(self, tmp_path: Path) -> None:
        install_id, created = get_or_create_install_id()
        assert created is True
        assert (tmp_path / "config" / "nemo_gym" / "telemetry_id").read_text().strip() == install_id

        again, created_again = get_or_create_install_id()
        assert (again, created_again) == (install_id, False)

    def test_empty_file_is_repaired(self, tmp_path: Path) -> None:
        path = tmp_path / "config" / "nemo_gym" / "telemetry_id"
        path.parent.mkdir(parents=True)
        path.write_text("")
        install_id, created = get_or_create_install_id()
        assert created is False
        assert get_or_create_install_id() == (install_id, False)
        assert list(path.parent.iterdir()) == [path]

    def test_id_rotates_after_30_days_without_a_first_run(self, tmp_path: Path) -> None:
        install_id, created = get_or_create_install_id()
        assert created is True
        path = tmp_path / "config" / "nemo_gym" / "telemetry_id"
        almost = time.time() - usage_telemetry.INSTALL_ID_ROTATION_SECONDS + 60
        os.utime(path, (almost, almost))
        assert get_or_create_install_id() == (install_id, False)

        expired = time.time() - usage_telemetry.INSTALL_ID_ROTATION_SECONDS - 60
        os.utime(path, (expired, expired))
        rotated, created_again = get_or_create_install_id()
        assert rotated != install_id
        assert created_again is False
        assert get_or_create_install_id() == (rotated, False)

    def test_install_id_file_is_private_to_the_user(self, tmp_path: Path) -> None:
        previous_umask = os.umask(0o022)  # The common default, under which a plain write would be 0644.
        try:
            self._create_and_rotate_install_id(tmp_path)
        finally:
            os.umask(previous_umask)

    def _create_and_rotate_install_id(self, tmp_path: Path) -> None:
        get_or_create_install_id()
        path = tmp_path / "config" / "nemo_gym" / "telemetry_id"
        assert path.stat().st_mode & 0o777 == 0o600

        expired = time.time() - usage_telemetry.INSTALL_ID_ROTATION_SECONDS - 60
        os.utime(path, (expired, expired))
        get_or_create_install_id()
        assert path.stat().st_mode & 0o777 == 0o600

    def test_corrupt_file_is_replaced_with_a_uuid(self, tmp_path: Path) -> None:
        path = tmp_path / "config" / "nemo_gym" / "telemetry_id"
        path.parent.mkdir(parents=True)
        path.write_text("not-an-id " * 1000)
        install_id, _ = get_or_create_install_id()
        assert install_id == str(uuid.UUID(install_id))
        assert path.read_text().strip() == install_id

    def test_filesystem_without_hard_links_still_saves_the_id(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        def no_hard_links(src: object, dst: object) -> None:
            raise PermissionError("hard links are not supported")

        monkeypatch.setattr(usage_telemetry.os, "link", no_hard_links)
        install_id, created = get_or_create_install_id()
        assert created is True
        assert get_or_create_install_id() == (install_id, False)
        assert list((tmp_path / "config" / "nemo_gym").iterdir()) == [
            tmp_path / "config" / "nemo_gym" / "telemetry_id"
        ]

    def test_unwritable_config_dir_is_never_a_first_run(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        blocker = tmp_path / "not_a_dir"
        blocker.write_text("")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(blocker))
        first, created = get_or_create_install_id()
        second, _ = get_or_create_install_id()
        assert created is False
        assert first != second


class TestCliCommandParameters:
    def test_exception_types_from_user_code_are_hidden(self) -> None:
        assert reportable_exception_type(None) == "none"
        assert reportable_exception_type(ValueError("x")) == "ValueError"
        assert reportable_exception_type(UserDefinedError("secret-project-name")) == "other"

    def test_generated_exception_class_names_are_hidden(self) -> None:
        # Ray names its runtime-built exception classes after the user's class, for example "RayTaskError(MyError)".
        generated = type("RayTaskError(UserDefinedError)", (RuntimeError,), {"__module__": "builtins"})
        assert reportable_exception_type(generated()) == "other"

    @pytest.mark.parametrize(
        "exit_code, exc, status",
        [
            (0, None, "success"),
            (2, None, "failure"),
            (1, RuntimeError("boom"), "failure"),
            (130, KeyboardInterrupt(), "interrupted"),
            (130, None, "interrupted"),
            (143, None, "interrupted"),
        ],
    )
    def test_status(self, exit_code: int, exc: BaseException | None, status: str) -> None:
        parameters = build_cli_command_parameters(
            command="env start", exit_code=exit_code, exc=exc, duration_sec=0.5, first_run=False
        )
        assert_matches_schema("gym_cli_command", parameters)
        assert parameters["taskStatus"] == status
        assert parameters["nemoSource"] == "gym"

    def test_schema_copy_rejects_unregistered_fields(self) -> None:
        parameters = build_cli_command_parameters(
            command="env start", exit_code=0, exc=None, duration_sec=0.5, first_run=False
        )
        with pytest.raises(jsonschema.ValidationError):
            assert_matches_schema("gym_cli_command", {**parameters, "hostname": "my-laptop"})

    def test_deployment_types_match_the_registered_enum(self) -> None:
        registered = set(SCHEMA["definitions"]["types"]["DeploymentTypeEnum"]["enum"])
        assert set(usage_telemetry._DEPLOYMENT_TYPES) | {"undefined"} == registered

    @pytest.mark.parametrize(
        "setting, expected", [(None, "cli"), ("nvidia-internal", "nvidia-internal"), ("my-company", "cli")]
    )
    def test_deployment_type_marks_internal_runs(
        self, monkeypatch: MonkeyPatch, setting: str | None, expected: str
    ) -> None:
        if setting is not None:
            monkeypatch.setenv("NEMO_DEPLOYMENT_TYPE", setting)
        parameters = build_cli_command_parameters(
            command="env start", exit_code=0, exc=None, duration_sec=0.5, first_run=False
        )
        assert parameters["deploymentType"] == expected
        assert_matches_schema("gym_cli_command", parameters)

    def test_unlisted_os_is_reported_as_other(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(usage_telemetry.platform, "system", lambda: "FreeBSD")
        parameters = build_cli_command_parameters(
            command="env start", exit_code=0, exc=None, duration_sec=0.5, first_run=False
        )
        assert parameters["os"] == "other"
        assert_matches_schema("gym_cli_command", parameters)

    def test_ci_is_flagged(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        parameters = build_cli_command_parameters(
            command="env start", exit_code=0, exc=None, duration_sec=0.5, first_run=False
        )
        assert parameters["isCi"] is True


class TestCliHook:
    def _run(self, monkeypatch: MonkeyPatch, argv: list[str], dispatch_effect: BaseException | None) -> None:
        def fake_dispatch(target: str, overrides: list[str]) -> None:
            if dispatch_effect is not None:
                raise dispatch_effect

        monkeypatch.setattr(cli_main, "dispatch", fake_dispatch)
        monkeypatch.setattr(sys, "argv", ["gym", *argv])
        cli_main.main()

    def test_successful_command_is_recorded(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        self._run(monkeypatch, ["env", "resolve"], None)

        assert len(sent) == 1
        payload = sent[0]
        assert payload["clientId"] == usage_telemetry.CLIENT_ID
        assert payload["eventSchemaVer"] == usage_telemetry.SCHEMA_VERSION == SCHEMA["schemaVersion"]
        install_id = (Path(usage_telemetry.install_id_path())).read_text().strip()
        assert payload["sessionId"] == install_id
        [event] = payload["events"]
        assert event["name"] == "gym_cli_command"
        assert_matches_schema(event["name"], event["parameters"])
        assert event["parameters"]["command"] == "env resolve"
        assert event["parameters"]["taskStatus"] == "success"
        assert event["parameters"]["firstRun"] is True

    def test_failed_command_is_recorded_and_still_raises(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        with pytest.raises(RuntimeError):
            self._run(monkeypatch, ["env", "start"], RuntimeError("boom"))

        [event] = sent[0]["events"]
        assert event["parameters"]["command"] == "env start"
        assert event["parameters"]["taskStatus"] == "failure"
        assert event["parameters"]["exitCode"] == 1
        assert event["parameters"]["exceptionType"] == "RuntimeError"

    def test_exit_code_is_kept(self, monkeypatch: MonkeyPatch, sent: list[dict]) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        with pytest.raises(SystemExit):
            self._run(monkeypatch, ["env", "start"], SystemExit(3))

        [event] = sent[0]["events"]
        assert event["parameters"]["exitCode"] == 3
        assert event["parameters"]["exceptionType"] == "none"

    @pytest.mark.parametrize(
        "raised, exit_code, status",
        [
            (KeyboardInterrupt(), 130, "interrupted"),
            (SystemExit("config error"), 1, "failure"),
            (SystemExit(None), 0, "success"),
        ],
    )
    def test_context_manager_outcomes(
        self, monkeypatch: MonkeyPatch, sent: list[dict], raised: BaseException, exit_code: int, status: str
    ) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        with pytest.raises(type(raised)):
            with usage_telemetry.cli_command_telemetry("env start"):
                raise raised

        parameters = sent[0]["events"][0]["parameters"]
        assert (parameters["exitCode"], parameters["taskStatus"]) == (exit_code, status)

    def test_a_telemetry_failure_never_breaks_the_command(self, monkeypatch: MonkeyPatch) -> None:
        def broken_sender(payload: dict) -> None:
            raise OSError("no fork")

        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        monkeypatch.setattr(usage_telemetry, "_spawn_sender", broken_sender)
        self._run(monkeypatch, ["env", "resolve"], None)


def test_detached_sender_posts_the_payload(monkeypatch: MonkeyPatch) -> None:
    """The real detached child process posts the payload to the endpoint."""
    received: queue.Queue = queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.put(json.loads(body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NEMO_TELEMETRY_ENDPOINT", f"http://127.0.0.1:{server.server_port}/events")
        payload = {"events": [{"name": "gym_cli_command"}]}
        process = usage_telemetry._spawn_sender(payload)
        assert received.get(timeout=30) == payload
        assert process.wait(timeout=30) == 0
    finally:
        server.shutdown()
        server.server_close()
