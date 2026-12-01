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
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType

import jsonschema
import pytest
from omegaconf import OmegaConf
from pytest import MonkeyPatch

import nemo_gym.cli.main as cli_main
from nemo_gym.client import usage_telemetry
from nemo_gym.client.usage_telemetry import (
    begin_run,
    build_cli_command_parameters,
    get_or_create_install_id,
    note_run_components,
    note_run_rollouts,
    record_cli_command,
    record_library_run,
    reportable_exception_type,
    run_active,
    sanitize_model_name,
    telemetry_enabled,
    telemetry_endpoint,
)
from tests.helpers.usage_telemetry import (
    SCHEMA,
    assert_matches_schema,
    capture_sent,
    isolate_usage_telemetry,
    run_events,
)


class UserDefinedError(Exception):
    pass


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    isolate_usage_telemetry(monkeypatch, tmp_path)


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


class TestRun:
    """The gym_run event: one per process, buckets every name Gym does not ship, never sent from a server process."""

    @pytest.fixture
    def run_sent(self, monkeypatch: MonkeyPatch) -> tuple[list[dict], list]:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
        return capture_sent(monkeypatch)

    def test_nothing_is_recorded_when_off(self, monkeypatch: MonkeyPatch) -> None:
        payloads, exit_callbacks = capture_sent(monkeypatch)
        with usage_telemetry.cli_command_telemetry("env start", run_entry_point="env_start"):
            begin_run()
            assert not run_active()
        assert (payloads, exit_callbacks) == ([], [])

    def test_a_cli_run_is_recorded_once_when_the_command_ends(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, exit_callbacks = run_sent
        with usage_telemetry.cli_command_telemetry("eval run", run_entry_point="eval_run"):
            begin_run()
            note_run_rollouts(task_count=3, rollout_count=12, concurrency=8)
            note_run_rollouts(task_count=2, rollout_count=8, concurrency=None)
            # The supervisor's shutdown leaves a CLI command's run to the command.
            record_library_run("failure")
            begin_run()
        record_library_run("failure")

        [parameters] = run_events(payloads)
        assert (parameters["entryPoint"], parameters["deploymentType"]) == ("eval_run", "cli")
        assert parameters["taskStatus"] == "success"
        assert (parameters["taskCount"], parameters["rolloutCount"], parameters["concurrency"]) == (5, 20, 8)
        assert payloads[0]["sessionId"] == usage_telemetry.install_id_path().read_text().strip()
        # The CLI records the run itself, so nothing is left for interpreter exit.
        assert exit_callbacks == []

    @pytest.mark.parametrize(
        "raised, status",
        [(SystemExit(143), "interrupted"), (RuntimeError("boom"), "failure"), (SystemExit(0), "success")],
    )
    def test_a_cli_run_has_the_commands_outcome(
        self, run_sent: tuple[list[dict], list], raised: BaseException, status: str
    ) -> None:
        payloads, _ = run_sent
        with pytest.raises(type(raised)):
            with usage_telemetry.cli_command_telemetry("env start", run_entry_point="env_start"):
                begin_run()
                raise raised
        [run] = run_events(payloads)
        [command] = [
            event["parameters"]
            for payload in payloads
            for event in payload["events"]
            if event["name"] == "gym_cli_command"
        ]
        assert run["taskStatus"] == command["taskStatus"] == status

    def test_names_gym_does_not_ship_are_reported_as_custom(self, run_sent: tuple[list[dict], list], tmp_path) -> None:
        payloads, _ = run_sent
        checkpoint = tmp_path / "my_checkpoint"
        checkpoint.mkdir()
        config = OmegaConf.create(
            {
                "policy_model_name": "Qwen/Qwen3-8B",
                "policy_model": {"responses_api_models": {"vllm_model": {"model": "${policy_model_name}"}}},
                "local_model": {"responses_api_models": {"acme_secret_model_server": {"model": str(checkpoint)}}},
                "relative_model": {"responses_api_models": {"vllm_model": {"model": "./ckpts/step_10"}}},
                "odd_model": {"responses_api_models": {"openai_model": {"openai_model": "name with spaces"}}},
                "unset_model": {"responses_api_models": {"vllm_model": {"model": "???"}}},
                "tool_env": {"resources_servers": {"example_single_tool_call": {"entrypoint": "app.py"}}},
                "secret_env": {"resources_servers": {"acme_secret_env": {"entrypoint": "app.py"}}},
                "agent": {"responses_api_agents": {"simple_agent": {}}},
                "secret_agent": {"responses_api_agents": {"acme_secret_agent": {}}},
            }
        )
        begin_run()
        note_run_components(config)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert parameters["resourcesServers"] == ["custom", "example_single_tool_call"]
        assert parameters["agentHarnesses"] == ["custom", "simple_agent"]
        assert parameters["modelServerTypes"] == ["custom", "openai_model", "vllm_model"]
        assert parameters["modelNames"] == ["Qwen/Qwen3-8B", "local_path", "other"]
        sent_text = json.dumps(payloads)
        assert "acme_secret" not in sent_text
        assert str(tmp_path) not in sent_text

    def test_environment_servers_and_benchmarks_are_named_when_gym_ships_them(
        self, run_sent: tuple[list[dict], list]
    ) -> None:
        payloads, _ = run_sent
        config = OmegaConf.create(
            {
                "env_server": {"environment_servers": {"single_agent_turn_legacy": {}}},
                "harbor_server": {"environment_servers": {"harbor": {}}},
                "secret_server": {"environment_servers": {"acme_secret_episode": {}}},
                "agent": {
                    "responses_api_agents": {
                        "simple_agent": {
                            "datasets": [
                                {"name": "math-500", "type": "benchmark"},
                                {"name": "acme-secret-benchmark", "type": "benchmark"},
                                {"name": "acme-secret-train", "type": "train"},
                            ]
                        }
                    }
                },
            }
        )
        begin_run()
        note_run_components(config)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert parameters["environmentServers"] == ["custom", "harbor", "single_agent_turn_legacy"]
        # A benchmark Gym does not ship, such as the taskset a task-folder run declares, names no task source.
        assert parameters["taskSources"] == ["gym_benchmark"]
        assert parameters["datasetNames"] == ["math-500"]
        assert "acme_secret" not in json.dumps(payloads) and "acme-secret" not in json.dumps(payloads)

    @pytest.mark.parametrize(
        "entry, source, ref, expected",
        [
            (
                "terminal_bench_4",
                "harbor-registry",
                "harbor:terminal-bench@2.0",
                ("gym_benchmark", "terminal_bench_4"),
            ),
            (None, "harbor-registry", "harbor:terminal-bench@2.0", ("harbor_registry", "terminal-bench@2.0")),
            (None, "harbor-registry", "harbor:terminal-bench@sha256:0a1b", ("harbor_registry", "terminal-bench")),
            (None, "harbor-registry", "harbor:" + "x" * 80, ("harbor_registry", "custom")),
            ("acme_secret_entry", "harbor-registry", "harbor:ds@1.0", ("harbor_registry", "ds@1.0")),
            (None, "harbor-package-store", "harbor:acme/secret@latest", ("harbor_package", "custom")),
            (None, "git", None, ("git", "custom")),
            (None, "local", None, ("task_folder", "custom")),
            ("acme_secret_entry", None, None, ("task_folder", "custom")),
            (None, "a-future-source", None, ("task_folder", "custom")),
        ],
    )
    def test_task_folder_sources(
        self, entry: str | None, source: str | None, ref: str | None, expected: tuple[str, str]
    ) -> None:
        assert usage_telemetry.task_folder_source(entry=entry, source=source, ref=ref) == expected

    def test_a_task_folder_run_reports_only_its_prepared_source(self, run_sent: tuple[list[dict], list]) -> None:
        """The run config declares the prepared taskset as a `type: benchmark` dataset; it is no JSONL source."""
        payloads, _ = run_sent
        usage_telemetry.note_task_folders(taskset="hello_world", entry=None, source="local", ref=None)
        begin_run()
        note_run_components(
            OmegaConf.create(
                {
                    "agent": {
                        "responses_api_agents": {
                            "opencode_agent": {"datasets": [{"name": "hello_world", "type": "benchmark"}]}
                        }
                    }
                }
            )
        )
        note_run_rollouts(task_count=1, rollout_count=1, concurrency=None)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert (parameters["taskSources"], parameters["datasetNames"]) == (["task_folder"], ["custom"])

    def test_a_task_folder_named_like_a_gym_benchmark_is_not_one(self, run_sent: tuple[list[dict], list]) -> None:
        """A private task folder called `math-500` is declared in the run config as a `math-500` benchmark dataset."""
        payloads, _ = run_sent
        usage_telemetry.note_task_folders(taskset="math-500", entry=None, source="local", ref=None)
        begin_run()
        note_run_components(
            OmegaConf.create(
                {
                    "agent": {
                        "responses_api_agents": {
                            "opencode_agent": {"datasets": [{"name": "math-500", "type": "benchmark"}]}
                        }
                    }
                }
            )
        )
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert (parameters["taskSources"], parameters["datasetNames"]) == (["task_folder"], ["custom"])

    def test_task_folders_prepared_before_the_run_begins_are_part_of_it(
        self, run_sent: tuple[list[dict], list]
    ) -> None:
        payloads, _ = run_sent
        usage_telemetry.note_task_folders(
            taskset="terminal-bench-2.0", entry=None, source="harbor-registry", ref="harbor:terminal-bench@2.0"
        )
        usage_telemetry.note_task_folders(taskset="hello_world", entry=None, source="local", ref=None)
        begin_run()
        note_run_rollouts(task_count=1, rollout_count=1, concurrency=None)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert parameters["taskSources"] == ["harbor_registry", "task_folder"]
        assert parameters["datasetNames"] == ["custom", "terminal-bench@2.0"]
        assert usage_telemetry._pending_task_sources == {} and usage_telemetry._pending_tasksets == {}

    def test_nothing_is_noted_when_off(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "false")
        usage_telemetry.note_task_folders(taskset="hello_world", entry=None, source="local", ref=None)
        assert usage_telemetry._pending_task_sources == {}

    @pytest.mark.parametrize("rollouts, sources, names", [(2, ["jsonl"], ["custom"]), (0, [], [])])
    def test_rows_from_an_unnamed_dataset_are_jsonl(
        self, run_sent: tuple[list[dict], list], rollouts: int, sources: list[str], names: list[str]
    ) -> None:
        payloads, _ = run_sent
        begin_run()
        note_run_rollouts(task_count=rollouts, rollout_count=rollouts, concurrency=None)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert (parameters["taskSources"], parameters["datasetNames"]) == (sources, names)

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_an_untracked_entry_in_a_checkout_is_not_shipped(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        import nemo_gym

        checkout = tmp_path / "checkout"
        for entry in ("shipped_entry", "acme_untracked_entry"):
            (checkout / "environments" / "harbor" / entry).mkdir(parents=True)
            (checkout / "environments" / "harbor" / entry / "dataset.toml").write_text("")
        (checkout / "pyproject.toml").write_text("")
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(
            ["git", "-C", str(checkout), "add", "pyproject.toml", "environments/harbor/shipped_entry"], check=True
        )
        monkeypatch.setattr(nemo_gym, "PARENT_DIR", checkout)
        usage_telemetry._shipped_names.cache_clear()
        try:
            assert usage_telemetry._shipped_names("environments/harbor") == {"shipped_entry"}
            assert usage_telemetry.task_folder_source(entry="acme_untracked_entry", source="local", ref=None) == (
                "task_folder",
                "custom",
            )
        finally:
            usage_telemetry._shipped_names.cache_clear()

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_an_untracked_directory_in_a_checkout_is_not_shipped(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        import nemo_gym

        checkout = tmp_path / "checkout"
        for component in ("shipped_env", "acme_untracked_env"):
            (checkout / "resources_servers" / component).mkdir(parents=True)
            (checkout / "resources_servers" / component / "app.py").write_text("")
        (checkout / "pyproject.toml").write_text("")
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(
            ["git", "-C", str(checkout), "add", "pyproject.toml", "resources_servers/shipped_env"], check=True
        )
        monkeypatch.setattr(nemo_gym, "PARENT_DIR", checkout)
        usage_telemetry._shipped_names.cache_clear()
        try:
            assert usage_telemetry.bucket_component_name("resources_servers", "shipped_env") == "shipped_env"
            assert usage_telemetry.bucket_component_name("resources_servers", "acme_untracked_env") == "custom"
        finally:
            usage_telemetry._shipped_names.cache_clear()

    @pytest.mark.parametrize(
        "name, reported",
        [
            ("nvidia/Nemotron-3-Nano", "nvidia/Nemotron-3-Nano"),
            ("gpt-4o-mini", "gpt-4o-mini"),
            ("/models/llama", "local_path"),
            ("~/models/llama", "local_path"),
            ("../llama", "local_path"),
            ("C:\\models\\llama", "local_path"),
            ("file:///models/llama", "local_path"),
            ("org/team/model", "other"),
            ("hf.co/org/model", "other"),
            ("my model", "other"),
            ("x" * 200, "other"),
        ],
    )
    def test_model_names(self, name: str, reported: str) -> None:
        assert sanitize_model_name(name) == reported

    def test_names_the_schema_does_not_accept_are_reported_as_other_or_custom(
        self, run_sent: tuple[list[dict], list], monkeypatch: MonkeyPatch
    ) -> None:
        payloads, _ = run_sent
        # A shipped directory whose name the schema's pattern rejects is reported like a name Gym does not ship.
        monkeypatch.setattr(usage_telemetry, "_shipped_names", lambda subdir: frozenset({"Odd-Name", "vllm_model"}))
        config = OmegaConf.create(
            {
                "odd": {"resources_servers": {"Odd-Name": {}}},
                "nested": {"responses_api_models": {"vllm_model": {"model": "hf.co/org/model"}}},
            }
        )
        begin_run()
        note_run_components(config)
        record_library_run("success")

        [parameters] = run_events(payloads)
        assert parameters["resourcesServers"] == ["custom"]
        assert (parameters["modelServerTypes"], parameters["modelNames"]) == (["vllm_model"], ["other"])

    def test_each_list_keeps_the_first_32_values_in_sorted_order(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, _ = run_sent
        model_names = [f"org/model-{index:02d}" for index in range(40)]
        config = OmegaConf.create(
            {
                f"model_{index}": {"responses_api_models": {"vllm_model": {"model": name}}}
                for index, name in enumerate(model_names)
            }
        )
        begin_run()
        note_run_components(config)
        record_library_run("success")

        [parameters] = run_events(payloads)
        # The cap is Gym's own: the registered schema sets no maximum.
        assert parameters["modelNames"] == sorted(model_names)[:32]

    def test_a_first_command_that_runs_servers_still_counts_as_the_first_run(
        self, run_sent: tuple[list[dict], list]
    ) -> None:
        payloads, _ = run_sent
        assert not usage_telemetry.install_id_path().exists()
        with usage_telemetry.cli_command_telemetry("env start", run_entry_point="env_start"):
            begin_run()

        names = [event["name"] for payload in payloads for event in payload["events"]]
        assert names == ["gym_cli_command", "gym_run"]
        assert payloads[0]["events"][0]["parameters"]["firstRun"] is True
        assert payloads[0]["sessionId"] == payloads[1]["sessionId"]

    def test_an_oracle_validation_from_eval_run_records_no_run(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, _ = run_sent
        with usage_telemetry.cli_command_telemetry("eval run", run_entry_point="eval_run"):
            usage_telemetry.record_no_run()
            begin_run()
            assert not run_active()
        assert run_events(payloads) == []

    def test_the_run_lands_in_the_local_log_of_sent_events(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, _ = run_sent
        begin_run()
        note_run_rollouts(task_count=2, rollout_count=4, concurrency=2)
        record_library_run("success")

        [payload] = payloads
        logged = [json.loads(line) for line in usage_telemetry.sent_events_log_path().read_text().splitlines()]
        assert logged == [payload]
        assert logged[0]["events"][0]["name"] == "gym_run"

    @pytest.mark.parametrize("entry_point", [None, "env_start"])
    def test_nvidia_runs_report_their_deployment_type(
        self, run_sent: tuple[list[dict], list], monkeypatch: MonkeyPatch, entry_point: str | None
    ) -> None:
        payloads, _ = run_sent
        monkeypatch.setenv("NEMO_DEPLOYMENT_TYPE", "nvidia-internal")
        if entry_point is None:
            begin_run()
            record_library_run("success")
        else:
            with usage_telemetry.cli_command_telemetry("env start", run_entry_point=entry_point):
                begin_run()

        [parameters] = run_events(payloads)
        assert parameters["deploymentType"] == "nvidia-internal"

    def test_server_processes_never_record(self, run_sent: tuple[list[dict], list], monkeypatch: MonkeyPatch) -> None:
        payloads, exit_callbacks = run_sent
        # Every server process Gym starts gets this variable.
        monkeypatch.setenv("NEMO_GYM_CONFIG_PATH", "example_single_tool_call")
        begin_run()
        note_run_rollouts(task_count=1, rollout_count=1, concurrency=1)
        record_library_run("success")
        assert (payloads, exit_callbacks) == ([], [])

    def test_a_forked_child_does_not_record_its_parents_run(
        self, run_sent: tuple[list[dict], list], monkeypatch: MonkeyPatch
    ) -> None:
        payloads, _ = run_sent
        begin_run()
        monkeypatch.setattr(usage_telemetry.os, "getpid", lambda: -1)
        record_library_run("success")
        assert payloads == []

    def test_opting_out_after_the_start_sends_nothing(
        self, run_sent: tuple[list[dict], list], monkeypatch: MonkeyPatch
    ) -> None:
        payloads, _ = run_sent
        begin_run()
        monkeypatch.setenv("DO_NOT_TRACK", "1")
        record_library_run("success")
        assert payloads == []

    @pytest.mark.parametrize("command", ["eval reverify", "dataset validate"])
    def test_other_cli_commands_start_no_run(self, run_sent: tuple[list[dict], list], command: str) -> None:
        payloads, _ = run_sent
        # These commands start servers through the supervisor, which calls begin_run().
        with usage_telemetry.cli_command_telemetry(command):
            begin_run()
            assert not run_active()
        assert run_events(payloads) == []

    def test_a_library_run_is_recorded_at_exit_when_never_shut_down(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, exit_callbacks = run_sent
        begin_run()
        [at_exit] = exit_callbacks
        at_exit()
        at_exit()

        [parameters] = run_events(payloads)
        assert (parameters["entryPoint"], parameters["deploymentType"]) == ("library", "library")
        assert parameters["taskStatus"] == "undefined"

    def test_status_comes_from_the_exception_unwinding(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, _ = run_sent
        begin_run()
        with pytest.raises(KeyboardInterrupt):
            try:
                raise KeyboardInterrupt
            finally:
                record_library_run()
        assert run_events(payloads)[0]["taskStatus"] == "interrupted"

    @pytest.mark.parametrize(
        "loaded, declared, expected",
        [
            ((), None, "undefined"),
            (("verl",), None, "verl"),
            (("nemo_rl", "verl"), None, "nemo_rl"),
            # Unsloth and TRL in this process are not detected: their integrations declare themselves.
            (("unsloth", "trl"), None, "undefined"),
            ((), "miles", "miles"),
            ((), " Unsloth ", "unsloth"),
            ((), "trl", "undefined"),
            ((), "my-trainer", "undefined"),
            # A library detected in this process wins over a declared one.
            (("verl",), "miles", "verl"),
        ],
    )
    def test_training_library(
        self,
        run_sent: tuple[list[dict], list],
        monkeypatch: MonkeyPatch,
        loaded: tuple[str, ...],
        declared: str | None,
        expected: str,
    ) -> None:
        payloads, _ = run_sent
        for name in ("nemo_rl", "verl", "unsloth", "trl", "miles"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        for name in loaded:
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        if declared is not None:
            monkeypatch.setenv("NEMO_GYM_TRAINING_LIB", declared)
        begin_run()
        record_library_run("success")
        assert run_events(payloads)[0]["trainingLib"] == expected

    def test_schema_copy_rejects_raw_entry_points(self, run_sent: tuple[list[dict], list]) -> None:
        payloads, _ = run_sent
        begin_run()
        record_library_run("success")
        [parameters] = run_events(payloads)
        with pytest.raises(jsonschema.ValidationError):
            assert_matches_schema("gym_run", {**parameters, "entryPoint": "my_script.py"})
        with pytest.raises(jsonschema.ValidationError):
            assert_matches_schema("gym_run", {key: value for key, value in parameters.items() if key != "taskCount"})


class TestCliRunEntryPoint:
    @pytest.mark.parametrize(
        "argv, entry_point",
        [
            (["env", "start"], "env_start"),
            (["eval", "run"], "eval_run"),
            (["eval", "run", "--no-serve"], "eval_run_no_serve"),
            (["env", "resolve"], None),
        ],
    )
    def test_entry_point_comes_from_the_command(self, argv: list[str], entry_point: str | None) -> None:
        parser = cli_main.build_parser()
        args, _ = parser.parse_known_args(argv)
        assert cli_main._run_entry_point(cli_main._command_path(args), args) == entry_point
