# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import asyncio
import json
import sys
import time
from asyncio import Semaphore
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from aiohttp import ClientResponseError
from pydantic import ValidationError

from nemo_gym.artifacts.rollout_rows import NG_DISPATCH_DRAINED_KEY
from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    ENVIRONMENT_SERVER_STAMP_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    rollout_run_key,
)
from nemo_gym.core.failure_records import FailureBoundary, FailureEvent, FailureReport
from nemo_gym.core.failure_transport import FailureHeader
from nemo_gym.eval.rollout_reverification import (
    _RECOVERY_TWO_SOURCES_WARNING,
    ATIF_PROVENANCE_KEY,
    JUDGE_FAILED_FAILURE_CLASS,
    NG_FAILURE_CLASS_KEY,
    NG_NO_PERSIST_KEY,
    CacheKeysByStatus,
    InputRolloutPair,
    OutputPaths,
    RolloutReverificationConfig,
    RolloutReverificationHelper,
    _agent_to_rs_mapping_from_agent_blocks,
    _agent_to_rs_mapping_from_resources_only_config,
    _build_agent_to_resources_server_mapping,
    _build_verify_payload,
    _call_aggregate_metrics,
    _check_reverify_mode,
    _drop_cache_from_payloads,
    _get_rs_names,
    _guard_atif_preflight,
    _guard_reverify_mode,
    _is_judge_failure,
    _load_cache_keys_by_status,
    _load_reverified_results,
    _parse_output_line_key,
    _prepare_atif_payloads,
    _prepare_output_fpaths,
    _prepare_payloads,
    _project_reverification_row,
    _recovery_rollout_predicate,
    _reject_multistage_recovery_source,
    _resources_server_exposes_tools_over_mcp,
    _rollout_verify_debug_summary,
    _rs_for_row,
    _run_verification_payloads,
    _seed_output_with_successes,
    _yield_inputs_and_rollouts_paired,
    summarize_cache_usage,
)
from nemo_gym.rollouts.rollout_collection import NG_OMITTED_ROLLOUT_KEY, NG_TERMINAL_KEY
from nemo_gym.server_runtime.base_resources_server import ReverifyMode
from nemo_gym.trajectory.atif_reverification import AtifProjectionError
from nemo_gym.utils.path_utils import aggregation_sources_path_for, failures_path_for
from tests.helpers.reverification import build_reverification_payload


_TOOL_TRAJECTORY_SHA256 = (
    "431aae09e1a1a3cfd478c44f730d0432c0052eb06fe387d4d90aec4bacf4b660"  # pragma: allowlist secret
)
_RESPONSES_TRAJECTORY_SHA256 = (
    "8d9c3c2d21c4ef0a8d9488eac560b1fdfaa532712b8a4fc628023a94d0bab825"  # pragma: allowlist secret
)


class TestRolloutReverificationConfig:
    """Field-level validation on RolloutReverificationConfig."""

    def _kwargs(self, **overrides) -> dict:
        return {
            "materialized_inputs_jsonl_fpath": "in.jsonl",
            "rollouts_jsonl_fpath": "r.jsonl",
            "output_jsonl_fpath": "out.jsonl",
            **overrides,
        }

    @pytest.mark.parametrize("field", ["num_samples_in_parallel", "limit"])
    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_non_positive_positive_int_fields_rejected(self, field: str, bad_value: int) -> None:
        """num_samples_in_parallel and limit must be >= 1 (0 is meaningless: Semaphore(0) / re-verify no rows)."""
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            RolloutReverificationConfig(**self._kwargs(**{field: bad_value}))

    @pytest.mark.parametrize("field", ["num_samples_in_parallel", "limit"])
    def test_positive_int_fields_none_and_positive_allowed(self, field: str) -> None:
        """Omitting the field (None) means unbounded/no-limit; a positive value is kept."""
        assert getattr(RolloutReverificationConfig(**self._kwargs()), field) is None
        assert getattr(RolloutReverificationConfig(**self._kwargs(**{field: 4})), field) == 4

    def test_verify_timeout_seconds_is_off_by_default_and_must_be_positive(self) -> None:
        assert RolloutReverificationConfig(**self._kwargs()).verify_timeout_seconds is None
        assert RolloutReverificationConfig(**self._kwargs(verify_timeout_seconds=90)).verify_timeout_seconds == 90
        for bad_value in (0, -1):
            with pytest.raises(ValidationError):
                RolloutReverificationConfig(**self._kwargs(verify_timeout_seconds=bad_value))

    def test_resume_from_cache_defaults_to_false(self) -> None:
        """resume_from_cache is opt-in: default runs start fresh."""
        assert RolloutReverificationConfig(**self._kwargs()).resume_from_cache is False
        assert RolloutReverificationConfig(**self._kwargs(resume_from_cache=True)).resume_from_cache is True

    def test_overwrite_defaults_to_false(self) -> None:
        """overwrite is opt-in: by default an existing output file is protected (raises)."""
        assert RolloutReverificationConfig(**self._kwargs()).overwrite is False
        assert RolloutReverificationConfig(**self._kwargs(overwrite=True)).overwrite is True

    def test_judge_failed_only_defaults_to_false(self) -> None:
        """judge_failed_only is opt-in: default reverify is not in recovery mode."""
        assert RolloutReverificationConfig(**self._kwargs()).judge_failed_only is False
        assert RolloutReverificationConfig(**self._kwargs(judge_failed_only=True)).judge_failed_only is True

    def test_append_defaults_to_false(self) -> None:
        assert RolloutReverificationConfig(**self._kwargs()).append is False

    def test_append_requires_judge_failed_only(self) -> None:
        """append is a recovery-only knob; using it without judge_failed_only is a config error."""
        with pytest.raises(ValidationError, match="only valid together with `judge_failed_only`"):
            RolloutReverificationConfig(**self._kwargs(append=True))

    def test_append_and_overwrite_are_mutually_exclusive(self) -> None:
        with pytest.raises(ValidationError, match="mutually exclusive"):
            RolloutReverificationConfig(**self._kwargs(append=True, judge_failed_only=True, overwrite=True))

    def test_append_with_judge_failed_only_is_valid(self) -> None:
        cfg = RolloutReverificationConfig(**self._kwargs(append=True, judge_failed_only=True))
        assert cfg.append is True

    def test_atif_manifest_is_a_distinct_input_mode(self) -> None:
        cfg = RolloutReverificationConfig(
            **self._kwargs(
                input_format="atif",
                rollouts_jsonl_fpath=None,
                atif_manifest_jsonl_fpath="manifest.jsonl",
            )
        )

        assert cfg.input_format == "atif"
        assert cfg.atif_manifest_jsonl_fpath == "manifest.jsonl"

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"rollouts_jsonl_fpath": None}, "requires `rollouts_jsonl_fpath`"),
            ({"atif_manifest_jsonl_fpath": "manifest.jsonl"}, "only valid with input_format=atif"),
            (
                {"input_format": "atif", "rollouts_jsonl_fpath": None, "atif_manifest_jsonl_fpath": None},
                "requires `atif_manifest_jsonl_fpath`",
            ),
            (
                {"input_format": "atif", "atif_manifest_jsonl_fpath": "manifest.jsonl"},
                "cannot be combined with input_format=atif",
            ),
            (
                {
                    "input_format": "atif",
                    "rollouts_jsonl_fpath": None,
                    "atif_manifest_jsonl_fpath": "manifest.jsonl",
                    "judge_failed_only": True,
                },
                "does not support judge-failure recovery",
            ),
            (
                {
                    "input_format": "atif",
                    "rollouts_jsonl_fpath": None,
                    "atif_manifest_jsonl_fpath": "manifest.jsonl",
                    "force": True,
                },
                "requires a stateless verifier",
            ),
            (
                {
                    "input_format": "atif",
                    "rollouts_jsonl_fpath": None,
                    "atif_manifest_jsonl_fpath": "manifest.jsonl",
                    "resume_from_cache": True,
                },
                "cache keys include source hashes",
            ),
        ],
    )
    def test_input_mode_conflicts_are_rejected(self, overrides: dict, match: str) -> None:
        with pytest.raises(ValidationError, match=match):
            RolloutReverificationConfig(**self._kwargs(**overrides))

    def test_atif_projection_error_exits_the_cli_cleanly(self, capsys: pytest.CaptureFixture[str]) -> None:
        from nemo_gym.cli.utils import exit_cleanly_on_config_error

        @exit_cleanly_on_config_error
        def fail_projection() -> None:
            raise AtifProjectionError("invalid ATIF manifest row 2")

        with pytest.raises(SystemExit) as exc_info:
            fail_projection()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Error: invalid ATIF manifest row 2" in captured.out
        assert "Traceback" not in captured.out + captured.err


class TestAgentToRsMappingFromAgentBlocks:
    """Tests for RolloutReverificationHelper._agent_to_rs_mapping_from_agent_blocks.

    Covers configs that have responses_api_agents blocks, e.g. benchmarks/birdbench/config.yaml
    """

    def test_single_agent_maps_to_its_resources_server(self) -> None:
        config = {
            "text_to_sql_agent": {
                "responses_api_agents": {
                    "simple_agent": {"resources_server": {"name": "text_to_sql_resources_server"}}
                }
            }
        }
        assert _agent_to_rs_mapping_from_agent_blocks(config) == {"text_to_sql_agent": "text_to_sql_resources_server"}

    def test_multiple_agents_each_map_to_own_resources_server(self) -> None:
        config = {
            "agent_alpha": {"responses_api_agents": {"impl": {"resources_server": {"name": "rs_alpha"}}}},
            "agent_beta": {"responses_api_agents": {"impl": {"resources_server": {"name": "rs_beta"}}}},
        }
        assert _agent_to_rs_mapping_from_agent_blocks(config) == {
            "agent_alpha": "rs_alpha",
            "agent_beta": "rs_beta",
        }

    def test_agent_without_resources_server_name_is_excluded(self) -> None:
        """An agent block missing resources_server.name contributes nothing to the mapping."""
        config = {
            "agent_no_rs": {"responses_api_agents": {"impl": {"resources_server": {}}}},
        }
        assert _agent_to_rs_mapping_from_agent_blocks(config) == {}

    def test_non_agent_blocks_are_ignored(self) -> None:
        """Blocks without responses_api_agents (e.g. resources-only) don't appear in the result."""
        config = {
            "rs_block": {"resources_servers": {"mcqa": {}}},
        }
        assert _agent_to_rs_mapping_from_agent_blocks(config) == {}


class TestAgentToRsMappingFromResourcesOnlyConfig:
    """Tests for RolloutReverificationHelper._agent_to_rs_mapping_from_resources_only_config.

    Covers configs that have only resources_servers blocks with no agent, e.g. resources_servers/mcqa/config.yaml.
    """

    def test_single_resources_server_maps_any_key_to_it(self) -> None:
        config = {"mcqa_resources_server": {"resources_servers": {"mcqa": {"grading_mode": None}}}}
        result = _agent_to_rs_mapping_from_resources_only_config(config)
        assert result["whatever_agent_ran_the_rollout"] == "mcqa_resources_server"
        assert result["another_agent"] == "mcqa_resources_server"

    def test_multiple_resources_servers_raises(self) -> None:
        config = {
            "rs_one": {"resources_servers": {"impl_one": {}}},
            "rs_two": {"resources_servers": {"impl_two": {}}},
        }
        with pytest.raises(ConfigError, match="multiple resources servers"):
            _agent_to_rs_mapping_from_resources_only_config(config)

    def test_no_resources_servers_raises(self) -> None:
        config = {"some_unrelated_block": {"something": "else"}}
        with pytest.raises(ConfigError, match="no resources server found"):
            _agent_to_rs_mapping_from_resources_only_config(config)


class TestBuildAgentToResourcesServerMapping:
    """Tests for _build_agent_to_resources_server_mapping: verifies routing via
    agent blocks when present, falling back to resources-server blocks when not."""

    def test_agent_based_config_routes_via_agent_blocks(self) -> None:
        config = {
            "text_to_sql_agent": {
                "responses_api_agents": {
                    "simple_agent": {"resources_server": {"name": "text_to_sql_resources_server"}}
                }
            }
        }
        assert _build_agent_to_resources_server_mapping(config) == {
            "text_to_sql_agent": "text_to_sql_resources_server"
        }

    def test_resources_only_config_routes_via_resources_server_blocks(self) -> None:
        config = {"mcqa_resources_server": {"resources_servers": {"mcqa": {}}}}
        result = _build_agent_to_resources_server_mapping(config)
        assert result["any_agent"] == "mcqa_resources_server"

    def test_agent_without_rs_name_falls_back_to_resources_server_blocks(self) -> None:
        """Agent blocks with no RS name produce no agent→RS entries; resources-only routing takes over."""
        config = {
            "agent_no_rs": {"responses_api_agents": {"impl": {"resources_server": {}}}},
            "verifier_block": {"resources_servers": {"mcqa": {}}},
        }
        result = _build_agent_to_resources_server_mapping(config)
        assert result["any_agent_name"] == "verifier_block"

    @staticmethod
    def _environment_server_config() -> dict:
        """An agent with no resources server, paired with one by an environment server, beside unused resources
        servers (a standalone agent and its verifier)."""
        return {
            "rs_unused_one": {"resources_servers": {"impl_one": {}}},
            "rs_unused_two": {"resources_servers": {"impl_two": {}}},
            "graded_rs": {"resources_servers": {"impl": {}}},
            "opencode_agent": {"responses_api_agents": {"opencode_agent": {"resources_server": None}}},
            "episode_server": {
                "environment_servers": {
                    "single_agent_turn": {
                        "resources_server": {"type": "resources_servers", "name": "graded_rs"},
                        "agent_server": {"type": "responses_api_agents", "name": "opencode_agent"},
                    }
                }
            },
        }

    def test_environment_server_pairs_agent_with_its_resources_server(self) -> None:
        config = self._environment_server_config()
        mapping = _build_agent_to_resources_server_mapping(config)
        assert mapping == {"opencode_agent": "graded_rs"}
        stamped = {ENVIRONMENT_SERVER_STAMP_KEY_NAME: "episode_server", AGENT_REF_KEY_NAME: {"name": "opencode_agent"}}
        assert _rs_for_row(stamped, mapping, config) == "graded_rs"
        unstamped = {AGENT_REF_KEY_NAME: {"name": "opencode_agent"}}
        assert _rs_for_row(unstamped, mapping, config) == "graded_rs"

    def test_environment_pairs_fill_missing_routes_without_overriding_direct_routes(self) -> None:
        config = self._environment_server_config()
        config["direct_agent"] = {"responses_api_agents": {"impl": {"resources_server": {"name": "rs_unused_one"}}}}
        config["direct_agent_episode"] = {
            "environment_servers": {
                "single_agent_turn": {
                    "agent_server": {"name": "direct_agent"},
                    "resources_server": {"name": "rs_unused_two"},
                }
            }
        }

        assert _build_agent_to_resources_server_mapping(config) == {
            "opencode_agent": "graded_rs",
            "direct_agent": "rs_unused_one",
        }

    def test_single_resources_server_still_routes_any_agent_name(self) -> None:
        """With one resources server the catch-all stays: an agent name no environment server lists still routes."""
        config = self._environment_server_config()
        del config["rs_unused_one"], config["rs_unused_two"]
        mapping = _build_agent_to_resources_server_mapping(config)
        assert _rs_for_row({AGENT_REF_KEY_NAME: {"name": "renamed_agent"}}, mapping, config) == "graded_rs"

    def test_agent_paired_with_two_resources_servers_routes_each_row_by_its_stamp(self) -> None:
        config = self._environment_server_config()
        config["second_episode_server"] = {
            "environment_servers": {
                "single_agent_turn": {
                    "resources_server": {"name": "rs_unused_two"},
                    "agent_server": {"name": "opencode_agent"},
                }
            }
        }
        mapping = _build_agent_to_resources_server_mapping(config)
        assert mapping == {}
        stamped = {
            ENVIRONMENT_SERVER_STAMP_KEY_NAME: "second_episode_server",
            AGENT_REF_KEY_NAME: {"name": "opencode_agent"},
        }
        assert _rs_for_row(stamped, mapping, config) == "rs_unused_two"
        with pytest.raises(ConfigError, match="cannot find a resources server for row"):
            _rs_for_row({AGENT_REF_KEY_NAME: {"name": "opencode_agent"}}, mapping, config)


class TestAtifPreflight:
    @staticmethod
    def _tool_payload(agent_name: str = "fixture-agent") -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": agent_name},
            "response": {
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "lookup",
                        "arguments": "{}",
                    },
                    {"type": "function_call_output", "call_id": "call-1", "output": "ok"},
                ]
            },
        }

    @staticmethod
    def _config(*, exposes_tools_over_mcp: bool) -> dict:
        return {
            "fixture-agent": {
                "responses_api_agents": {
                    "fixture": {"resources_server": {"name": "fixture-rs"}},
                }
            },
            "fixture-rs": {
                "resources_servers": {
                    "fixture": {"expose_tools_over_mcp": exposes_tools_over_mcp},
                }
            },
        }

    def _patch_client(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: dict,
        modes: dict[str, ReverifyMode] | None = None,
    ) -> MagicMock:
        client = MagicMock()
        client.global_config_dict = config

        async def get(*, server_name: str, url_path: str) -> ReverifyMode:
            assert url_path == "/reverify_mode"
            return (modes or {}).get(server_name, ReverifyMode.STATELESS)

        client.get = AsyncMock(side_effect=get)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: client)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(side_effect=lambda response: response),
        )
        return client

    @pytest.mark.parametrize("enabled", [False, True])
    def test_reads_boolean_mcp_exposure_flag(self, enabled: bool) -> None:
        config = self._config(exposes_tools_over_mcp=enabled)

        assert _resources_server_exposes_tools_over_mcp(config, "fixture-rs") is enabled

    def test_missing_mcp_exposure_flag_defaults_to_false(self) -> None:
        config = self._config(exposes_tools_over_mcp=False)
        del config["fixture-rs"]["resources_servers"]["fixture"]["expose_tools_over_mcp"]

        assert _resources_server_exposes_tools_over_mcp(config, "fixture-rs") is False

    @pytest.mark.parametrize(("configured", "expected"), [("false", False), ("true", True), (0, False), (1, True)])
    def test_mcp_exposure_uses_resources_server_bool_parsing(self, configured: object, expected: bool) -> None:
        config = self._config(exposes_tools_over_mcp=False)
        config["fixture-rs"]["resources_servers"]["fixture"]["expose_tools_over_mcp"] = configured

        assert _resources_server_exposes_tools_over_mcp(config, "fixture-rs") is expected

    def test_invalid_mcp_exposure_flag_fails_closed(self) -> None:
        config = self._config(exposes_tools_over_mcp=False)
        config["fixture-rs"]["resources_servers"]["fixture"]["expose_tools_over_mcp"] = "not-a-bool"

        with pytest.raises(ConfigError, match="invalid expose_tools_over_mcp"):
            _resources_server_exposes_tools_over_mcp(config, "fixture-rs")

    @pytest.mark.parametrize(
        ("config", "match"),
        [
            ({}, "is missing from the config"),
            ({"fixture-rs": {"resources_servers": {}}}, "must contain exactly one resources_servers entry"),
            ({"fixture-rs": {"resources_servers": {"fixture": "invalid"}}}, "has an invalid config entry"),
        ],
        ids=["missing-block", "missing-implementation", "invalid-implementation"],
    )
    def test_malformed_resources_server_config_fails_closed(self, config: dict, match: str) -> None:
        with pytest.raises(ConfigError, match=match):
            _resources_server_exposes_tools_over_mcp(config, "fixture-rs")

    @pytest.mark.parametrize(
        ("mode", "exposes_mcp", "error", "match"),
        [
            (ReverifyMode.STATELESS, False, None, None),
            (ReverifyMode.UNSUPPORTED, False, ConfigError, "requires stateless verifiers"),
            (ReverifyMode.STATELESS, True, AtifProjectionError, "does not carry Gym's canonical"),
        ],
    )
    async def test_selected_route_must_be_stateless_and_not_mcp_for_tool_calls(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: ReverifyMode,
        exposes_mcp: bool,
        error: type[Exception] | None,
        match: str | None,
    ) -> None:
        self._patch_client(
            monkeypatch,
            self._config(exposes_tools_over_mcp=exposes_mcp),
            {"fixture-rs": mode},
        )

        if error is None:
            await _guard_atif_preflight([self._tool_payload()])
        else:
            with pytest.raises(error, match=match):
                await _guard_atif_preflight([self._tool_payload()])

    @pytest.mark.parametrize(
        ("agent_mode", "agent_mcp", "task_mode", "task_mcp", "error"),
        [
            (ReverifyMode.UNSUPPORTED, True, ReverifyMode.STATELESS, False, None),
            (ReverifyMode.STATELESS, False, ReverifyMode.UNSUPPORTED, False, ConfigError),
            (ReverifyMode.STATELESS, False, ReverifyMode.STATELESS, True, AtifProjectionError),
        ],
    )
    async def test_task_source_is_authoritative_for_the_whole_preflight(
        self,
        monkeypatch: pytest.MonkeyPatch,
        agent_mode: ReverifyMode,
        agent_mcp: bool,
        task_mode: ReverifyMode,
        task_mcp: bool,
        error: type[Exception] | None,
    ) -> None:
        config = self._config(exposes_tools_over_mcp=agent_mcp)
        config["task-rs"] = {
            "resources_servers": {"task": {"expose_tools_over_mcp": task_mcp}},
        }
        client = self._patch_client(
            monkeypatch,
            config,
            {"fixture-rs": agent_mode, "task-rs": task_mode},
        )
        payload = self._tool_payload() | {TASK_SOURCE_KEY_NAME: "task-rs"}

        if error is None:
            await _guard_atif_preflight([payload])
        else:
            with pytest.raises(error):
                await _guard_atif_preflight([payload])
        assert [call.kwargs["server_name"] for call in client.get.await_args_list] == ["task-rs"]

    async def test_low_level_preflight_resolver_can_route_without_agent_ref(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shared resolver supports task_source; ATIF materialization requires agent_ref earlier."""
        config = self._config(exposes_tools_over_mcp=False)
        config["task-rs"] = {
            "resources_servers": {"task": {"expose_tools_over_mcp": False}},
        }
        self._patch_client(monkeypatch, config)
        payload = self._tool_payload()
        payload.pop(AGENT_REF_KEY_NAME)
        payload[TASK_SOURCE_KEY_NAME] = "task-rs"

        await _guard_atif_preflight([payload])

    async def test_unselected_resources_servers_do_not_control_preflight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = self._config(exposes_tools_over_mcp=False)
        config["unrelated-agent"] = {
            "responses_api_agents": {"fixture": {"resources_server": {"name": "unrelated-rs"}}},
        }
        config["unrelated-rs"] = {
            "resources_servers": {"unrelated": {"expose_tools_over_mcp": True}},
        }
        client = self._patch_client(
            monkeypatch,
            config,
            {"fixture-rs": ReverifyMode.STATELESS, "unrelated-rs": ReverifyMode.UNSUPPORTED},
        )

        await _guard_atif_preflight([self._tool_payload()])

        assert [call.kwargs["server_name"] for call in client.get.await_args_list] == ["fixture-rs"]

    async def test_resources_only_config_uses_its_single_mcp_server(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = {
            "fixture-rs": {
                "resources_servers": {
                    "fixture": {"expose_tools_over_mcp": True},
                }
            }
        }
        self._patch_client(monkeypatch, config)

        with pytest.raises(AtifProjectionError, match="MCP-exposed resources server 'fixture-rs'"):
            await _guard_atif_preflight([self._tool_payload("external-agent")])

    async def test_text_only_atif_validates_routing_without_inspecting_mcp_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_client(monkeypatch, self._config(exposes_tools_over_mcp=True))
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._resources_server_exposes_tools_over_mcp",
            lambda *_args: pytest.fail("text-only ATIF should not inspect MCP configuration"),
        )
        payload = {
            AGENT_REF_KEY_NAME: {"name": "fixture-agent"},
            "response": {"output": [{"type": "message", "content": []}]},
        }

        await _guard_atif_preflight([payload])

    async def test_text_only_atif_rejects_an_unroutable_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_client(monkeypatch, self._config(exposes_tools_over_mcp=False))
        payload = {
            AGENT_REF_KEY_NAME: {"name": "unknown-agent"},
            "response": {"output": [{"type": "message", "content": []}]},
        }

        with pytest.raises(ConfigError, match="cannot find a resources server for row"):
            await _guard_atif_preflight([payload])

    async def test_run_rejects_before_preparing_output_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_client(monkeypatch, self._config(exposes_tools_over_mcp=True))
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install",
            lambda value: Path(value),
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._prepare_atif_payloads",
            lambda *_args, **_kwargs: [self._tool_payload()],
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._prepare_output_fpaths",
            lambda *_args, **_kwargs: pytest.fail("output paths must not be touched before the ATIF guard"),
        )
        config = RolloutReverificationConfig(
            input_format="atif",
            materialized_inputs_jsonl_fpath="inputs.jsonl",
            rollouts_jsonl_fpath=None,
            atif_manifest_jsonl_fpath="manifest.jsonl",
            output_jsonl_fpath="existing-output.jsonl",
            overwrite=True,
        )

        with pytest.raises(AtifProjectionError, match="does not carry Gym's canonical"):
            await RolloutReverificationHelper().run_from_config(config)

    async def test_invalid_text_routing_preserves_existing_output_before_overwrite(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch_client(monkeypatch, self._config(exposes_tools_over_mcp=False))
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install",
            lambda value: Path(value),
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._prepare_atif_payloads",
            lambda *_args, **_kwargs: [
                {
                    AGENT_REF_KEY_NAME: {"name": "unknown-agent"},
                    "response": {"output": [{"type": "message", "content": []}]},
                }
            ],
        )
        output = tmp_path / "existing-output.jsonl"
        output.write_text("existing result\n")
        config = RolloutReverificationConfig(
            input_format="atif",
            materialized_inputs_jsonl_fpath="inputs.jsonl",
            rollouts_jsonl_fpath=None,
            atif_manifest_jsonl_fpath="manifest.jsonl",
            output_jsonl_fpath=str(output),
            overwrite=True,
        )

        with pytest.raises(ConfigError, match="cannot find a resources server for row"):
            await RolloutReverificationHelper().run_from_config(config)

        assert output.read_text() == "existing result\n"


class TestGetRsNames:
    """Tests for _get_rs_names: extracts unique RS names, handling the keyless-defaultdict edge case."""

    def test_regular_dict_returns_unique_rs_names(self) -> None:
        result = _get_rs_names({"agent_a": "rs_a", "agent_b": "rs_b"})
        assert sorted(result) == ["rs_a", "rs_b"]

    def test_regular_dict_deduplicates_shared_rs(self) -> None:
        result = _get_rs_names({"agent_a": "rs_shared", "agent_b": "rs_shared"})
        assert result == ["rs_shared"]

    def test_empty_regular_dict_returns_empty_list(self) -> None:
        assert _get_rs_names({}) == []

    def test_keyless_defaultdict_materialises_factory_value(self) -> None:
        """Resources-only configs produce a keyless defaultdict; .values() is empty, so _get_rs_names
        must call default_factory() to surface the single RS name."""
        mapping = defaultdict(lambda: "mcqa_resources_server")
        result = _get_rs_names(mapping)
        assert result == ["mcqa_resources_server"]

    def test_defaultdict_with_keys_uses_values_not_factory(self) -> None:
        mapping = defaultdict(lambda: "should_not_appear")
        mapping["agent_a"] = "rs_a"
        mapping["agent_b"] = "rs_a"
        result = _get_rs_names(mapping)
        assert result == ["rs_a"]

    def test_defaultdict_with_no_factory_returns_empty_list(self) -> None:
        mapping: defaultdict = defaultdict(None)
        assert _get_rs_names(mapping) == []


class TestRolloutVerifyDebugSummary:
    def test_rollout_verify_debug_summary_compact(self) -> None:
        resources_server_name = "my_rs"
        row = {
            AGENT_REF_KEY_NAME: {"name": "my_agent"},
            TASK_INDEX_KEY_NAME: 12,
            ROLLOUT_INDEX_KEY_NAME: 3,
            "env_specific_metadata": "do not include",
            "responses_create_params": {"input": "large prompt", "tools": ["large schema"]},
        }

        assert _rollout_verify_debug_summary(row, resources_server_name) == {
            "agent_name": "my_agent",
            TASK_INDEX_KEY_NAME: 12,
            ROLLOUT_INDEX_KEY_NAME: 3,
            "resources_server_name": "my_rs",
        }


class TestYieldInputsAndRolloutsPaired:
    def _write_jsonl(self, path: Path, rows: list) -> None:
        path.write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n")

    def test_pairs_input_and_rollout_by_task_and_rollout_index(self, tmp_path: Path) -> None:
        inputs = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q0"},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q1"},
        ]
        rollouts = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0},
        ]
        inputs_path = tmp_path / "inputs.jsonl"
        rollouts_path = tmp_path / "rollouts.jsonl"
        self._write_jsonl(inputs_path, inputs)
        self._write_jsonl(rollouts_path, rollouts)

        pairs = list(_yield_inputs_and_rollouts_paired(inputs_path, rollouts_path))

        assert len(pairs) == 2
        assert pairs[0] == InputRolloutPair(input=inputs[0], rollout=rollouts[0])
        assert pairs[1] == InputRolloutPair(input=inputs[1], rollout=rollouts[1])

    def test_rollouts_in_different_order_than_inputs_still_paired_correctly(self, tmp_path: Path) -> None:
        inputs = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q0"},
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q1"},
        ]
        rollouts = [
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
        ]
        inputs_path = tmp_path / "inputs.jsonl"
        rollouts_path = tmp_path / "rollouts.jsonl"
        self._write_jsonl(inputs_path, inputs)
        self._write_jsonl(rollouts_path, rollouts)

        pairs = list(_yield_inputs_and_rollouts_paired(inputs_path, rollouts_path))

        assert pairs[0].input["question"] == "q1"
        assert pairs[0].rollout["reward"] == 0.0
        assert pairs[1].input["question"] == "q0"
        assert pairs[1].rollout["reward"] == 1.0

    def test_limit_stops_after_n_rollouts(self, tmp_path: Path) -> None:
        inputs = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "q": i} for i in range(5)]
        rollouts = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": float(i)} for i in range(5)]
        inputs_path = tmp_path / "inputs.jsonl"
        rollouts_path = tmp_path / "rollouts.jsonl"
        self._write_jsonl(inputs_path, inputs)
        self._write_jsonl(rollouts_path, rollouts)

        pairs = list(_yield_inputs_and_rollouts_paired(inputs_path, rollouts_path, limit=3))

        assert len(pairs) == 3
        assert [p.rollout[TASK_INDEX_KEY_NAME] for p in pairs] == [0, 1, 2]

    def test_limit_zero_yields_no_pairs(self, tmp_path: Path) -> None:
        """limit=0 must stop immediately and yield nothing, not iterate all rows."""
        inputs = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "q": i} for i in range(3)]
        rollouts = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": float(i)} for i in range(3)]
        self._write_jsonl(tmp_path / "inputs.jsonl", inputs)
        self._write_jsonl(tmp_path / "rollouts.jsonl", rollouts)

        pairs = list(
            _yield_inputs_and_rollouts_paired(tmp_path / "inputs.jsonl", tmp_path / "rollouts.jsonl", limit=0)
        )

        assert pairs == []

    def test_rollout_with_no_matching_input_raises_config_error(self, tmp_path: Path) -> None:
        inputs = [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q0"}]
        rollouts = [{TASK_INDEX_KEY_NAME: 99, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}]
        inputs_path = tmp_path / "inputs.jsonl"
        rollouts_path = tmp_path / "rollouts.jsonl"
        self._write_jsonl(inputs_path, inputs)
        self._write_jsonl(rollouts_path, rollouts)

        with pytest.raises(ConfigError, match="No matching materialized input row"):
            list(_yield_inputs_and_rollouts_paired(inputs_path, rollouts_path))

    def test_multiple_rollouts_per_task_paired_independently(self, tmp_path: Path) -> None:
        inputs = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "question": "q0"},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "question": "q0"},
        ]
        rollouts = [
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 1, "reward": 0.0},
        ]
        inputs_path = tmp_path / "inputs.jsonl"
        rollouts_path = tmp_path / "rollouts.jsonl"
        self._write_jsonl(inputs_path, inputs)
        self._write_jsonl(rollouts_path, rollouts)

        pairs = list(_yield_inputs_and_rollouts_paired(inputs_path, rollouts_path))

        assert len(pairs) == 2
        assert pairs[0].rollout[ROLLOUT_INDEX_KEY_NAME] == 0
        assert pairs[1].rollout[ROLLOUT_INDEX_KEY_NAME] == 1
        # each rollout is keyed by (task_index, rollout_index), so each gets its own input row
        assert pairs[0].input[ROLLOUT_INDEX_KEY_NAME] == 0
        assert pairs[1].input[ROLLOUT_INDEX_KEY_NAME] == 1

    def test_rollout_predicate_filters_out_non_matching_rows(self, tmp_path: Path) -> None:
        inputs = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "q": i} for i in range(4)]
        rollouts = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": float(i)} for i in range(4)]
        self._write_jsonl(tmp_path / "inputs.jsonl", inputs)
        self._write_jsonl(tmp_path / "rollouts.jsonl", rollouts)

        # keep only even task indices
        pairs = list(
            _yield_inputs_and_rollouts_paired(
                tmp_path / "inputs.jsonl",
                tmp_path / "rollouts.jsonl",
                rollout_predicate=lambda r: r[TASK_INDEX_KEY_NAME] % 2 == 0,
            )
        )

        assert [p.rollout[TASK_INDEX_KEY_NAME] for p in pairs] == [0, 2]

    def test_limit_counts_rows_yielded_after_the_predicate(self, tmp_path: Path) -> None:
        """limit bounds rows actually yielded (post-predicate), not lines scanned."""
        inputs = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "q": i} for i in range(6)]
        rollouts = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": float(i)} for i in range(6)]
        self._write_jsonl(tmp_path / "inputs.jsonl", inputs)
        self._write_jsonl(tmp_path / "rollouts.jsonl", rollouts)

        # predicate keeps evens (0,2,4); limit=2 should give the first two evens
        pairs = list(
            _yield_inputs_and_rollouts_paired(
                tmp_path / "inputs.jsonl",
                tmp_path / "rollouts.jsonl",
                limit=2,
                rollout_predicate=lambda r: r[TASK_INDEX_KEY_NAME] % 2 == 0,
            )
        )

        assert [p.rollout[TASK_INDEX_KEY_NAME] for p in pairs] == [0, 2]


class TestBuildVerifyPayload:
    @pytest.mark.parametrize("errors", [[], ["service_error: HTTP 429"]])
    def test_preserves_original_mcp_environment_without_reusing_its_grade(self, errors: list[str]) -> None:
        pair = InputRolloutPair(
            input={
                "task_id": {"taskset": "mcp_atlas", "task_id": "a"},
                "task_input": {"verifier_metadata": {"task_id": "a", "claims": ["A claim"]}},
            },
            rollout={
                "response": {"output": []},
                # The row's generic top-level metric names are not forwarded; another server may use them itself.
                "service_errors": errors,
                "tool_calls": 1,
                "provenance": {"backend": "scale_live"},
                "mcp_atlas_environment": {
                    "service_errors": errors,
                    "tool_calls": 1,
                    "provenance": {"backend": "scale_live"},
                },
                "reward": 0.0,
                "coverage": 0.0,
                "mask_sample": True,
                NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS,
            },
        )

        assert build_reverification_payload(input_row=pair.input, saved_row=pair.rollout) == {
            "verifier_metadata": {"task_id": "a", "claims": ["A claim"]},
            "response": {"output": []},
            "mcp_atlas_environment": {
                "service_errors": errors,
                "tool_calls": 1,
                "provenance": {"backend": "scale_live"},
            },
        }

    @pytest.mark.parametrize("forward", [None, False, True])
    def test_saved_agent_evidence_requires_explicit_opt_in(self, forward):
        evidence = {"schema_version": "2.0", "source": "opencode", "records": []}
        trajectory = {"turns": [], "invocations": []}
        pair = InputRolloutPair(
            input={"responses_create_params": {"input": []}},
            rollout={
                "response": {"output": []},
                "ng_trajectory": trajectory,
                "ng_agent_observations": evidence,
                "opencode_tool_reward": {"auxiliary_reward": 0.1},
            },
        )
        options = {} if forward is None else {"forward_agent_evidence": forward}
        payload = _build_verify_payload(pair, **options)
        if forward:
            assert payload["ng_trajectory"] == trajectory
            assert payload["ng_agent_observations"] == evidence
        else:
            assert "ng_trajectory" not in payload
            assert "ng_agent_observations" not in payload
        assert pair.rollout["ng_trajectory"] == trajectory
        assert pair.rollout["ng_agent_observations"] == evidence
        assert "opencode_tool_reward" not in payload

    def test_keeps_the_environment_server_that_ran_the_rollout(self) -> None:
        """A flat materialized row names no Environment Server; the re-verified row keeps the one the run stamped."""
        pair = InputRolloutPair(
            input={"task": "q1", AGENT_REF_KEY_NAME: {"name": "agent_a"}},
            rollout={
                "response": {"output": "x"},
                "_ng_environment_server": "env_a",
                "_ng_result_type": "legacy_agent",
                NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS,
            },
        )

        result = _build_verify_payload(pair)

        assert (result["_ng_environment_server"], result["_ng_result_type"]) == ("env_a", "legacy_agent")
        assert NG_FAILURE_CLASS_KEY not in result

    def test_merges_input_row_with_response(self) -> None:
        pair = InputRolloutPair(
            input={"task": "q1", "verifier_metadata": {"answer": 42}},
            rollout={"response": {"output": "hello"}, "reward": 1.0},
        )

        result = _build_verify_payload(pair)

        assert result == {"task": "q1", "verifier_metadata": {"answer": 42}, "response": {"output": "hello"}}

    def test_materialized_task_rebuilds_the_verify_body_from_its_task_input(self) -> None:
        pair = InputRolloutPair(
            input={
                "task_id": {"taskset": "swe_pro", "task_id": "a"},
                "task_input": {"responses_create_params": {"input": "q1"}, "task_data": {"instance_id": "a"}},
                "_ng_task_index": 0,
                "_ng_environment_server": "environment",
            },
            rollout={"response": {"output": "hello"}, "reward": 1.0},
        )

        result = _build_verify_payload(pair)

        assert result == {
            "_ng_task_index": 0,
            "_ng_environment_server": "environment",
            "instance_id": "a",
            "responses_create_params": {"input": "q1"},
            "response": {"output": "hello"},
        }

    @pytest.mark.parametrize("task_data", [None, []])
    def test_materialized_task_data_must_be_an_object(self, task_data) -> None:
        pair = InputRolloutPair(
            input={"task_input": {"responses_create_params": {"input": "q1"}, "task_data": task_data}},
            rollout={"response": {"output": "saved answer"}},
        )
        before = json.dumps({"input": pair.input, "rollout": pair.rollout}, sort_keys=True)

        with pytest.raises(ConfigError, match="task_input.task_data must be an object"):
            _build_verify_payload(pair)

        assert json.dumps({"input": pair.input, "rollout": pair.rollout}, sort_keys=True) == before

    @pytest.mark.parametrize("coordinates", [{}, {"_ng_group_id": "collected", "_ng_group_attempt": 3}])
    def test_only_materialized_row_supplies_verifier_group(self, coordinates) -> None:
        pair = InputRolloutPair(
            input={
                **coordinates,
                "task_input": {
                    "_ng_group_id": "authored",
                    "task_data": {"_ng_group_id": "nested", "_ng_group_attempt": 9, "answer": 42},
                },
            },
            rollout={"response": {}},
        )
        assert _build_verify_payload(pair) == {**coordinates, "answer": 42, "response": {}}
        assert pair.input["task_input"]["task_data"]["_ng_group_id"] == "nested"

    @pytest.mark.parametrize("outer", [{}, {"task_source": "question_bank_semantic"}])
    @pytest.mark.parametrize(
        "nested", [{"task_source": "question_bank_math"}, {"task_data": {"task_source": "question_bank_math"}}]
    )
    def test_nested_task_source_cannot_redirect_replay(self, outer, nested) -> None:
        semantic = "question_bank_semantic"
        config = {
            "question_bank_math": {"resources_servers": {}},
            semantic: {"resources_servers": {}},
            "env": {"environment_servers": {"single_agent_turn_legacy": {"resources_server": {"name": semantic}}}},
        }
        payload = build_reverification_payload(
            input_row={**outer, "task_input": nested},
            saved_row={"response": {}, "mask_sample": True, "_ng_environment_server": "env"},
        )
        assert _rs_for_row(payload, {}, config) == semantic
        assert payload.get("task_source") == outer.get("task_source")

    def test_generic_task_input_preserves_verifier_fields(self) -> None:
        fields = {"responses_create_params": {"input": "q1"}, "instance_id": "a", "verifier_metadata": {"answer": 42}}
        pair = InputRolloutPair(
            input={"task_id": {"taskset": "t", "task_id": "a"}, "task_input": fields, "_ng_task_index": 0},
            rollout={"response": {"output": "hello"}},
        )
        assert _build_verify_payload(pair) == {"_ng_task_index": 0, **fields, "response": {"output": "hello"}}

    def test_mixed_input_preserves_fields_and_rejects_conflicts(self) -> None:
        pair = InputRolloutPair(
            input={"task_input": {"task_data": {"answer": 42}, "instance_id": "a"}},
            rollout={"response": {}},
        )
        assert _build_verify_payload(pair) == {"answer": 42, "instance_id": "a", "response": {}}
        pair.input["task_input"]["answer"] = 43
        with pytest.raises(ConfigError, match="conflicting task field 'answer'"):
            _build_verify_payload(pair)

    def test_rows_stamped_with_an_environment_server_route_to_its_resources_server(self) -> None:
        config = {
            "environment": {
                "environment_servers": {
                    "single_agent_turn": {
                        "agent_server": {"type": "responses_api_agents", "name": "hermes"},
                        "resources_server": {"type": "resources_servers", "name": "swe"},
                    }
                }
            },
        }

        assert _rs_for_row({"_ng_environment_server": "environment"}, {}, config) == "swe"

    def test_rollout_without_a_response_names_its_result_type(self) -> None:
        pair = InputRolloutPair(
            input={"task": "q1"},
            rollout={"_ng_task_index": 3, "_ng_rollout_index": 1, "_ng_result_type": "user_simulation", "reward": 1.0},
        )

        with pytest.raises(ConfigError, match="result type 'user_simulation' has no `response`"):
            _build_verify_payload(pair)

    def test_response_key_overwrites_any_existing_response_in_input(self) -> None:
        pair = InputRolloutPair(
            input={"response": {"output": "stale"}, "task": "q1"},
            rollout={"response": {"output": "fresh"}},
        )

        result = _build_verify_payload(pair)

        assert result["response"] == {"output": "fresh"}

    def test_does_not_mutate_input_row(self) -> None:
        pair = InputRolloutPair(input={"task": "q1"}, rollout={"response": {"output": "x"}})

        _build_verify_payload(pair)

        assert "response" not in pair.input

    def test_extra_rollout_fields_are_not_included(self) -> None:
        pair = InputRolloutPair(
            input={"task": "q1"},
            rollout={"response": {"output": "x"}, "reward": 0.9, "rollout_index": 2},
        )

        result = _build_verify_payload(pair)

        assert set(result.keys()) == {"task", "response"}

    @pytest.mark.parametrize("shape", ["legacy", "flat_task_input", "canonical_task_input"])
    def test_preserves_file_and_reference_context_required_by_verifier(self, shape: str) -> None:
        fields = {"task": "q1", "deliverables_dir": "/stale"}
        input_row = fields
        if shape != "legacy":
            input_row = {
                "task_id": {"taskset": "t", "task_id": "a"},
                "task_input": {"task_data": fields} if shape == "canonical_task_input" else fields,
            }
        pair = InputRolloutPair(
            input=input_row,
            rollout={
                "response": {"output": "x"},
                "deliverables_dir": "/artifacts/task-1/repeat_0",
                "reference_ids": ["ref-b"],
                "reward": 0.0,
                NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS,
            },
        )

        result = _build_verify_payload(pair)

        assert result["deliverables_dir"] == "/artifacts/task-1/repeat_0"
        assert result["reference_ids"] == ["ref-b"]
        assert result["task"] == "q1"
        assert "reward" not in result and NG_FAILURE_CLASS_KEY not in result

    def test_preserves_a_saved_source_and_its_binding(self) -> None:
        """A verifier that grades a saved source again gets the source, its SHA256 and its binding."""
        saved = {"source_artifact": "<svg/>", "source_sha256": "a" * 64, "source_binding_sha256": "b" * 64}
        pair = InputRolloutPair(
            input={"task": "q1"},
            rollout={
                "response": {"output": "x"},
                "reward": 0.0,
                NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS,
                **saved,
            },
        )

        result = _build_verify_payload(pair)

        assert result == {"task": "q1", "response": {"output": "x"}, **saved}


# ---------------------------------------------------------------------------
# Judge-failure recovery helpers (--judge-failed-only)
# ---------------------------------------------------------------------------


class TestIsJudgeFailure:
    def test_true_only_for_judge_failed_class(self) -> None:
        assert _is_judge_failure({NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS}) is True

    def test_preserved_producer_judge_class_is_recoverable(self) -> None:
        row = {NG_FAILURE_CLASS_KEY: "judge_timeout", "_ng_failure_legacy_class": "judge_failed"}
        assert _is_judge_failure(row)
        assert _recovery_rollout_predicate()({**row, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0})

    def test_false_for_other_failure_classes(self) -> None:
        assert _is_judge_failure({NG_FAILURE_CLASS_KEY: "timeout_exceeded"}) is False

    def test_false_when_no_failure_class(self) -> None:
        assert _is_judge_failure({}) is False

    def test_legacy_judge_failed_boolean_is_not_honored(self) -> None:
        """v2 marks judge failures only via _ng_failure_class; the older boolean is ignored."""
        assert _is_judge_failure({"_ng_failure_judge_failed": True}) is False


class TestRecoveryRolloutPredicate:
    def _row(self, task: int, rollout: int = 0, failure_class: str | None = JUDGE_FAILED_FAILURE_CLASS) -> dict:
        row = {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout}
        if failure_class is not None:
            row[NG_FAILURE_CLASS_KEY] = failure_class
        return row

    def test_dedups_repeated_keys_yielding_first_only(self) -> None:
        predicate = _recovery_rollout_predicate()
        assert predicate(self._row(0)) is True
        assert predicate(self._row(0)) is False  # same (task, rollout) seen again

    def test_drops_non_judge_rows(self) -> None:
        predicate = _recovery_rollout_predicate()
        assert predicate(self._row(0, failure_class="timeout_exceeded")) is False
        assert predicate(self._row(1)) is True

    def test_dropped_non_judge_row_does_not_pollute_seen(self) -> None:
        """A row filtered out by the judge filter must not consume its key from the dedup set."""
        predicate = _recovery_rollout_predicate()
        # first: same key but non-judge → dropped, key must remain available
        assert predicate(self._row(0, failure_class="timeout_exceeded")) is False
        # later a judge failure for the same key arrives → must be kept
        assert predicate(self._row(0)) is True

    def test_skips_judge_failures_whose_key_is_already_in_the_output(self) -> None:
        """A judge-failure key already present in the output (a seeded success or an already-recovered
        row) is skipped — no re-verify/duplicate — without any resume/cache machinery."""
        predicate = _recovery_rollout_predicate(skip_keys={(0, 0), (2, 0)})
        assert predicate(self._row(0)) is False  # already present in output
        assert predicate(self._row(1)) is True  # genuinely still to recover
        assert predicate(self._row(2)) is False  # already present in output


class TestSeedOutputWithSuccesses:
    def test_copies_all_rows_verbatim_and_returns_their_keys(self, tmp_path: Path) -> None:
        src = tmp_path / "successes.jsonl"
        rows = [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reward": float(i)} for i in range(3)]
        src.write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n")
        out = tmp_path / "output.jsonl"

        keys = _seed_output_with_successes(src, out)

        assert keys == {(0, 0), (1, 0), (2, 0)}
        seeded = [orjson.loads(line) for line in out.read_bytes().splitlines() if line.strip()]
        assert seeded == rows

    @pytest.mark.parametrize("seeds", [True, False], ids=["seeds a row", "seeds nothing"])
    def test_drops_the_shard_list_only_when_it_seeds(self, tmp_path: Path, seeds: bool) -> None:
        """Seeded rows are not the merged ones an aggregation listed shards for; with none seeded, they still are."""
        out = tmp_path / "output.jsonl"
        out.write_bytes(orjson.dumps({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}) + b"\n")
        src = tmp_path / "successes.jsonl"
        tasks = (0, 1) if seeds else (0,)
        src.write_bytes(
            b"".join(orjson.dumps({TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: 0}) + b"\n" for t in tasks)
        )
        aggregation_sources_path_for(out).write_text("{}")

        _seed_output_with_successes(src, out)

        assert aggregation_sources_path_for(out).exists() is not seeds

    def test_empty_source_creates_empty_output_and_returns_empty_set(self, tmp_path: Path) -> None:
        src = tmp_path / "successes.jsonl"
        src.write_bytes(b"")
        out = tmp_path / "output.jsonl"

        keys = _seed_output_with_successes(src, out)

        assert keys == set()
        assert out.exists()
        assert out.read_bytes() == b""

    def test_normalizes_missing_trailing_newline_and_skips_blanks(self, tmp_path: Path) -> None:
        src = tmp_path / "successes.jsonl"
        # two keyless rows (no task/rollout index), second without a trailing newline, plus a blank line
        src.write_bytes(orjson.dumps({"a": 1}) + b"\n\n" + orjson.dumps({"a": 2}))
        out = tmp_path / "output.jsonl"

        keys = _seed_output_with_successes(src, out)

        assert keys == set()  # keyless rows contribute no dedup keys
        lines = out.read_bytes().splitlines()
        assert [orjson.loads(line) for line in lines] == [{"a": 1}, {"a": 2}]  # still written

    def test_returns_all_output_keys_incl_prior_rows_and_does_not_duplicate(self, tmp_path: Path) -> None:
        """The returned set is every key present in the output afterward — including a row already in the
        output that is NOT in the successes source (e.g. a prior-recovered row) — and nothing is duplicated."""
        row = lambda t: {TASK_INDEX_KEY_NAME: t, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}
        src = tmp_path / "successes.jsonl"
        src.write_bytes(b"\n".join(orjson.dumps(row(t)) for t in (1, 2)) + b"\n")  # successes = tasks 1, 2
        out = tmp_path / "output.jsonl"
        out.write_bytes(orjson.dumps(row(0)) + b"\n")  # task 0 already in output, NOT in the source

        keys = _seed_output_with_successes(src, out)

        assert keys == {(0, 0), (1, 0), (2, 0)}  # union of pre-existing (0) + seeded successes (1, 2)
        seeded = [orjson.loads(line) for line in out.read_bytes().splitlines() if line.strip()]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in seeded) == [0, 1, 2]  # no duplicate of task 0

    @pytest.mark.parametrize("managed", [False, True], ids=["rows file", "managed run"])
    def test_a_seeded_row_restores_the_media_it_keeps_beside_its_source(self, tmp_path: Path, managed: bool) -> None:
        """A recovery's output is in another directory than its source. A row that keeps its media beside the source
        (``row_media: reference`` without a capture dir) names it relative to the source's directory, so the seeded
        copy must still restore; the source stays as it was."""
        from unittest.mock import Mock

        from nemo_gym.rollouts.rollout_recovery import RunManifest
        from nemo_gym.rollouts.rollout_store import RolloutStore
        from nemo_gym.trajectory.row_media import (
            reference_row_media,
            restore_row_media,
            rollouts_media_location,
            row_media_dirs,
        )

        def outcome(task: int) -> dict:
            image = {"type": "input_image", "image_url": "data:image/png;base64," + "QUJD"[task] * 4000}
            return {"reward": 1.0, "ng_trajectory": {"tool_calls": [{"output": [image]}]}}

        source = tmp_path / "run" / "rollouts.jsonl"
        source.parent.mkdir()
        rows = [{TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0} for task in range(2)]
        inline = []
        if managed:
            (source.parent / "input.jsonl").write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
            prepare = Mock(
                side_effect=lambda: (
                    rows,
                    RunManifest.create(
                        source.parent / "input.jsonl", rows, {}, {"agent": {"responses_api_agents": {}}}
                    ),
                )
            )
            with RolloutStore.start_or_resume(source, prepare, resume=False) as store:
                for row in store.pending():
                    store.record_dispatch(row)
                    row = row | outcome(row[TASK_INDEX_KEY_NAME])
                    inline.append(_project_reverification_row(deepcopy(row)))
                    reference_row_media(row, rollouts_media_location(source, f"{row[TASK_INDEX_KEY_NAME]}-0"))
                    store.record_outcome(row)
        else:
            lines = []
            for row in rows:
                row = row | outcome(row[TASK_INDEX_KEY_NAME])
                inline.append(deepcopy(row))
                reference_row_media(row, rollouts_media_location(source, f"{row[TASK_INDEX_KEY_NAME]}-0"))
                lines.append(orjson.dumps(row) + b"\n")
            source.write_bytes(b"".join(lines))
        saved = source.read_bytes()
        out = source.parent / "reverification" / "pass" / "rollouts.jsonl"
        out.parent.mkdir(parents=True)

        assert _seed_output_with_successes(source, out) == {(0, 0), (1, 0)}

        assert source.read_bytes() == saved
        capture_dirs, rollouts_dir = row_media_dirs(out)
        seeded = [orjson.loads(line) for line in out.read_bytes().splitlines()]
        restored = [restore_row_media(row, capture_dirs=capture_dirs, rollouts_dir=rollouts_dir) for row in seeded]
        assert restored == inline

    def test_a_blob_that_cannot_be_hard_linked_is_copied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another file system, or one without hard links: the seeded row's blob is written as a copy instead."""
        import errno

        from nemo_gym.trajectory.row_media import reference_row_media, restore_row_media, rollouts_media_location

        def cross_device(source, target):
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        monkeypatch.setattr("nemo_gym.trajectory.row_media.os.link", cross_device)
        image = {"type": "input_image", "image_url": "data:image/png;base64," + "QUFB" * 4000}
        inline = {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "ng_trajectory": {"tool_calls": [{"output": [image]}]},
        }
        row = deepcopy(inline)
        source = tmp_path / "run" / "rollouts.jsonl"
        source.parent.mkdir()
        reference_row_media(row, rollouts_media_location(source, "0-0"))
        source.write_bytes(orjson.dumps(row) + b"\n")
        out = tmp_path / "recovered" / "rollouts.jsonl"
        out.parent.mkdir()

        _seed_output_with_successes(source, out)

        [blob] = (out.parent / "rollouts_blobs" / "0-0").iterdir()
        assert blob.stat().st_nlink == 1 and blob.read_text() == image["image_url"]
        assert restore_row_media(orjson.loads(out.read_bytes()), rollouts_dir=out.parent) == inline


# ---------------------------------------------------------------------------
# Cache / resume-from-cache helpers
# ---------------------------------------------------------------------------


class TestParseOutputLineKey:
    def test_extracts_task_and_rollout_index(self) -> None:
        line = orjson.dumps({TASK_INDEX_KEY_NAME: 3, ROLLOUT_INDEX_KEY_NAME: 7, "reward": 1.0})
        assert _parse_output_line_key(line) == (3, 7)

    def test_tolerates_trailing_newline(self) -> None:
        line = orjson.dumps({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 2}) + b"\n"
        assert _parse_output_line_key(line) == (1, 2)

    def test_missing_indices_return_none(self) -> None:
        line = orjson.dumps({"reward": 1.0})
        assert _parse_output_line_key(line) is None


class TestLoadCacheKeysByStatus:
    def _paths(self, tmp_path: Path) -> OutputPaths:
        return OutputPaths(output=tmp_path / "out.jsonl", failures=tmp_path / "out_failures.jsonl")

    def _write(self, path: Path, rows: list[dict]) -> None:
        path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))

    def test_no_cache_files_returns_empty_and_prints_skip(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        cache = _load_cache_keys_by_status(self._paths(tmp_path))
        assert cache.successful_keys == set()
        assert cache.terminal_keys == set()
        assert cache.maxed_out_keys == set()
        assert "Skipping resume_from_cache" in capsys.readouterr().out

    def test_successful_keys_read_from_main_output_file(self, tmp_path: Path) -> None:
        paths = self._paths(tmp_path)
        self._write(
            paths.output,
            [
                {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0},
                {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 2, "reward": 0.0},
            ],
        )
        cache = _load_cache_keys_by_status(paths)
        assert cache.successful_keys == {(0, 0), (1, 2)}

    def test_terminal_keys_flagged_from_failures_sidecar(self, tmp_path: Path) -> None:
        paths = self._paths(tmp_path)
        self._write(
            paths.failures,
            [
                {TASK_INDEX_KEY_NAME: 5, ROLLOUT_INDEX_KEY_NAME: 0, NG_TERMINAL_KEY: True},
                {TASK_INDEX_KEY_NAME: 6, ROLLOUT_INDEX_KEY_NAME: 0},  # non-terminal attempt
            ],
        )
        cache = _load_cache_keys_by_status(paths)
        assert cache.terminal_keys == {(5, 0)}

    def test_legacy_terminal_timeout_is_retryable(self, tmp_path: Path) -> None:
        paths = self._paths(tmp_path)
        self._write(
            paths.failures,
            [
                {
                    TASK_INDEX_KEY_NAME: 5,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "timeout_exceeded",
                    NG_TERMINAL_KEY: True,
                },
                {
                    TASK_INDEX_KEY_NAME: 6,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "skipped",
                    NG_TERMINAL_KEY: True,
                },
            ],
        )

        cache = _load_cache_keys_by_status(paths, retry_terminal_timeouts=True)

        assert cache.terminal_keys == {(6, 0)}

    def test_terminal_timeout_stays_terminal_by_default(self, tmp_path: Path) -> None:
        paths = self._paths(tmp_path)
        self._write(
            paths.failures,
            [
                {
                    TASK_INDEX_KEY_NAME: 5,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "timeout_exceeded",
                    NG_TERMINAL_KEY: True,
                },
                {TASK_INDEX_KEY_NAME: 6, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "skipped"},
            ],
        )

        cache = _load_cache_keys_by_status(paths)

        assert cache.terminal_keys == {(5, 0)}

    def test_maxed_out_keys_when_attempts_reach_configured_max(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._get_max_rollout_attempts", lambda: 2)
        paths = self._paths(tmp_path)
        self._write(
            paths.failures,
            [
                {TASK_INDEX_KEY_NAME: 7, ROLLOUT_INDEX_KEY_NAME: 0},  # attempt 1
                {TASK_INDEX_KEY_NAME: 7, ROLLOUT_INDEX_KEY_NAME: 0},  # attempt 2 -> maxed out
                {TASK_INDEX_KEY_NAME: 8, ROLLOUT_INDEX_KEY_NAME: 0},  # attempt 1 -> not maxed out
            ],
        )
        cache = _load_cache_keys_by_status(paths)
        assert cache.maxed_out_keys == {(7, 0)}
        assert (8, 0) not in cache.maxed_out_keys

    def test_failure_rows_without_indices_or_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        paths = self._paths(tmp_path)
        paths.failures.write_bytes(
            orjson.dumps({TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, NG_TERMINAL_KEY: True})
            + b"\n"
            + orjson.dumps({"reward": 0.0})  # no indices -> skipped
            + b"\n"
            + b"\n"  # blank line -> skipped
        )
        cache = _load_cache_keys_by_status(paths)
        assert cache.terminal_keys == {(1, 0)}

    def test_only_failures_file_present_still_loads_sidecar(self, tmp_path: Path) -> None:
        """Output file absent but failures present: successes empty, terminal keys still read."""
        paths = self._paths(tmp_path)
        self._write(paths.failures, [{TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 3, NG_TERMINAL_KEY: True}])
        cache = _load_cache_keys_by_status(paths)
        assert cache.successful_keys == set()
        assert cache.terminal_keys == {(2, 3)}


class TestDropCacheFromPayloads:
    def _payload(self, task: int, rollout: int = 0) -> dict:
        return {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout, "data": f"{task}-{rollout}"}

    def test_drops_successful_terminal_and_maxed_out_keeps_the_rest(self) -> None:
        payloads = [self._payload(t) for t in range(5)]  # keys (0,0)..(4,0)
        cache = CacheKeysByStatus(
            successful_keys={(0, 0)},
            terminal_keys={(1, 0)},
            maxed_out_keys={(2, 0)},
        )
        remaining = list(_drop_cache_from_payloads(payloads, cache))
        assert [p[TASK_INDEX_KEY_NAME] for p in remaining] == [3, 4]

    def test_empty_cache_keeps_every_payload(self) -> None:
        payloads = [self._payload(0), self._payload(1)]
        cache = CacheKeysByStatus(successful_keys=set(), terminal_keys=set(), maxed_out_keys=set())
        assert list(_drop_cache_from_payloads(payloads, cache)) == payloads

    def test_drops_at_rollout_index_granularity_within_a_single_task(self) -> None:
        """The cache key is the full (task, rollout) tuple: caching (0,0) must NOT drop (0,1)."""
        payloads = [self._payload(0, 0), self._payload(0, 1), self._payload(0, 2)]
        cache = CacheKeysByStatus(successful_keys={(0, 0)}, terminal_keys=set(), maxed_out_keys=set())
        remaining = list(_drop_cache_from_payloads(payloads, cache))
        assert [p[ROLLOUT_INDEX_KEY_NAME] for p in remaining] == [1, 2]


class TestSummarizeCacheUsage:
    def test_prints_the_expected_counts(self, capsys: pytest.CaptureFixture) -> None:
        cache = CacheKeysByStatus(
            successful_keys={(0, 0)},
            terminal_keys={(1, 0)},
            maxed_out_keys={(2, 0)},
        )
        summarize_cache_usage(cache, all_payloads=[{}] * 10, filtered_payloads=[{}] * 7)
        out = capsys.readouterr().out
        assert "10 total rows to be re-verified" in out
        assert "1 rows already done" in out
        assert "7 rows that still need to be run" in out


class TestPreparePayloads:
    """Tests for _prepare_payloads (the paths are already resolved by run_from_config)."""

    def _paths(self, tmp_path: Path) -> OutputPaths:
        return OutputPaths(output=tmp_path / "out.jsonl", failures=tmp_path / "out_failures.jsonl")

    def _pair(self, task: int, rollout: int = 0) -> InputRolloutPair:
        return InputRolloutPair(
            input={TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout, "q": task},
            rollout={"response": {"out": task}},
        )

    def _patch_yield(self, monkeypatch: pytest.MonkeyPatch, pairs: list, capture: dict | None = None) -> None:
        def fake_yield(inputs_path, rollouts_path, limit=None, rollout_predicate=None):
            if capture is not None:
                capture["inputs_path"] = inputs_path
                capture["rollouts_path"] = rollouts_path
                capture["limit"] = limit
                capture["rollout_predicate"] = rollout_predicate
            return iter(pairs)

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._yield_inputs_and_rollouts_paired", fake_yield)

    def test_returns_one_payload_per_pair_when_not_resuming(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch_yield(monkeypatch, [self._pair(0), self._pair(1), self._pair(2)])

        payloads = _prepare_payloads(
            tmp_path / "in.jsonl", tmp_path / "r.jsonl", self._paths(tmp_path), resume_from_cache=False
        )

        assert [p[TASK_INDEX_KEY_NAME] for p in payloads] == [0, 1, 2]
        assert all(p["response"] == {"out": p[TASK_INDEX_KEY_NAME]} for p in payloads)

    def test_limit_is_forwarded_to_yield_pairs(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        capture: dict = {}
        self._patch_yield(monkeypatch, [], capture)

        _prepare_payloads(
            tmp_path / "in.jsonl", tmp_path / "r.jsonl", self._paths(tmp_path), resume_from_cache=False, limit=7
        )

        assert capture["limit"] == 7

    def test_paths_are_passed_through_without_being_swapped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        capture: dict = {}
        self._patch_yield(monkeypatch, [], capture)

        _prepare_payloads(
            tmp_path / "materialized.jsonl",
            tmp_path / "rollouts.jsonl",
            self._paths(tmp_path),
            resume_from_cache=False,
        )

        assert capture["inputs_path"] == tmp_path / "materialized.jsonl"
        assert capture["rollouts_path"] == tmp_path / "rollouts.jsonl"

    def test_passes_full_pair_to_build_verify_payload(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        pair = self._pair(0)
        self._patch_yield(monkeypatch, [pair])
        build_calls: list = []
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_verify_payload",
            lambda p, *, forward_agent_evidence, media_dirs: (
                build_calls.append((p, forward_agent_evidence, media_dirs))
                or {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
            ),
        )

        _prepare_payloads(tmp_path / "in.jsonl", tmp_path / "r.jsonl", self._paths(tmp_path), resume_from_cache=False)

        assert len(build_calls) == 1
        assert build_calls[0][0] is pair
        assert build_calls[0][1] is False
        assert build_calls[0][2] is None  # nothing is forwarded, so no row media is read

    def test_resume_from_cache_drops_already_completed_keys(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """With an existing output file marking (0,0) done, resuming re-verifies only the missing keys."""
        paths = self._paths(tmp_path)
        paths.output.write_bytes(orjson.dumps({TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}) + b"\n")
        self._patch_yield(monkeypatch, [self._pair(0), self._pair(1)])

        payloads = _prepare_payloads(tmp_path / "in.jsonl", tmp_path / "r.jsonl", paths, resume_from_cache=True)

        assert [p[TASK_INDEX_KEY_NAME] for p in payloads] == [1]

    def test_resume_from_cache_with_no_cache_files_keeps_all(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch_yield(monkeypatch, [self._pair(0), self._pair(1)])

        payloads = _prepare_payloads(
            tmp_path / "in.jsonl", tmp_path / "r.jsonl", self._paths(tmp_path), resume_from_cache=True
        )

        assert [p[TASK_INDEX_KEY_NAME] for p in payloads] == [0, 1]

    def test_rollout_predicate_is_forwarded_to_yield_pairs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        capture: dict = {}
        self._patch_yield(monkeypatch, [], capture)
        predicate = lambda _row: True  # noqa: E731

        _prepare_payloads(
            tmp_path / "in.jsonl",
            tmp_path / "r.jsonl",
            self._paths(tmp_path),
            resume_from_cache=False,
            rollout_predicate=predicate,
        )

        assert capture["rollout_predicate"] is predicate

    def test_rollout_predicate_defaults_to_none(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        capture: dict = {}
        self._patch_yield(monkeypatch, [], capture)

        _prepare_payloads(tmp_path / "in.jsonl", tmp_path / "r.jsonl", self._paths(tmp_path), resume_from_cache=False)

        assert capture["rollout_predicate"] is None


class TestPrepareAtifPayloads:
    def _paths(self, tmp_path: Path) -> OutputPaths:
        return OutputPaths(output=tmp_path / "out.jsonl", failures=tmp_path / "out_failures.jsonl")

    def _write_inputs_and_manifest(self, tmp_path: Path) -> tuple[Path, Path]:
        fixture = Path(__file__).parent.parent / "trajectory" / "fixtures" / "relay_atif_v1_7_tool_trajectory.json"
        trajectory = tmp_path / "trajectory.json"
        trajectory.write_bytes(fixture.read_bytes())
        materialized = tmp_path / "materialized.jsonl"
        materialized.write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 7,
                    ROLLOUT_INDEX_KEY_NAME: 2,
                    AGENT_REF_KEY_NAME: {"name": "fixture-agent"},
                    "responses_create_params": {
                        "input": [{"role": "user", "content": "What is the weather in Raleigh?"}],
                        "tools": [],
                    },
                }
            )
            + b"\n"
        )
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_bytes(
            orjson.dumps(
                {
                    "trajectory_path": trajectory.name,
                    TASK_INDEX_KEY_NAME: 7,
                    ROLLOUT_INDEX_KEY_NAME: 2,
                }
            )
            + b"\n"
        )
        return materialized, manifest

    def test_builds_payload_and_declared_path_provenance(self, tmp_path: Path) -> None:
        materialized, manifest = self._write_inputs_and_manifest(tmp_path)

        payloads = _prepare_atif_payloads(
            materialized,
            manifest,
        )

        assert len(payloads) == 1
        payload = payloads[0]
        assert payload[TASK_INDEX_KEY_NAME] == 7
        assert payload[ROLLOUT_INDEX_KEY_NAME] == 2
        assert [item["type"] for item in payload["response"]["output"]] == [
            "function_call",
            "function_call_output",
            "message",
        ]
        assert payload[ATIF_PROVENANCE_KEY] == {
            "trajectory_id": "gym-atif-spike-session",
            "session_id": "gym-atif-spike-session",
            "source_sha256": _TOOL_TRAJECTORY_SHA256,
            "schema_version": "ATIF-v1.7",
            "projection_status": "complete",
        }

    def test_rejects_non_object_materialized_rows(self, tmp_path: Path) -> None:
        _, manifest = self._write_inputs_and_manifest(tmp_path)
        materialized = tmp_path / "materialized-invalid.jsonl"
        materialized.write_text("[]\n")

        with pytest.raises(AtifProjectionError, match="is not an object"):
            _prepare_atif_payloads(
                materialized,
                manifest,
            )

    def test_reports_an_unreadable_materialized_input(self, tmp_path: Path) -> None:
        _, manifest = self._write_inputs_and_manifest(tmp_path)
        missing_materialized = tmp_path / "missing-materialized.jsonl"

        with pytest.raises(AtifProjectionError, match="could not read materialized inputs"):
            _prepare_atif_payloads(missing_materialized, manifest)

    def test_limit_is_applied_before_projecting_and_blank_input_lines_are_ignored(self, tmp_path: Path) -> None:
        materialized, manifest = self._write_inputs_and_manifest(tmp_path)
        materialized.write_bytes(b"\n" + materialized.read_bytes() + b"\n")
        manifest.write_bytes(
            manifest.read_bytes()
            + orjson.dumps(
                {
                    "trajectory_path": "excluded-missing-trajectory.json",
                    TASK_INDEX_KEY_NAME: 999,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                }
            )
            + b"\n"
        )

        with pytest.warns(UserWarning, match="2 of 2 entries without expected_sha256"):
            payloads = _prepare_atif_payloads(materialized, manifest, limit=1)

        assert [(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in payloads] == [(7, 2)]

    def test_materialized_input_preserves_arbitrary_size_json_integers(self, tmp_path: Path) -> None:
        materialized, manifest = self._write_inputs_and_manifest(tmp_path)
        row = json.loads(materialized.read_text())
        value = 10**100 + 123
        row["verifier_metadata"] = {"large_integer": value}
        materialized.write_text(json.dumps(row) + "\n", encoding="utf-8")

        payload = _prepare_atif_payloads(materialized, manifest)[0]

        assert payload["verifier_metadata"]["large_integer"] == value
        assert isinstance(payload["verifier_metadata"]["large_integer"], int)

    @pytest.mark.parametrize(
        "invalid_member",
        [
            '"duplicate":1,"duplicate":2',
            '"nonfinite":NaN',
            '"overflow":1e400',
        ],
    )
    def test_materialized_input_rejects_ambiguous_or_nonstandard_json(
        self, tmp_path: Path, invalid_member: str
    ) -> None:
        materialized, manifest = self._write_inputs_and_manifest(tmp_path)
        materialized.write_text("{" + invalid_member + "}\n", encoding="utf-8")

        with pytest.raises(AtifProjectionError, match="invalid materialized input row 1"):
            _prepare_atif_payloads(materialized, manifest)


class TestRunVerificationPayloads:
    """Tests for _run_verification_payloads: routing, success/error paths, and semaphore enforcement."""

    def _make_row(self, agent_name: str, task_idx: int = 0) -> dict:
        return {AGENT_REF_KEY_NAME: {"name": agent_name}, TASK_INDEX_KEY_NAME: task_idx, ROLLOUT_INDEX_KEY_NAME: 0}

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_client: MagicMock,
        agent_to_rs: dict,
        raise_for_status_side_effect=None,
        response_json: dict | None = None,
    ) -> None:
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping", lambda _: agent_to_rs
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.raise_for_status",
            AsyncMock(side_effect=raise_for_status_side_effect),
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(return_value=response_json or {}),
        )

    async def _collect(self, futures) -> list:
        results = []
        for fut in futures:
            results.append(await fut)
        return results

    @staticmethod
    def _post_answering_after(seconds: float):
        async def post(*args, **kwargs) -> MagicMock:
            await asyncio.sleep(seconds)
            return MagicMock(headers={})

        return post

    @pytest.mark.parametrize("stamp", [None, "recorded", "other"])
    async def test_saved_rows_select_the_verifier_pairing(self, monkeypatch, stamp):
        def pairing(agent):
            return {
                "environment_servers": {
                    "single_agent_turn": {
                        "resources_server": {"name": "rs"},
                        "verifier_sandbox": {"provider": "sandbox"},
                        "agent_server": {"name": agent},
                    }
                }
            }

        client = MagicMock(global_config_dict={"recorded": pairing("agent"), "other": pairing("another")})
        client.post = AsyncMock(return_value=MagicMock(headers={}))
        self._patch(monkeypatch, client, {"agent": "rs"})
        row = self._make_row("agent") | {"ng_sandbox_access": {"stale": True}}
        if stamp:
            row["_ng_environment_server"] = stamp
        await self._collect(_run_verification_payloads([row]))
        options = client.post.await_args.kwargs
        assert (options["server_name"], options["url_path"]) == (stamp or "recorded", "/reverify")
        assert "ng_sandbox_access" not in options["json"]
        assert options["_resend_after_disconnect"] is False

    async def test_old_rows_refuse_an_ambiguous_sandbox_pairing(self, monkeypatch):
        config = {
            "environment_servers": {
                "single_agent_turn": {
                    "resources_server": {"name": "rs"},
                    "agent_server": {"name": "agent"},
                    "sandbox_config": {},
                }
            }
        }
        client = MagicMock(global_config_dict={"first": config, "second": config})
        self._patch(monkeypatch, client, {"agent": "rs"})
        with pytest.raises(ConfigError, match="Ambiguous reverify environment"):
            await self._collect(_run_verification_payloads([self._make_row("agent")]))
        client.post.assert_not_called()

    async def test_a_verify_that_outlasts_the_time_limit_fails_the_pass_without_a_resend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_client = MagicMock(global_config_dict={})
        # Answers after 3 s, so a limit that is ignored returns a result and fails the pytest.raises below.
        mock_client.post = AsyncMock(side_effect=self._post_answering_after(3))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        started = time.monotonic()
        with pytest.raises(
            TimeoutError, match=r"/verify call to resources server 'rs_a' did not finish within 0\.2 s"
        ):
            await self._collect(_run_verification_payloads([self._make_row("agent_a")], timeout_s=0.2))

        assert time.monotonic() - started < 2
        assert mock_client.post.await_count == 1

    async def test_the_time_limit_covers_reading_the_response(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers={}))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"})

        async def slow_body(_res) -> dict:
            await asyncio.sleep(3)
            return {"reward": 1.0}

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", slow_body)

        with pytest.raises(TimeoutError):
            await self._collect(_run_verification_payloads([self._make_row("agent_a")], timeout_s=0.2))

    async def test_without_a_time_limit_a_slow_verify_still_completes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(side_effect=self._post_answering_after(0.3))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(_, result)] = await self._collect(_run_verification_payloads([self._make_row("agent_a")]))

        assert result == {"reward": 1.0}

    async def test_a_verify_inside_the_time_limit_completes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(side_effect=self._post_answering_after(0.1))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(_, result)] = await self._collect(_run_verification_payloads([self._make_row("agent_a")], timeout_s=5))

        assert result == {"reward": 1.0}

    async def test_identity_stamps_stay_on_the_row_and_out_of_the_verify_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row = self._make_row("agent_a") | {
            "_ng_environment_server": "env_a",
            "_ng_result_type": "legacy_agent",
            "_ng_run_id": "source-run",
            "_ng_attempt_index": 2,
            "is_looping": None,
        }
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock())
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(returned, _)] = await self._collect(_run_verification_payloads([row]))

        sent = mock_client.post.await_args.kwargs["json"]
        assert "_ng_environment_server" not in sent and "_ng_result_type" not in sent
        assert "_ng_run_id" not in sent and "_ng_attempt_index" not in sent
        assert "is_looping" not in sent
        assert returned["is_looping"] is None
        assert returned["_ng_environment_server"] == "env_a"
        assert (returned["_ng_run_id"], returned["_ng_attempt_index"]) == ("source-run", 2)

    @pytest.mark.parametrize("context_location", ["top_level", "task_data", "both"])
    @pytest.mark.parametrize("materialized", [False, True])
    async def test_agent_context_is_omitted_from_native_verify_requests(
        self, monkeypatch: pytest.MonkeyPatch, context_location: str, materialized: bool
    ) -> None:
        context = {"agent": {"artifacts": {"media": {"path": "figs/1"}}}}
        task_input = {
            "responses_create_params": {"input": "q1"},
            "task_data": {"answer": 42},
            "verifier_metadata": {"answer": "sunny"},
        }
        expected_fields = deepcopy(task_input)
        if context_location in ("top_level", "both"):
            task_input["agent_context"] = context
        if context_location in ("task_data", "both"):
            task_input["task_data"]["agent_context"] = context
        input_row = self._make_row("agent_a") | ({"task_input": task_input} if materialized else task_input)
        original_input = deepcopy(input_row)
        response = {"output": [{"type": "message", "role": "assistant", "content": []}]}
        payload = _build_verify_payload(InputRolloutPair(input=input_row, rollout={"response": response}))
        original_payload = deepcopy(payload)
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers={}))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(returned, result)] = await self._collect(_run_verification_payloads([payload]))

        if materialized:
            expected_fields |= expected_fields.pop("task_data")
        assert mock_client.post.await_args.kwargs["json"] == (
            self._make_row("agent_a") | expected_fields | {"response": response}
        )
        assert result == {"reward": 1.0}
        assert returned == original_payload
        assert input_row == original_input

    @pytest.mark.parametrize("context_location", ["top_level", "task_data", "both"])
    async def test_agent_context_is_omitted_from_atif_verify_requests(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context_location: str
    ) -> None:
        materialized, manifest = TestPrepareAtifPayloads()._write_inputs_and_manifest(tmp_path)
        row = orjson.loads(materialized.read_bytes())
        row |= {"verifier_metadata": {"answer": "sunny"}, "task_data": {"answer": 42}}
        expected_fields = deepcopy(row)
        context = {"agent": {"values": {"tag": "figqa2"}}}
        if context_location in ("top_level", "both"):
            row["agent_context"] = context
        if context_location in ("task_data", "both"):
            row["task_data"]["agent_context"] = context
        materialized.write_bytes(orjson.dumps(row) + b"\n")
        [payload] = _prepare_atif_payloads(materialized, manifest)
        original_payload = deepcopy(payload)
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers={}))
        self._patch(monkeypatch, mock_client, {"fixture-agent": "rs"}, response_json={"reward": 1.0})

        [(returned, result)] = await self._collect(_run_verification_payloads([payload]))

        sent = mock_client.post.await_args.kwargs["json"]
        assert sent == expected_fields | {"response": original_payload["response"]}
        assert [item["type"] for item in sent["response"]["output"]] == [
            "function_call",
            "function_call_output",
            "message",
        ]
        assert result == {"reward": 1.0}
        assert returned == original_payload
        assert ATIF_PROVENANCE_KEY not in sent and ATIF_PROVENANCE_KEY in returned
        assert orjson.loads(materialized.read_bytes()) == row

    async def test_returns_row_and_response_json_for_each_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = [self._make_row("agent_a", i) for i in range(3)]
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock(headers={}))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 0.5})

        results = await self._collect(_run_verification_payloads(rows))

        assert len(results) == 3
        returned_rows = [r for r, _ in results]
        for row in rows:
            assert row in returned_rows
        for _, resp in results:
            assert resp == {"reward": 0.5}

    @staticmethod
    def _attempt(status: int) -> FailureEvent:
        return FailureEvent(
            boundary=FailureBoundary.MODEL,
            failure_kind="model_request_error",
            failure_reason=f"HTTP {status} from the model server",
            operation="model_request",
            http_status=status,
        )

    async def test_a_recovered_verify_keeps_the_failures_its_reply_forwarded(self, monkeypatch) -> None:
        # The judge answered 500, its retry succeeded: the reply forwards that attempt, with no failure_id.
        attempt = self._attempt(500)
        reply = FailureReport(events={attempt.event_id: attempt})
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers=FailureHeader.encode(reply)))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(_, result)] = await self._collect(_run_verification_payloads([self._make_row("agent_a")]))

        assert result["reward"] == 1.0
        assert list(result["_ng_failure_events"]) == [attempt.event_id]
        assert result["_ng_failure_events"][attempt.event_id]["http_status"] == 500
        # Still a success: no failure class and no failure_id.
        assert "_ng_failure_class" not in result and "_ng_failure_id" not in result

    async def test_a_failed_verify_keeps_its_failure_and_each_forwarded_attempt_once(self, monkeypatch) -> None:
        attempts = [self._attempt(503), self._attempt(503)]
        judge = FailureEvent(
            boundary=FailureBoundary.RESOURCES_SERVER,
            failure_kind="judge_failed",
            failure_reason="Judge call failed",
            operation="judge.request",
            cause_id=attempts[-1].event_id,
        )
        # judge_failsafe's body owns the judge failure and its cause; the header contains only model attempts.
        body = {
            "reward": 0.0,
            "_ng_failure_class": "judge_failed",
            "_ng_failure_id": judge.event_id,
            "_ng_failure_events": {e.event_id: e.model_dump(mode="json") for e in (judge, attempts[-1])},
        }
        reply = FailureReport(events={e.event_id: e for e in attempts})
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers=FailureHeader.encode(reply)))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json=body)

        [(_, result)] = await self._collect(_run_verification_payloads([self._make_row("agent_a")]))

        assert result["_ng_failure_class"] == "judge_failed" and result["_ng_failure_id"] == judge.event_id
        assert sorted(result["_ng_failure_events"]) == sorted(e.event_id for e in (*attempts, judge))
        assert result["_ng_failure_events"][judge.event_id] == judge.model_dump(mode="json")
        assert result["_ng_failure_events"][judge.event_id]["cause_id"] == attempts[-1].event_id

    async def test_an_omitted_reply_report_is_kept_as_omitted(self, monkeypatch) -> None:
        mock_client = MagicMock(global_config_dict={})
        mock_client.post = AsyncMock(return_value=MagicMock(headers=FailureHeader.encode(FailureReport(omitted=True))))
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={"reward": 1.0})

        [(_, result)] = await self._collect(_run_verification_payloads([self._make_row("agent_a")]))

        assert result == {"reward": 1.0, "_ng_failure_events_omitted": True}

    async def test_posts_to_resources_server_matching_agent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        row_a = self._make_row("agent_a")
        row_b = self._make_row("agent_b")
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        posted_to: list[tuple[str, str]] = []

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted_to.append((server_name, json[AGENT_REF_KEY_NAME]["name"]))
            # A /verify that may have been delivered is never resent: the verifier may already have graded it.
            assert options == {"_resend_after_disconnect": False}
            return MagicMock()

        mock_client.post = capture_post
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a", "agent_b": "rs_b"})

        await self._collect(_run_verification_payloads([row_a, row_b]))

        assert set(posted_to) == {("rs_a", "agent_a"), ("rs_b", "agent_b")}

    async def test_atif_provenance_is_not_sent_to_the_verifier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        row = self._make_row("agent_a") | {ATIF_PROVENANCE_KEY: {"source_sha256": "a" * 64}}
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        posted_rows: list[dict] = []

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted_rows.append(json)
            return MagicMock()

        mock_client.post = capture_post
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"})

        returned = await self._collect(_run_verification_payloads([row]))

        assert ATIF_PROVENANCE_KEY not in posted_rows[0]
        assert returned[0][0][ATIF_PROVENANCE_KEY] == {"source_sha256": "a" * 64}

    async def test_failed_response_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        row = self._make_row("agent_a")
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock())
        self._patch(
            monkeypatch, mock_client, {"agent_a": "rs_a"}, raise_for_status_side_effect=RuntimeError("HTTP 500")
        )

        with pytest.raises(RuntimeError, match="HTTP 500"):
            await self._collect(_run_verification_payloads([row]))

    @pytest.mark.parametrize("loc", [["body", "ng_sandbox_access"], ["body", "question"]], ids=["loan", "other"])
    async def test_a_refusal_for_a_missing_sandbox_loan_says_to_pass_the_pairing(
        self, monkeypatch: pytest.MonkeyPatch, loc: list[str]
    ) -> None:
        row = self._make_row("agent_a")
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock())
        refusal = ClientResponseError(request_info=MagicMock(), history=(), status=422)
        refusal.response_content = orjson.dumps({"detail": [{"type": "missing", "loc": loc, "msg": "Field required"}]})
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, raise_for_status_side_effect=refusal)

        # Only the loan's refusal means a resources-only config; any other 422 stays the verifier's own reply.
        with pytest.raises(ConfigError if loc[1] == "ng_sandbox_access" else ClientResponseError) as raised:
            await self._collect(_run_verification_payloads([row]))
        if loc[1] == "ng_sandbox_access":
            assert "sandbox provider" in str(raised.value) and "'rs_a'" in str(raised.value)

    async def test_no_debug_output_when_debug_is_disabled(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        row = self._make_row("agent_a")
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock())
        self._patch(
            monkeypatch, mock_client, {"agent_a": "rs_a"}, raise_for_status_side_effect=RuntimeError("HTTP 500")
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.is_global_aiohttp_client_request_debug_enabled", lambda: False
        )

        with pytest.raises(RuntimeError):
            await self._collect(_run_verification_payloads([row]))

        assert capsys.readouterr().out == ""

    async def test_failed_response_prints_debug_info_when_debug_enabled(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        row = self._make_row("agent_a")
        mock_response = MagicMock()
        mock_response.status = 500
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=mock_response)
        self._patch(
            monkeypatch, mock_client, {"agent_a": "rs_a"}, raise_for_status_side_effect=RuntimeError("HTTP 500")
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.is_global_aiohttp_client_request_debug_enabled", lambda: True
        )

        with pytest.raises(RuntimeError):
            await self._collect(_run_verification_payloads([row]))

        out = capsys.readouterr().out
        assert "/verify failed" in out
        assert "status=500" in out

    async def test_none_semaphore_imposes_no_concurrency_restriction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        N = 5
        rows = [self._make_row("agent_a", i) for i in range(N)]
        mock_client = MagicMock()
        mock_client.global_config_dict = {}

        active = [0]
        max_active = [0]

        async def slow_post(**_kwargs):
            active[0] += 1
            max_active[0] = max(max_active[0], active[0])
            await asyncio.sleep(0)
            active[0] -= 1
            return MagicMock()

        mock_client.post = slow_post
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={})

        results = await self._collect(_run_verification_payloads(rows, semaphore=None))

        assert len(results) == N
        assert max_active[0] == N  # no semaphore → all run concurrently

    async def test_routing_mapping_receives_global_config_dict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = MagicMock()
        sentinel_config = {"the": "global_config"}
        mock_client.global_config_dict = sentinel_config
        mock_client.post = AsyncMock(return_value=MagicMock())
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        received: list = []
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda cfg: received.append(cfg) or {"agent_a": "rs_a"},
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", AsyncMock(return_value={}))

        await self._collect(_run_verification_payloads([self._make_row("agent_a")]))

        assert received[0] is sentinel_config

    async def test_semaphore_limits_concurrent_requests(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Semaphore(2) must prevent more than 2 /verify calls from running concurrently."""
        N = 6
        rows = [self._make_row("agent_a", i) for i in range(N)]
        mock_client = MagicMock()
        mock_client.global_config_dict = {}

        active = [0]
        max_active = [0]

        async def slow_post(**_kwargs):
            active[0] += 1
            max_active[0] = max(max_active[0], active[0])
            await asyncio.sleep(0)  # yield so other coroutines can attempt semaphore entry
            active[0] -= 1
            return MagicMock()

        mock_client.post = slow_post
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={})

        results = await self._collect(_run_verification_payloads(rows, semaphore=Semaphore(2)))

        assert len(results) == N
        assert max_active[0] <= 2

    async def test_semaphore_fully_released_after_all_tasks_complete(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The semaphore's internal counter must be fully restored once every payload finishes."""
        rows = [self._make_row("agent_a", i) for i in range(3)]
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock())
        self._patch(monkeypatch, mock_client, {"agent_a": "rs_a"}, response_json={})

        sem = Semaphore(3)
        await self._collect(_run_verification_payloads(rows, semaphore=sem))

        assert sem._value == 3


class TestPrepareOutputFpaths:
    """Tests for _prepare_output_fpaths: prefixing, parent-dir creation, and resume-aware cleanup."""

    def test_creates_the_parent_directory_not_the_file_path(self, tmp_path: Path) -> None:
        """Regression: the output *file* must remain a writable file, and only its parent dir is created.

        A prior version called .mkdir() on the file path itself, turning output.jsonl into a directory
        and crashing run_from_config on its default (non-resume) path.
        """
        nested = tmp_path / "does" / "not" / "exist" / "out.jsonl"
        paths = _prepare_output_fpaths("", str(nested), resume_from_cache=False, overwrite=False, append=False)

        assert paths.output.parent.is_dir()
        assert not paths.output.is_dir()
        # the returned path must be openable as a file
        paths.output.open("ab").close()
        assert paths.output.is_file()

    def test_applies_name_prefix_to_output_and_failures(self, tmp_path: Path) -> None:
        paths = _prepare_output_fpaths(
            "unsafe_", str(tmp_path / "out.jsonl"), resume_from_cache=False, overwrite=False, append=False
        )
        assert paths.output.name == "unsafe_out.jsonl"
        assert paths.failures.name == "unsafe_out_failures.jsonl"

    def test_empty_prefix_leaves_names_unchanged(self, tmp_path: Path) -> None:
        paths = _prepare_output_fpaths(
            "", str(tmp_path / "out.jsonl"), resume_from_cache=False, overwrite=False, append=False
        )
        assert paths.output.name == "out.jsonl"
        assert paths.failures.name == "out_failures.jsonl"

    def test_raises_when_existing_and_not_overwrite_and_not_resuming(self, tmp_path: Path) -> None:
        """The safety guard: a fresh run must refuse to clobber an existing output file by default."""
        out = tmp_path / "out.jsonl"
        out.write_text("precious prior rollouts")
        with pytest.raises(ConfigError, match="already exists"):
            _prepare_output_fpaths("", str(out), resume_from_cache=False, overwrite=False, append=False)
        # the file is left untouched
        assert out.read_text() == "precious prior rollouts"

    def test_raises_when_only_the_failures_sidecar_exists(self, tmp_path: Path) -> None:
        """The guard also protects the failures sidecar, not just the main output file."""
        failures = tmp_path / "out_failures.jsonl"
        failures.write_text("prior failures")
        with pytest.raises(ConfigError, match="already exists"):
            _prepare_output_fpaths(
                "", str(tmp_path / "out.jsonl"), resume_from_cache=False, overwrite=False, append=False
            )

    def test_deletes_existing_files_when_overwrite_and_not_resuming(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        out = tmp_path / "out.jsonl"
        failures = tmp_path / "out_failures.jsonl"
        out.write_text("stale")
        failures.write_text("stale")

        paths = _prepare_output_fpaths("", str(out), resume_from_cache=False, overwrite=True, append=False)

        assert not paths.output.exists()
        assert not paths.failures.exists()
        assert "Deleted existing output file" in capsys.readouterr().out

    def test_no_existing_files_is_fine_without_overwrite(self, tmp_path: Path) -> None:
        """A first run (no prior files) proceeds without needing overwrite."""
        paths = _prepare_output_fpaths(
            "", str(tmp_path / "out.jsonl"), resume_from_cache=False, overwrite=False, append=False
        )
        assert not paths.output.exists()

    @pytest.mark.parametrize("mode", ["overwrite", "append", "resume_from_cache"])
    def test_drops_the_shard_list_only_with_the_output_it_deletes(self, tmp_path: Path, mode: str) -> None:
        """A run that appends drops it when it starts writing, so one that stops before then keeps it."""
        out = tmp_path / "out.jsonl"
        out.write_text("merged rows\n")
        aggregation_sources_path_for(out).write_text("{}")

        _prepare_output_fpaths(
            "",
            str(out),
            resume_from_cache=mode == "resume_from_cache",
            overwrite=mode == "overwrite",
            append=mode == "append",
        )

        assert aggregation_sources_path_for(out).exists() is (mode != "overwrite")

    def test_keeps_existing_files_when_resuming_regardless_of_overwrite(self, tmp_path: Path) -> None:
        out = tmp_path / "out.jsonl"
        failures = tmp_path / "out_failures.jsonl"
        out.write_text("keep me")
        failures.write_text("keep me too")

        # resume reuses the file; overwrite is ignored and nothing is deleted or raised
        paths = _prepare_output_fpaths("", str(out), resume_from_cache=True, overwrite=False, append=False)

        assert paths.output.read_text() == "keep me"
        assert paths.failures.read_text() == "keep me too"

    def test_keeps_existing_files_when_appending_regardless_of_overwrite(self, tmp_path: Path) -> None:
        """--append reuses the existing output: nothing is deleted or raised even without overwrite."""
        out = tmp_path / "out.jsonl"
        failures = tmp_path / "out_failures.jsonl"
        out.write_text("keep me")
        failures.write_text("keep me too")

        # append reuses the file; overwrite is ignored and nothing is deleted or raised
        paths = _prepare_output_fpaths("", str(out), resume_from_cache=False, overwrite=False, append=True)

        assert paths.output.read_text() == "keep me"
        assert paths.failures.read_text() == "keep me too"


class TestLoadReverifiedResults:
    """Tests for _load_reverified_results: read the main jsonl once, sorted, with minimal routing rows."""

    def test_identity_recovery_ignores_blank_lines_and_keyless_legacy_diagnostics(self, tmp_path: Path) -> None:
        cached = {
            AGENT_REF_KEY_NAME: {"name": "agent"},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "response": {"output": []},
            "reward": 0.25,
        }
        stamps = {"_ng_environment_server": "collected_env", "_ng_result_type": "legacy_agent"}
        source = tmp_path / "source.jsonl"
        source.write_bytes(
            b"\n \t\n"
            + orjson.dumps({"error": "legacy transport diagnostic"})
            + b"\n"
            + orjson.dumps(cached | stamps | {"reward": 1.0})
            + b"\n"
        )
        output = tmp_path / "rescored.jsonl"
        output.write_bytes(orjson.dumps(cached) + b"\n")
        before = {path: path.read_bytes() for path in (source, output)}

        results, rows = _load_reverified_results(output, (tmp_path / "absent_failures.jsonl", source, source))

        assert results == [cached | stamps]
        assert rows == [{AGENT_REF_KEY_NAME: cached[AGENT_REF_KEY_NAME], "_ng_environment_server": "collected_env"}]
        assert {path: path.read_bytes() for path in (source, output)} == before

    def test_reads_sorted_results_and_minimal_routing_rows(self, tmp_path: Path) -> None:
        out = tmp_path / "out.jsonl"
        # written out of (task, rollout) order; the helper must sort
        out.write_bytes(
            orjson.dumps(
                {AGENT_REF_KEY_NAME: {"name": "a"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0}
            )
            + b"\n"
            + orjson.dumps(
                {AGENT_REF_KEY_NAME: {"name": "b"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0}
            )
            + b"\n"
        )

        results, rows = _load_reverified_results(out)

        # results sorted by (task, rollout), full payload preserved
        assert [r[TASK_INDEX_KEY_NAME] for r in results] == [0, 1]
        assert results[0]["reward"] == 1.0
        # rows carry only AGENT_REF, aligned with results
        assert rows == [{AGENT_REF_KEY_NAME: {"name": "b"}}, {AGENT_REF_KEY_NAME: {"name": "a"}}]

    def test_empty_and_blank_lines(self, tmp_path: Path) -> None:
        out = tmp_path / "out.jsonl"
        out.write_bytes(b"")
        assert _load_reverified_results(out) == ([], [])

        out.write_bytes(
            orjson.dumps({AGENT_REF_KEY_NAME: {"name": "a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0})
            + b"\n\n"
        )
        results, rows = _load_reverified_results(out)
        assert len(results) == 1
        assert len(rows) == 1


class TestCallAggregateMetrics:
    """Tests for _call_aggregate_metrics.

    Each agent's results must reach only its own resource server (no cross-contamination),
    and the function must correctly use rows for routing, results as the payload,
    and output_fpath to determine the written file path.
    """

    _EMPTY_AGG = {"agent_metrics": {"reward_mean": 0.5}, "key_metrics": {"score": 0.5}, "group_level_metrics": []}

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        agent_to_rs: dict,
        post_side_effect=None,
    ) -> MagicMock:
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        mock_client.post = AsyncMock(return_value=MagicMock(), side_effect=post_side_effect)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: agent_to_rs,
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(return_value=self._EMPTY_AGG),
        )
        return mock_client

    async def test_an_aggregate_call_that_outlasts_the_time_limit_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        rows = [{AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        results = [{"reward": 1.0, TASK_INDEX_KEY_NAME: 0}]

        async def slow_post(*args, **kwargs):
            await asyncio.sleep(3)  # a limit that is ignored lets this return and fails the pytest.raises below
            return MagicMock()

        self._patch(monkeypatch, {"agent_a": "rs_a"}, post_side_effect=slow_post)

        started = time.monotonic()
        with pytest.raises(TimeoutError, match=r"/aggregate_metrics call to resources server .* within 0\.2 s"):
            await _call_aggregate_metrics(results, rows, tmp_path / "rollouts.jsonl", timeout_s=0.2)

        assert time.monotonic() - started < 2

    async def test_without_a_time_limit_a_slow_aggregate_call_still_completes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        rows = [{AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        results = [{"reward": 1.0, TASK_INDEX_KEY_NAME: 0}]

        async def slow_post(*args, **kwargs):
            await asyncio.sleep(0.3)
            return MagicMock()

        self._patch(monkeypatch, {"agent_a": "rs_a"}, post_side_effect=slow_post)

        written = await _call_aggregate_metrics(results, rows, tmp_path / "rollouts.jsonl")

        assert written is not None and written.exists()

    async def test_each_agent_sent_to_its_own_resource_server_with_only_its_results(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """With two agents mapped to two different RS, each RS must receive only
        the verify responses belonging to its agent — not a mix of both."""
        rows = [
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {"name": "agent_b"}, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0},
        ]
        results = [
            {"reward": 1.0, TASK_INDEX_KEY_NAME: 0, "is_looping": True, "mask_sample": True},
            {"reward": 0.5, TASK_INDEX_KEY_NAME: 1, "is_looping": False},
            {"reward": 0.0, TASK_INDEX_KEY_NAME: 2, "is_looping": None},
        ]

        posted: list[tuple[str, list]] = []

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted.append((server_name, json.verify_responses))
            return MagicMock()

        mock_client = self._patch(monkeypatch, {"agent_a": "rs_a", "agent_b": "rs_b"})
        mock_client.post = capture_post

        written = await _call_aggregate_metrics(results, rows, tmp_path / "rollouts.jsonl")
        by_agent = {entry[AGENT_REF_KEY_NAME]["name"]: entry for entry in orjson.loads(written.read_bytes())}
        for name in ("agent_metrics", "key_metrics"):
            assert by_agent["agent_a"][name]["looping/rate"] == 0.5
            assert by_agent["agent_a"][name]["looping/coverage"] == 1.0
            assert by_agent["agent_b"][name]["looping/coverage"] == 0.0
            assert "looping/rate" not in by_agent["agent_b"][name]

        assert len(posted) == 2
        by_server = {server: payload for server, payload in posted}

        # rs_a gets the two agent_a results
        assert len(by_server["rs_a"]) == 2
        assert {r[TASK_INDEX_KEY_NAME] for r in by_server["rs_a"]} == {0, 1}

        # rs_b gets the one agent_b result
        assert len(by_server["rs_b"]) == 1
        assert by_server["rs_b"][0][TASK_INDEX_KEY_NAME] == 2

    async def test_rows_drives_routing_results_drives_payload_and_output_fpath_drives_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify that:
        - agent routing is read from *rows* (results intentionally lack AGENT_REF_KEY_NAME)
        - *results* are stripped before sending: response body and responses_create_params removed,
          but response.usage preserved
        - the written file path is derived from output_fpath, not hardcoded
        """
        rows = [{AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]
        results = [
            {
                "reward": 0.8,
                TASK_INDEX_KEY_NAME: 0,
                # no AGENT_REF_KEY_NAME — agent routing must come from rows, not results
                "response": {
                    "output": "a very long model response",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                "responses_create_params": {"input": "large prompt content", "model": "llm"},
                ATIF_PROVENANCE_KEY: {
                    "trajectory_id": "trajectory-1",
                    "source_sha256": "a" * 64,
                },
            }
        ]

        posted_payloads: list = []

        async def capture_post(**kwargs):
            posted_payloads.append(kwargs["json"].verify_responses)
            return MagicMock()

        mock_client = self._patch(monkeypatch, {"agent_a": "rs_a"})
        mock_client.post = capture_post

        output_fpath = tmp_path / "my_run_rollouts.jsonl"
        returned_path = await _call_aggregate_metrics(results, rows, output_fpath)

        # routing came from rows (not results) — one call was made
        assert len(posted_payloads) == 1
        sent = posted_payloads[0][0]

        # response body stripped, responses_create_params stripped
        assert "responses_create_params" not in sent
        assert ATIF_PROVENANCE_KEY not in sent
        assert sent.get("response") == {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        # other fields preserved
        assert sent["reward"] == 0.8

        # output file named after output_fpath, written in the same directory
        assert returned_path is not None
        assert returned_path == tmp_path / "my_run_rollouts_aggregate_metrics.json"
        assert returned_path.exists()

    @pytest.mark.parametrize(
        ("usage", "context_marker"),
        [
            (None, None),  # Legacy context-window rejection.
            ({"input_tokens": 10, "output_tokens": 32768}, None),  # Truncated generation.
            ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, "true"),
            ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, None),  # Output-budget rejection.
            ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, "false"),
        ],
    )
    async def test_preserves_incomplete_details_even_without_usage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, usage: dict | None, context_marker: str | None
    ) -> None:
        """Keep limit diagnostics without forwarding unrelated metadata or mutating the saved response."""
        client = self._patch(monkeypatch, {"agent_a": "rs_a"})
        metadata = {"unrelated": "not needed for aggregation"}
        if context_marker is not None:
            metadata["nemo_gym_context_window_exceeded"] = context_marker
        response = {
            "output": [{"type": "message", "content": "large partial answer"}],
            "usage": usage,
            "incomplete_details": {"reason": "max_output_tokens"},
            "metadata": metadata.copy(),
        }
        original = json.dumps(response, sort_keys=True)
        results = [{"response": response, "games": [], TASK_INDEX_KEY_NAME: 0}]
        rows = [{AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]

        await _call_aggregate_metrics(results, rows, tmp_path / "out.jsonl")

        sent = client.post.call_args.kwargs["json"].verify_responses[0]
        expected = {"incomplete_details": {"reason": "max_output_tokens"}}
        if usage is not None:
            expected["usage"] = usage
        if context_marker is not None:
            expected["metadata"] = {"nemo_gym_context_window_exceeded": context_marker}
        assert sent["response"] == expected
        assert "output" not in sent["response"]
        assert json.dumps(response, sort_keys=True) == original

    async def test_returns_none_when_no_results(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """No results → no aggregate file written and None returned."""
        self._patch(monkeypatch, {"agent_a": "rs_a"})
        assert await _call_aggregate_metrics([], [], tmp_path / "out.jsonl") is None

    async def test_rows_without_an_agent_name_are_skipped(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A row whose AGENT_REF has no name contributes nothing (it can't be routed to an RS)."""
        posted: list[str] = []

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted.append(server_name)
            return MagicMock()

        mock_client = self._patch(monkeypatch, {"agent_a": "rs_a"})
        mock_client.post = capture_post

        rows = [
            {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {AGENT_REF_KEY_NAME: {}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0},  # no name -> skipped
        ]
        results = [{"reward": 1.0, TASK_INDEX_KEY_NAME: 0}, {"reward": 0.0, TASK_INDEX_KEY_NAME: 1}]

        await _call_aggregate_metrics(results, rows, tmp_path / "out.jsonl")

        # only agent_a's RS is contacted; the nameless row never reaches aggregation
        assert posted == ["rs_a"]


class TestCheckReverifyMode:
    """Tests for _check_reverify_mode — queries GET /reverify_mode per unique RS."""

    def _mock_client(self, monkeypatch: pytest.MonkeyPatch, responses_by_rs: dict[str, ReverifyMode]) -> MagicMock:
        """Mock client whose .get embeds the RS name in the response so get_response_json can look it up.

        This makes tests order-independent: _check_reverify_mode iterates a set() whose order
        is non-deterministic, so positional side_effect lists would be fragile.
        """
        mock_client = MagicMock()

        async def fake_get(**kwargs: object) -> str:
            return kwargs["server_name"]  # RS name becomes the "response" object

        mock_client.get = fake_get
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())

        async def get_response_by_rs(rs_name: str) -> ReverifyMode:
            return responses_by_rs[rs_name]

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", get_response_by_rs)
        return mock_client

    async def test_returns_empty_when_all_stateless(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = self._mock_client(monkeypatch, {"rs_a": ReverifyMode.STATELESS, "rs_b": ReverifyMode.STATELESS})

        result = await _check_reverify_mode(mock_client, {"agent_a": "rs_a", "agent_b": "rs_b"})

        assert result == []

    async def test_returns_unsupported_rs_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        mock_client = self._mock_client(
            monkeypatch,
            {"rs_a": ReverifyMode.STATELESS, "rs_b": ReverifyMode.UNSUPPORTED, "rs_c": ReverifyMode.UNSUPPORTED},
        )

        result = await _check_reverify_mode(mock_client, {"agent_a": "rs_a", "agent_b": "rs_b", "agent_c": "rs_c"})

        assert result == ["rs_b", "rs_c"]

    async def test_queries_each_unique_rs_exactly_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two agents sharing the same RS must result in only one GET /reverify_mode call."""
        queried: list[str] = []

        async def capturing_get(**kwargs: object) -> MagicMock:
            queried.append(kwargs["server_name"])
            return MagicMock()

        mock_client = MagicMock()
        mock_client.get = capturing_get
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(return_value=ReverifyMode.STATELESS),
        )

        await _check_reverify_mode(mock_client, {"agent_a": "rs_shared", "agent_b": "rs_shared"})

        assert queried == ["rs_shared"]

    async def test_resources_only_config_still_checks_its_single_rs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: a resources-server-only config produces a keyless ``defaultdict`` mapping, whose
        ``.values()`` is empty until a key is accessed. The guard runs before any row is routed, so it
        must not rely on materialized keys — it has to query the single RS's ``/reverify_mode`` anyway.
        Otherwise an UNKNOWN/UNSUPPORTED resources-only server silently passes the safety check.

        Drives the *real* ``_build_agent_to_resources_server_mapping`` (not an injected plain dict) so the
        actual defaultmapping the guard uses in production is exercised end to end.
        """
        config = {"mcqa_resources_server": {"resources_servers": {"mcqa": {}}}}
        agent_to_rs = _build_agent_to_resources_server_mapping(config)

        mock_client = self._mock_client(monkeypatch, {"mcqa_resources_server": ReverifyMode.UNKNOWN})

        result = await _check_reverify_mode(mock_client, agent_to_rs)

        assert result == ["mcqa_resources_server"]


class TestGuardReverifyMode:
    """Tests for _guard_reverify_mode — raises or returns a warning based on config.force.

    The refactored guard checks *every* resource server declared in the config (not just the
    subset referenced by the current payload batch), reading the force flag from the config.
    """

    def _make_config(
        self, tmp_path: Path, *, force: bool = False, judge_failed_only: bool = False
    ) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "in.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "r.jsonl"),
            output_jsonl_fpath=str(tmp_path / "out.jsonl"),
            force=force,
            judge_failed_only=judge_failed_only,
        )

    async def test_judge_failed_only_skips_the_guard_and_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Recovery bypasses the reverify-mode check: the guard returns None without querying any RS
        (so a UNKNOWN/UNSUPPORTED server does not block recovery, and no `unsafe_` prefix is applied)."""
        called = False

        def _boom() -> None:
            nonlocal called
            called = True
            raise AssertionError("setup_server_client must not be called for judge_failed_only")

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", _boom)
        assert await _guard_reverify_mode(self._make_config(tmp_path, judge_failed_only=True)) is None
        assert called is False

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        unsupported_rs: list[str],
        agent_to_rs: dict[str, str] | None = None,
    ) -> None:
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: agent_to_rs or {"agent_a": "rs_a"},
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._check_reverify_mode",
            AsyncMock(return_value=unsupported_rs),
        )

    async def test_returns_none_when_all_stateless(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._patch(monkeypatch, unsupported_rs=[])
        assert await _guard_reverify_mode(self._make_config(tmp_path)) is None

    async def test_raises_config_error_when_unsupported_and_not_force(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch, unsupported_rs=["rs_a"])
        with pytest.raises(ConfigError, match="rs_a"):
            await _guard_reverify_mode(self._make_config(tmp_path, force=False))

    async def test_returns_warning_string_when_unsupported_and_force(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch, unsupported_rs=["rs_a"])
        result = await _guard_reverify_mode(self._make_config(tmp_path, force=True))
        assert result is not None
        assert "WARNING" in result
        assert "rs_a" in result
        assert "unsafe_" in result

    async def test_every_rs_in_config_is_checked_not_just_a_payload_subset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """All RS from the config mapping are passed to _check_reverify_mode, regardless of payloads."""
        captured: list[dict] = []
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: {"agent_a": "rs_a", "agent_b": "rs_b"},
        )

        async def capture_check(_client: object, agent_to_rs: dict) -> list:
            captured.append(dict(agent_to_rs))
            return []

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._check_reverify_mode", capture_check)

        await _guard_reverify_mode(self._make_config(tmp_path))

        assert captured == [{"agent_a": "rs_a", "agent_b": "rs_b"}]

    @staticmethod
    def _shared_agent_config() -> dict:
        """One agent paired only with a stateless verifier, another paired with it and with an unsupported one."""

        def pair(agent: str, resources_server: str) -> dict:
            return {
                "environment_servers": {
                    "single_agent_turn": {
                        "agent_server": {"type": "responses_api_agents", "name": agent},
                        "resources_server": {"type": "resources_servers", "name": resources_server},
                    }
                }
            }

        return {
            "safe": {"resources_servers": {"impl_safe": {}}},
            "stateful": {"resources_servers": {"impl_stateful": {}}},
            "unique_agent": {"responses_api_agents": {"impl": {"resources_server": None}}},
            "shared_agent": {"responses_api_agents": {"impl": {"resources_server": None}}},
            "unique_episode": pair("unique_agent", "safe"),
            "shared_safe_episode": pair("shared_agent", "safe"),
            "shared_stateful_episode": pair("shared_agent", "stateful"),
        }

    def _patch_modes(self, monkeypatch: pytest.MonkeyPatch, config: dict, modes: dict[str, ReverifyMode]) -> list:
        queried: list[str] = []
        mock_client = MagicMock()
        mock_client.global_config_dict = config

        async def fake_get(**kwargs: object) -> str:
            queried.append(kwargs["server_name"])
            return kwargs["server_name"]

        async def mode_of(rs_name: str) -> ReverifyMode:
            return modes[rs_name]

        mock_client.get = fake_get
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", mode_of)
        return queried

    async def test_verifier_reachable_only_by_a_stamp_is_checked(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A row stamped with an environment server reaches a verifier the agent map leaves out; it is checked."""
        config = self._shared_agent_config()
        mapping = _build_agent_to_resources_server_mapping(config)
        assert mapping == {"unique_agent": "safe"}
        stamped = {ENVIRONMENT_SERVER_STAMP_KEY_NAME: "shared_stateful_episode"}
        assert _rs_for_row(stamped, mapping, config) == "stateful"
        assert _rs_for_row({ENVIRONMENT_SERVER_STAMP_KEY_NAME: "unique_episode"}, mapping, config) == "safe"
        with pytest.raises(ConfigError, match="cannot find a resources server for row"):
            _rs_for_row({AGENT_REF_KEY_NAME: {"name": "shared_agent"}}, mapping, config)

        modes = {"safe": ReverifyMode.STATELESS, "stateful": ReverifyMode.UNSUPPORTED}
        queried = self._patch_modes(monkeypatch, config, modes)
        with pytest.raises(ConfigError, match="stateful"):
            await _guard_reverify_mode(self._make_config(tmp_path, force=False))
        assert sorted(queried) == ["safe", "stateful"]

        warning = await _guard_reverify_mode(self._make_config(tmp_path, force=True))
        assert warning is not None and "stateful" in warning and "unsafe_" in warning

    async def test_stateless_verifiers_reachable_by_stamps_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        modes = {"safe": ReverifyMode.STATELESS, "stateful": ReverifyMode.STATELESS}
        self._patch_modes(monkeypatch, self._shared_agent_config(), modes)
        assert await _guard_reverify_mode(self._make_config(tmp_path, force=False)) is None


class TestRolloutReverificationRunFromConfig:
    """Tests for RolloutReverificationHelper.run_from_config.

    All module-level helpers are already unit-tested; these tests cover the orchestration
    logic that lives exclusively inside run_from_config:
      - three-way file routing (success / failure_class / no_persist)
      - metadata stamping from row onto result
      - post-loop sort before aggregate metrics
      - disable_aggregation flag
      - multi-agent multi-RS end-to-end routing
    """

    # ------------------------------------------------------------------ helpers

    def _make_config(
        self,
        tmp_path: Path,
        *,
        disable_aggregation: bool = False,
        num_samples_in_parallel: int | None = None,
        verify_timeout_seconds: float | None = None,
    ) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=disable_aggregation,
            num_samples_in_parallel=num_samples_in_parallel,
            verify_timeout_seconds=verify_timeout_seconds,
        )

    def _make_row(self, agent: str, task: int, rollout: int = 0, *, skills: bool = False) -> dict:
        row = {
            AGENT_REF_KEY_NAME: {"name": agent},
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "verifier_metadata": {"answer": task},
            "responses_create_params": {"input": f"prompt for task {task}"},
        }
        if skills:
            row[SKILLS_REF_KEY_NAME] = ["skill_a"]
        return row

    def _patch_common(self, monkeypatch: pytest.MonkeyPatch, pairs: list[tuple[dict, dict]]) -> None:
        """Patch the delegates that run_from_config calls."""
        payloads = [row for row, _ in pairs]
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: payloads)

        async def fake_future(row: dict, result: dict) -> tuple[dict, dict]:
            return row, result

        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._run_verification_payloads",
            lambda *_args, **_kwargs: [fake_future(row, result) for row, result in pairs],
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._call_aggregate_metrics", AsyncMock(return_value=None)
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._guard_reverify_mode", AsyncMock(return_value=None))
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)
        # run_from_config resolves the input paths for real; the files don't exist in these tests, so stub it out.
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))

    def _read_jsonl(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    # ------------------------------------------------------------------ tests

    async def test_atif_manifest_uses_only_its_selected_stateless_verifier_and_persists_provenance(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Exercise public ATIF mode while an unrelated configured verifier is unsupported."""

        fixture = (
            Path(__file__).parent.parent / "trajectory" / "fixtures" / "relay_atif_v1_7_responses_tool_trajectory.json"
        )
        materialized = tmp_path / "inputs.jsonl"
        materialized.write_bytes(
            orjson.dumps(
                {
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    AGENT_REF_KEY_NAME: {"name": "codex-relay-fixture"},
                    "responses_create_params": {
                        "input": [{"role": "user", "content": "Run the command, then answer B."}],
                        "tools": [],
                    },
                    "expected_answer": "B",
                }
            )
            + b"\n"
        )
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_bytes(
            orjson.dumps(
                {
                    "trajectory_path": str(fixture),
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    "expected_sha256": _RESPONSES_TRAJECTORY_SHA256,
                }
            )
            + b"\n"
        )

        reverify_mode_response = object()
        verify_response = object()
        mock_client = MagicMock()
        mock_client.global_config_dict = {
            "codex-relay-fixture": {
                "responses_api_agents": {"fixture": {"resources_server": {"name": "fixture-rs"}}},
            },
            "fixture-rs": {"resources_servers": {"fixture": {}}},
            "unrelated-agent": {
                "responses_api_agents": {"fixture": {"resources_server": {"name": "unrelated-rs"}}},
            },
            "unrelated-rs": {"resources_servers": {"unrelated": {}}},
        }
        queried_reverify_modes: list[str] = []

        async def capture_reverify_mode(*, server_name: str, url_path: str) -> object:
            assert url_path == "/reverify_mode"
            queried_reverify_modes.append(server_name)
            if server_name == "fixture-rs":
                return reverify_mode_response
            pytest.fail("run_from_config must not query an unrelated unsupported resources server")

        mock_client.get = capture_reverify_mode
        posted_rows: list[dict] = []

        async def capture_verify(server_name: str, url_path: str, json: dict, **options: object) -> object:
            assert server_name == "fixture-rs"
            assert url_path == "/verify"
            posted_rows.append(json)
            return verify_response

        async def response_json(response: object) -> str | dict:
            if response is reverify_mode_response:
                return ReverifyMode.STATELESS
            assert response is verify_response
            return {"reward": 1.0}

        mock_client.post = capture_verify
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", response_json)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)

        config = RolloutReverificationConfig(
            input_format="atif",
            materialized_inputs_jsonl_fpath=str(materialized),
            rollouts_jsonl_fpath=None,
            atif_manifest_jsonl_fpath=str(manifest),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
        )

        returned = await RolloutReverificationHelper().run_from_config(config)

        assert len(posted_rows) == 1
        assert queried_reverify_modes == ["fixture-rs"]
        assert ATIF_PROVENANCE_KEY not in posted_rows[0]
        correlated_items = [item for item in posted_rows[0]["response"]["output"] if "call_id" in item]
        assert [item["call_id"] for item in correlated_items] == [
            "call-abab8ac6-3a43-46a2-9224-d14a2d380504",
            "call-abab8ac6-3a43-46a2-9224-d14a2d380504",
        ]
        assert all(item["call_id"] != "fc_56a9401eb39a449c982424abb3b0fdc2" for item in correlated_items)
        assert returned == self._read_jsonl(tmp_path / "output.jsonl")
        assert returned[0]["reward"] == 1.0
        assert returned[0][ATIF_PROVENANCE_KEY] == {
            "trajectory_id": "relay-887-live-trajectory",
            "session_id": "relay-887-live-session",
            "source_sha256": _RESPONSES_TRAJECTORY_SHA256,
            "schema_version": "ATIF-v1.7",
            "projection_status": "complete",
        }

    async def test_results_routed_to_correct_output_files_and_metadata_stamped_on_results(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Success, failure_class, and no_persist results each land in the right file.

        Also checks that TASK_INDEX, ROLLOUT_INDEX, AGENT_REF are stamped from the row onto
        every result, and that SKILLS_REF is only stamped when present in the row.
        The output file must contain exactly the same fields as the verify response plus the
        stamped metadata — no extra or missing keys.
        """
        success_row = self._make_row("agent_a", task=0, skills=True) | {TASK_SOURCE_KEY_NAME: "authoritative-rs"}
        failure_row = self._make_row("agent_a", task=1)
        no_persist_row = self._make_row("agent_a", task=2)

        success_result = {"reward": 1.0}
        failure_result = {"reward": 0.0, NG_FAILURE_CLASS_KEY: "timeout"}
        no_persist_result = {"reward": 0.0, NG_NO_PERSIST_KEY: True}

        pairs = [
            (success_row, success_result),
            (failure_row, failure_result),
            (no_persist_row, no_persist_result),
        ]
        self._patch_common(monkeypatch, pairs)
        config = self._make_config(tmp_path, disable_aggregation=True)

        returned = await RolloutReverificationHelper().run_from_config(config)

        output_rows = self._read_jsonl(tmp_path / "output.jsonl")
        failure_rows = self._read_jsonl(tmp_path / "output_failures.jsonl")

        # file row counts: 1 success, 1 failure, 0 no_persist
        assert len(output_rows) == 1
        assert len(failure_rows) == 1

        # success row: exact field set = verify response fields + 3 stamped metadata fields + SKILLS_REF
        stamped = output_rows[0]
        assert stamped[TASK_INDEX_KEY_NAME] == 0
        assert stamped[ROLLOUT_INDEX_KEY_NAME] == 0
        assert stamped[AGENT_REF_KEY_NAME] == {"name": "agent_a"}
        assert stamped[SKILLS_REF_KEY_NAME] == ["skill_a"]
        assert stamped[TASK_SOURCE_KEY_NAME] == "authoritative-rs"
        assert stamped["reward"] == 1.0
        assert set(stamped.keys()) == {
            "reward",
            TASK_INDEX_KEY_NAME,
            ROLLOUT_INDEX_KEY_NAME,
            AGENT_REF_KEY_NAME,
            SKILLS_REF_KEY_NAME,
            TASK_SOURCE_KEY_NAME,
        }

        # failure row: exact field set = verify response fields + 3 stamped metadata fields (no SKILLS_REF)
        failed = failure_rows[0]
        assert failed[TASK_INDEX_KEY_NAME] == 1
        assert failed[NG_FAILURE_CLASS_KEY] == "timeout"
        assert SKILLS_REF_KEY_NAME not in failed
        assert set(failed.keys()) == {
            "reward",
            NG_FAILURE_CLASS_KEY,
            TASK_INDEX_KEY_NAME,
            ROLLOUT_INDEX_KEY_NAME,
            AGENT_REF_KEY_NAME,
        }

        # run_from_config returns the persisted main-jsonl rows only: exactly the 1 success —
        # NOT the failure (sidecar) or the no_persist row (written nowhere).
        assert len(returned) == 1
        assert returned[0][TASK_INDEX_KEY_NAME] == 0
        assert returned[0]["reward"] == 1.0

    async def test_a_failure_row_is_written_without_inline_media_and_a_success_keeps_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from tests.unit_tests.artifacts.test_rollout_rows import DATA_URL, REFERENCE, request_with

        # A verify response echoes the task's request, image included.
        echoed = {"responses_create_params": request_with(DATA_URL)}
        pairs = [
            (self._make_row("agent_a", task=0), {"reward": 1.0, **echoed}),
            (self._make_row("agent_a", task=1), {"reward": 0.0, NG_FAILURE_CLASS_KEY: "timeout", **echoed}),
        ]
        self._patch_common(monkeypatch, pairs)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, disable_aggregation=True))

        [scored] = self._read_jsonl(tmp_path / "output.jsonl")
        [failed] = self._read_jsonl(tmp_path / "output_failures.jsonl")
        assert scored["responses_create_params"] == request_with(DATA_URL)
        assert failed["responses_create_params"] == request_with(REFERENCE)

    async def test_a_kill_shaped_result_is_announced_though_it_is_written_nowhere(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        pairs = [
            (self._make_row("agent_a", task=0), {"reward": 1.0}),
            (self._make_row("agent_a", task=1), {"reward": 0.0, NG_NO_PERSIST_KEY: True}),
        ]
        self._patch_common(monkeypatch, pairs)

        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, disable_aggregation=True)
        )

        # Nothing about where it is written or counted changes: one row in the output, none in the sidecar.
        assert len(returned) == 1
        assert len(self._read_jsonl(tmp_path / "output.jsonl")) == 1
        assert self._read_jsonl(tmp_path / "output_failures.jsonl") == []
        output = capsys.readouterr()
        announced = [line for line in (output.out + output.err).splitlines() if "rollout not recorded" in line]
        assert len(announced) == 1
        assert "a resume verifies it again" in announced[0] and '"task_index": 1' in announced[0].replace("_ng_", "")

    @pytest.mark.parametrize(
        ("include_failure_class", "reported_failure_class", "expected_failure_class"),
        [
            (False, None, "kill_shaped"),
            (True, None, "kill_shaped"),
            (True, "", "kill_shaped"),
            (True, "worker_lost", "worker_lost"),
        ],
        ids=["absent", "null", "blank", "explicit"],
    )
    async def test_atif_no_persist_result_is_visible_in_failures_and_coverage(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        include_failure_class: bool,
        reported_failure_class: str | None,
        expected_failure_class: str,
    ) -> None:
        row = self._make_row("agent_a", task=0) | {
            ATIF_PROVENANCE_KEY: {
                "trajectory_id": "trajectory-1",
                "session_id": "session-1",
                "source_sha256": "0" * 64,
                "schema_version": "ATIF-v1.7",
                "projection_status": "complete",
            }
        }
        result = {"reward": 0.0, NG_NO_PERSIST_KEY: True}
        if include_failure_class:
            result[NG_FAILURE_CLASS_KEY] = reported_failure_class
        self._patch_common(monkeypatch, [(row, result)])
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._prepare_atif_payloads",
            lambda *_args, **_kwargs: [row],
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._guard_atif_preflight",
            AsyncMock(return_value=None),
        )
        config = RolloutReverificationConfig(
            input_format="atif",
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=None,
            atif_manifest_jsonl_fpath=str(tmp_path / "manifest.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
        )

        returned = await RolloutReverificationHelper().run_from_config(config)

        assert returned == []
        assert self._read_jsonl(tmp_path / "output.jsonl") == []
        [failed] = self._read_jsonl(tmp_path / "output_failures.jsonl")
        assert failed[NG_NO_PERSIST_KEY] is True
        assert failed[NG_FAILURE_CLASS_KEY] == expected_failure_class
        assert failed[TASK_INDEX_KEY_NAME] == 0
        assert failed[ROLLOUT_INDEX_KEY_NAME] == 0
        assert failed[AGENT_REF_KEY_NAME] == {"name": "agent_a"}
        assert failed[ATIF_PROVENANCE_KEY] == row[ATIF_PROVENANCE_KEY]
        output = capsys.readouterr().out
        assert f"1 {expected_failure_class} routed this run" in output
        assert "Metrics cover: 0 of 1 rollouts" in output

    async def test_results_sorted_by_task_and_rollout_index_before_aggregate_metrics(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Futures complete in reverse order; run_from_config must sort the results it passes to
        _call_aggregate_metrics into deterministic (task, rollout) order."""
        # futures arrive: task 2, then 1, then 0
        pairs = [
            (self._make_row("agent_a", task=2), {"reward": 0.2}),
            (self._make_row("agent_a", task=1), {"reward": 0.1}),
            (self._make_row("agent_a", task=0), {"reward": 0.0}),
        ]
        self._patch_common(monkeypatch, pairs)
        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)
        config = self._make_config(tmp_path)

        returned = await RolloutReverificationHelper().run_from_config(config)

        # all 3 successes are returned, sorted task 0 → 1 → 2 (despite arriving 2 → 1 → 0)
        assert len(returned) == 3
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1, 2]

        # aggregate metrics are computed over the main jsonl, sorted by (task, rollout);
        # the routing rows are aligned with them
        agg_results, agg_rows = agg_mock.call_args.args[0], agg_mock.call_args.args[1]
        assert [r[TASK_INDEX_KEY_NAME] for r in agg_results] == [0, 1, 2]
        assert len(agg_rows) == 3
        assert all(r[AGENT_REF_KEY_NAME] == {"name": "agent_a"} for r in agg_rows)

        # output file on disk is in arrival order (written as futures complete, before the sort)
        output_rows = self._read_jsonl(tmp_path / "output.jsonl")
        assert len(output_rows) == 3

    async def test_num_samples_in_parallel_positive_creates_semaphore_with_that_value(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A positive num_samples_in_parallel must create a Semaphore with that exact value."""
        pairs = [(self._make_row("agent_a", task=0), {"reward": 1.0})]
        captured_semaphore: list = []

        def capturing_run_verification(payloads, semaphore, timeout_s=None):
            captured_semaphore.append(semaphore)
            return []

        self._patch_common(monkeypatch, pairs)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._run_verification_payloads", capturing_run_verification
        )
        config = self._make_config(tmp_path, disable_aggregation=True, num_samples_in_parallel=3)

        await RolloutReverificationHelper().run_from_config(config)

        assert len(captured_semaphore) == 1
        assert isinstance(captured_semaphore[0], Semaphore)
        assert captured_semaphore[0]._value == 3

    async def test_num_samples_in_parallel_none_uses_unbounded_nullcontext(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """num_samples_in_parallel=None (default) must run unbounded — no Semaphore."""
        pairs = [(self._make_row("agent_a", task=0), {"reward": 1.0})]
        captured_semaphore: list = []

        def capturing_run_verification(payloads, semaphore, timeout_s=None):
            captured_semaphore.append(semaphore)
            return []

        self._patch_common(monkeypatch, pairs)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._run_verification_payloads", capturing_run_verification
        )
        config = self._make_config(tmp_path, disable_aggregation=True, num_samples_in_parallel=None)

        await RolloutReverificationHelper().run_from_config(config)

        assert len(captured_semaphore) == 1
        assert not isinstance(captured_semaphore[0], Semaphore)

    async def test_disable_aggregation_skips_aggregate_metrics_call(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """disable_aggregation=True must suppress _call_aggregate_metrics entirely.
        The output file must still be written normally."""
        pairs = [(self._make_row("agent_a", task=0), {"reward": 1.0})]
        self._patch_common(monkeypatch, pairs)
        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)
        config = self._make_config(tmp_path, disable_aggregation=True)

        returned = await RolloutReverificationHelper().run_from_config(config)

        agg_mock.assert_not_awaited()
        assert len(self._read_jsonl(tmp_path / "output.jsonl")) == 1
        # results are still returned even though aggregation was skipped
        assert len(returned) == 1
        assert returned[0][TASK_INDEX_KEY_NAME] == 0

    async def test_verify_timeout_seconds_reaches_both_the_verify_and_the_aggregate_calls(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        pairs = [(self._make_row("agent_a", task=0), {"reward": 1.0})]
        self._patch_common(monkeypatch, pairs)
        verify_inner = sys.modules["nemo_gym.eval.rollout_reverification"]._run_verification_payloads
        seen: dict = {}

        def spy(payloads, semaphore=None, timeout_s=None):
            seen["verify"] = timeout_s
            return verify_inner(payloads, semaphore)

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._run_verification_payloads", spy)
        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, verify_timeout_seconds=42))

        assert seen["verify"] == 42
        assert agg_mock.await_args.kwargs["timeout_s"] == 42

    async def test_multi_agent_multi_rs_routing_end_to_end(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Two agents backed by two different resource servers.
        Each agent's payloads must reach only its own RS on /verify, all four results
        must appear in the output file with the correct fields, and _call_aggregate_metrics
        must receive results for both agents."""
        pairs = [
            (self._make_row("agent_a", task=0), {"reward": 1.0}),
            (self._make_row("agent_a", task=1), {"reward": 0.8}),
            (self._make_row("agent_b", task=2), {"reward": 0.5}),
            (self._make_row("agent_b", task=3), {"reward": 0.3}),
        ]
        payloads = [row for row, _ in pairs]
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: payloads)

        # Wire _run_verification_payloads through its real impl so routing is exercised.
        # Patch the hooks it relies on instead.
        mock_client = MagicMock()
        mock_client.global_config_dict = {}
        verify_calls: list[tuple[str, dict]] = []

        async def capturing_post(server_name, url_path, json, **options):  # noqa: ARG001
            verify_calls.append((server_name, json))
            return MagicMock(headers={})

        mock_client.post = capturing_post
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: {"agent_a": "rs_a", "agent_b": "rs_b"},
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(side_effect=[{"reward": 1.0}, {"reward": 0.8}, {"reward": 0.5}, {"reward": 0.3}]),
        )

        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._guard_reverify_mode", AsyncMock(return_value=None))
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))
        config = self._make_config(tmp_path)

        returned = await RolloutReverificationHelper().run_from_config(config)

        # /verify called 4 times: 2 to rs_a, 2 to rs_b
        assert len(verify_calls) == 4
        rs_a_calls = [(s, j) for s, j in verify_calls if s == "rs_a"]
        rs_b_calls = [(s, j) for s, j in verify_calls if s == "rs_b"]
        assert len(rs_a_calls) == 2
        assert len(rs_b_calls) == 2

        # each RS only received payloads belonging to its own agent
        for _, payload in rs_a_calls:
            assert payload[AGENT_REF_KEY_NAME]["name"] == "agent_a"
        for _, payload in rs_b_calls:
            assert payload[AGENT_REF_KEY_NAME]["name"] == "agent_b"

        # output file: all 4 results, exact field set matches verify response + stamped metadata
        output_rows = self._read_jsonl(tmp_path / "output.jsonl")
        assert len(output_rows) == 4
        expected_keys = {"reward", TASK_INDEX_KEY_NAME, ROLLOUT_INDEX_KEY_NAME, AGENT_REF_KEY_NAME}
        for row in output_rows:
            assert set(row.keys()) == expected_keys

        # both agents present in what aggregate metrics receives
        agg_results = agg_mock.call_args.args[0]
        agent_names_in_agg = {r[AGENT_REF_KEY_NAME]["name"] for r in agg_results}
        assert agent_names_in_agg == {"agent_a", "agent_b"}

        # all 4 successes are returned, both agents represented
        assert len(returned) == 4
        assert {r[AGENT_REF_KEY_NAME]["name"] for r in returned} == {"agent_a", "agent_b"}
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1, 2, 3]


class TestRunFromConfigForceFlag:
    """Tests for the --force / unsafe_ prefix integration inside run_from_config."""

    def _make_config(self, tmp_path: Path, *, force: bool = False) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
            force=force,
        )

    def _patch_common(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        force_warning: str | None,
    ) -> None:
        row = {AGENT_REF_KEY_NAME: {"name": "agent_a"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        result = {"reward": 1.0}

        async def fake_future() -> tuple[dict, dict]:
            return row, result

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: [row])
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._guard_reverify_mode",
            AsyncMock(return_value=force_warning),
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._run_verification_payloads",
            lambda *_a, **_kw: [fake_future()],
        )
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._call_aggregate_metrics", AsyncMock(return_value=None)
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))

    async def test_no_unsafe_prefix_when_all_rs_stateless(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._patch_common(monkeypatch, force_warning=None)
        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))
        assert (tmp_path / "output.jsonl").exists()
        assert not (tmp_path / "unsafe_output.jsonl").exists()

    async def test_unsafe_prefix_applied_to_output_when_force_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        warning = (
            "WARNING: resource server(s) ['rs_a'] have reverify_mode=UNSUPPORTED. Output is prefixed with 'unsafe_'."
        )
        self._patch_common(monkeypatch, force_warning=warning)
        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, force=True))

        assert (tmp_path / "unsafe_output.jsonl").exists()
        assert not (tmp_path / "output.jsonl").exists()

    async def test_warning_printed_before_and_after_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        warning = (
            "WARNING: resource server(s) ['rs_a'] have reverify_mode=UNSUPPORTED. Output is prefixed with 'unsafe_'."
        )
        self._patch_common(monkeypatch, force_warning=warning)
        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, force=True))

        out = capsys.readouterr().out
        assert out.count(warning) == 2


class TestRunFromConfigVerifierSafety:
    """run_from_config checks every resources server a row can reach before it touches outputs or calls /verify."""

    @staticmethod
    def _mixed_config() -> dict:
        """An agent with a direct route to a stateless verifier, and an environment server stamping rows to another."""
        return {
            "safe": {"resources_servers": {"impl_safe": {}}},
            "stamped": {"resources_servers": {"impl_stamped": {}}},
            "agent_a": {"responses_api_agents": {"impl": {"resources_server": {"name": "safe"}}}},
            "stamped_episode": {
                "environment_servers": {
                    "single_agent_turn": {"resources_server": {"type": "resources_servers", "name": "stamped"}}
                }
            },
        }

    def _make_config(
        self, tmp_path: Path, *, force: bool = False, resume: bool = False
    ) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=True,
            overwrite=not resume,
            resume_from_cache=resume,
            force=force,
        )

    def _patch(self, monkeypatch: pytest.MonkeyPatch, config: dict, modes: dict[str, ReverifyMode]) -> list[str]:
        verified: list[str] = []
        row = {
            ENVIRONMENT_SERVER_STAMP_KEY_NAME: "stamped_episode",
            AGENT_REF_KEY_NAME: {"name": "agent_a"},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
        }
        mock_client = MagicMock()
        mock_client.global_config_dict = config

        async def fake_get(**kwargs: object) -> str:
            return kwargs["server_name"]

        async def mode_of(rs_name: str) -> ReverifyMode:
            return modes[rs_name]

        def fake_verify(payloads: list, *_a: object, **_kw: object) -> list:
            async def result(payload: dict) -> tuple[dict, dict]:
                return payload, {"reward": 1.0}

            verified.extend(_rs_for_row(payload, {}, config) for payload in payloads)
            return [result(payload) for payload in payloads]

        mock_client.get = fake_get
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_response_json", mode_of)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: [row])
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._run_verification_payloads", fake_verify)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))
        self._patch_selected_rows(monkeypatch, [{**row, "response": {}}])
        return verified

    async def test_unsupported_verifier_reached_by_a_stamp_is_refused_before_outputs_change(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verified = self._patch(
            monkeypatch,
            self._mixed_config(),
            {"safe": ReverifyMode.STATELESS, "stamped": ReverifyMode.UNSUPPORTED},
        )
        (tmp_path / "output.jsonl").write_text('{"kept": true}\n')

        with pytest.raises(ConfigError, match="stamped"):
            await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert verified == []
        assert (tmp_path / "output.jsonl").read_text() == '{"kept": true}\n'

    async def test_force_names_the_stamped_verifier_and_writes_unsafe_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        verified = self._patch(
            monkeypatch,
            self._mixed_config(),
            {"safe": ReverifyMode.STATELESS, "stamped": ReverifyMode.UNSUPPORTED},
        )

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, force=True))

        assert verified == ["stamped"]
        assert "['stamped']" in capsys.readouterr().out
        assert (tmp_path / "unsafe_output.jsonl").exists()
        assert not (tmp_path / "output.jsonl").exists()

    async def test_stateless_verifiers_reached_by_stamps_write_ordinary_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verified = self._patch(
            monkeypatch,
            self._mixed_config(),
            {"safe": ReverifyMode.STATELESS, "stamped": ReverifyMode.STATELESS},
        )

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert verified == ["stamped"]
        assert (tmp_path / "output.jsonl").exists()
        assert not (tmp_path / "unsafe_output.jsonl").exists()

    @staticmethod
    def _shared_agent_config() -> dict:
        """No agent routes: one agent paired with two stateless verifiers by two environment servers."""

        def pair(resources_server: str) -> dict:
            return {
                "environment_servers": {
                    "single_agent_turn": {
                        "agent_server": {"type": "responses_api_agents", "name": "shared_agent"},
                        "resources_server": {"type": "resources_servers", "name": resources_server},
                    }
                }
            }

        return {
            "first": {"resources_servers": {"impl_first": {}}},
            "second": {"resources_servers": {"impl_second": {}}},
            "shared_agent": {"responses_api_agents": {"impl": {"resources_server": None}}},
            "first_episode": pair("first"),
            "second_episode": pair("second"),
        }

    def _patch_selected_rows(self, monkeypatch: pytest.MonkeyPatch, rows: list[dict | InputRolloutPair]) -> None:
        pairs = [row if isinstance(row, InputRolloutPair) else InputRolloutPair(input={}, rollout=row) for row in rows]
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._yield_inputs_and_rollouts_paired", lambda *_a, **_kw: iter(pairs)
        )

    @pytest.mark.parametrize("with_direct_route", [False, True])
    async def test_unroutable_row_is_refused_before_outputs_change(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_direct_route: bool
    ) -> None:
        config = self._shared_agent_config()
        if with_direct_route:
            config["direct_agent"] = {"responses_api_agents": {"impl": {"resources_server": {"name": "first"}}}}
        modes = {"first": ReverifyMode.STATELESS, "second": ReverifyMode.STATELESS}
        verified = self._patch(monkeypatch, config, modes)
        unstamped = {AGENT_REF_KEY_NAME: {"name": "shared_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        self._patch_selected_rows(monkeypatch, [InputRolloutPair(input=unstamped, rollout={"response": {}})])
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: [unstamped])
        output = tmp_path / "output.jsonl"
        failures = failures_path_for(output)
        output.write_text('{"kept": "output"}\n')
        failures.write_text('{"kept": "failure"}\n')

        with pytest.raises(ConfigError, match="cannot find a resources server for row.*shared_agent"):
            await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert verified == []
        assert output.read_text() == '{"kept": "output"}\n'
        assert failures.read_text() == '{"kept": "failure"}\n'

    async def test_stamped_row_routes_when_no_agent_is_routed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        modes = {"first": ReverifyMode.STATELESS, "second": ReverifyMode.STATELESS}
        verified = self._patch(monkeypatch, self._shared_agent_config(), modes)
        stamped = {
            ENVIRONMENT_SERVER_STAMP_KEY_NAME: "second_episode",
            AGENT_REF_KEY_NAME: {"name": "shared_agent"},
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: 0,
        }
        self._patch_selected_rows(monkeypatch, [{**stamped, "response": {}}])
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", lambda *_a, **_kw: [stamped])

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert verified == ["second"]
        assert (tmp_path / "output.jsonl").exists()

    @pytest.mark.parametrize("cached_as", ["success", "terminal_failure"])
    async def test_resume_routes_only_the_rows_the_cache_leaves(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cached_as: str
    ) -> None:
        """A cached row is never verified again, so one that no longer routes (its environment server left the config)
        does not stop a resume. Payload preparation and its cache filter run for real."""
        modes = {"first": ReverifyMode.STATELESS, "second": ReverifyMode.STATELESS}
        prepare_payloads = sys.modules["nemo_gym.eval.rollout_reverification"]._prepare_payloads
        verified = self._patch(monkeypatch, self._shared_agent_config(), modes)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._prepare_payloads", prepare_payloads)
        cached = {AGENT_REF_KEY_NAME: {"name": "shared_agent"}, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        pending = {AGENT_REF_KEY_NAME: {"name": "shared_agent"}, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0}
        retired = {ENVIRONMENT_SERVER_STAMP_KEY_NAME: "retired_episode"}
        self._patch_selected_rows(
            monkeypatch,
            [
                InputRolloutPair(input=cached, rollout={"response": {}, **retired}),
                InputRolloutPair(
                    input=pending, rollout={"response": {}, ENVIRONMENT_SERVER_STAMP_KEY_NAME: "second_episode"}
                ),
            ],
        )
        if cached_as == "success":
            (tmp_path / "output.jsonl").write_bytes(orjson.dumps({**cached, **retired, "reward": 1.0}) + b"\n")
        else:
            (tmp_path / "output_failures.jsonl").write_bytes(
                orjson.dumps({**cached, **retired, NG_FAILURE_CLASS_KEY: "timeout_exceeded", NG_TERMINAL_KEY: True})
                + b"\n"
            )

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, resume=True))

        assert verified == ["second"]

    async def test_config_without_resources_servers_fails_before_outputs_change(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        verified = self._patch(monkeypatch, {"policy_model": {"responses_api_models": {"vllm_model": {}}}}, {})
        output = tmp_path / "output.jsonl"
        failures = failures_path_for(output)
        output.write_text('{"kept": "output"}\n')
        failures.write_text('{"kept": "failure"}\n')

        with pytest.raises(ConfigError, match="no resources server found"):
            await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, force=True))

        assert verified == []
        assert output.read_text() == '{"kept": "output"}\n'
        assert failures.read_text() == '{"kept": "failure"}\n'


class TestRunFromConfigResumeFromCache:
    """End-to-end resume behavior for run_from_config.

    _prepare_output_fpaths and _prepare_payloads run for real here; only the input file yield,
    path resolution, the verify dispatch, guard, and aggregate call are stubbed. This exercises
    the full resume path (preserve output, skip cached keys, append only the missing ones).
    """

    def _make_config(
        self,
        tmp_path: Path,
        *,
        resume_from_cache: bool,
        disable_aggregation: bool = True,
        overwrite: bool = False,
        **overrides: bool,
    ) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            disable_aggregation=disable_aggregation,
            resume_from_cache=resume_from_cache,
            overwrite=overwrite,
            **overrides,
        )

    def _row(self, agent: str, task: int, rollout: int = 0) -> dict:
        return {AGENT_REF_KEY_NAME: {"name": agent}, TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: rollout}

    def _patch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        pairs: list[InputRolloutPair],
        dispatched: list,
        result: dict | None = None,
    ) -> None:
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._yield_inputs_and_rollouts_paired", lambda *_a, **_kw: iter(pairs)
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))

        def fake_run(payloads, semaphore=None, timeout_s=None):
            dispatched.extend(payloads)

            async def fut(p: dict) -> tuple[dict, dict]:
                return p, dict(result or {"reward": 0.5})

            return [fut(p) for p in payloads]

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._run_verification_payloads", fake_run)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._guard_reverify_mode", AsyncMock(return_value=None))
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._call_aggregate_metrics", AsyncMock(return_value=None)
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)

    def _read_jsonl(self, path: Path) -> list[dict]:
        return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    @pytest.mark.parametrize("forward", [None, False, True])
    @pytest.mark.parametrize("resume", [False, True])
    async def test_reverification_config_controls_saved_evidence(self, tmp_path, monkeypatch, forward, resume):
        evidence = {"source": "opencode", "records": []}
        trajectory = {"turns": [], "invocations": []}
        pair = InputRolloutPair(
            input=self._row("agent_a", 0),
            rollout={"response": {"output": []}, "ng_trajectory": trajectory, "ng_agent_observations": evidence},
        )
        pair.rollout.update(is_looping=None)
        dispatched = []
        self._patch(monkeypatch, [pair], dispatched, result={"reward": 0.5, "is_looping": False})
        options = {} if forward is None else {"forward_agent_evidence": forward}
        config = self._make_config(tmp_path, resume_from_cache=resume, **options)
        assert config.forward_agent_evidence is bool(forward)
        await RolloutReverificationHelper().run_from_config(config)
        [payload] = dispatched
        assert payload["response"] == pair.rollout["response"]
        if forward:
            assert payload["ng_trajectory"] == trajectory
            assert payload["ng_agent_observations"] == evidence
        else:
            assert "ng_trajectory" not in payload
            assert "ng_agent_observations" not in payload
        assert pair.rollout["ng_trajectory"] == trajectory
        assert pair.rollout["ng_agent_observations"] == evidence
        [saved] = self._read_jsonl(tmp_path / "output.jsonl")
        assert saved["is_looping"] is None
        assert saved["reward"] == 0.5

    async def test_resume_preserves_prior_output_and_reruns_only_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out = tmp_path / "output.jsonl"
        # task 0 already completed by a prior run, with a distinctive reward
        out.write_bytes(orjson.dumps({**self._row("agent_a", 0), "reward": 1.0}) + b"\n")

        pairs = [
            InputRolloutPair(input=self._row("agent_a", 0), rollout={"response": {"o": 0}}),
            InputRolloutPair(input=self._row("agent_a", 1), rollout={"response": {"o": 1}}),
        ]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True)
        )

        # only the missing task (1) is re-verified
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [1]

        # The cached task-0 row appears in the file EXACTLY ONCE (append mode preserves it on disk;
        # the dispatch loop only writes newly-verified rows).
        rows = self._read_jsonl(out)
        assert len(rows) == 2
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1]
        assert [r[TASK_INDEX_KEY_NAME] for r in rows].count(0) == 1
        # the pre-existing task-0 row was preserved (reward 1.0, not overwritten by a fresh 0.5)
        task0 = next(r for r in rows if r[TASK_INDEX_KEY_NAME] == 0)
        assert task0["reward"] == 1.0

        # the returned set covers cached + new (full dataset), one row per key, sorted
        assert len(returned) == 2
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1]
        assert next(r for r in returned if r[TASK_INDEX_KEY_NAME] == 0)["reward"] == 1.0

    @pytest.mark.parametrize(("retry_terminal_timeouts", "expected_dispatch"), [(False, [0]), (True, [0, 1])])
    async def test_terminal_timeout_is_retried_on_resume_only_when_opted_in(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        retry_terminal_timeouts: bool,
        expected_dispatch: list[int],
    ) -> None:
        (tmp_path / "output_failures.jsonl").write_bytes(
            orjson.dumps({**self._row("agent_a", 1), NG_FAILURE_CLASS_KEY: "timeout_exceeded", NG_TERMINAL_KEY: True})
            + b"\n"
        )
        pairs = [InputRolloutPair(input=self._row("agent_a", t), rollout={"response": {}}) for t in range(2)]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)

        await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True, retry_terminal_timeouts=retry_terminal_timeouts)
        )

        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched) == expected_dispatch

    async def test_overwrite_without_resume_deletes_prior_output_and_reruns_everything(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out = tmp_path / "output.jsonl"
        out.write_bytes(orjson.dumps({**self._row("agent_a", 0), "reward": 1.0}) + b"\n")

        pairs = [
            InputRolloutPair(input=self._row("agent_a", 0), rollout={"response": {}}),
            InputRolloutPair(input=self._row("agent_a", 1), rollout={"response": {}}),
        ]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=False, overwrite=True)
        )

        # both tasks re-run (stale output was cleared first)
        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched) == [0, 1]
        rows = self._read_jsonl(out)
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1]
        # every row is a fresh 0.5 — the old reward 1.0 was discarded with the truncated file
        assert all(r["reward"] == 0.5 for r in rows)
        # exactly the 2 fresh rows are returned (no stale row lingering)
        assert len(returned) == 2
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1]
        assert all(r["reward"] == 0.5 for r in returned)

    async def test_fresh_run_refuses_to_clobber_existing_output_without_overwrite(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The safety guard end-to-end: a default (no resume, no overwrite) run raises on an existing file."""
        out = tmp_path / "output.jsonl"
        out.write_bytes(orjson.dumps({**self._row("agent_a", 0), "reward": 1.0}) + b"\n")

        pairs = [InputRolloutPair(input=self._row("agent_a", 0), rollout={"response": {}})]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)

        with pytest.raises(ConfigError, match="already exists"):
            await RolloutReverificationHelper().run_from_config(
                self._make_config(tmp_path, resume_from_cache=False, overwrite=False)
            )

        # nothing dispatched and the prior output is untouched
        assert dispatched == []
        assert self._read_jsonl(out)[0]["reward"] == 1.0

    async def test_resume_with_everything_cached_dispatches_nothing_and_leaves_output_intact(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        out = tmp_path / "output.jsonl"
        out.write_bytes(
            orjson.dumps({**self._row("agent_a", 0), "reward": 1.0})
            + b"\n"
            + orjson.dumps({**self._row("agent_a", 1), "reward": 0.0})
            + b"\n"
        )

        pairs = [
            InputRolloutPair(input=self._row("agent_a", 0), rollout={"response": {}}),
            InputRolloutPair(input=self._row("agent_a", 1), rollout={"response": {}}),
        ]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True)
        )

        # nothing left to run; no division-by-zero on an empty payload set
        assert dispatched == []
        # the cached rows are left intact on disk (aggregation would read them from here)
        rows = self._read_jsonl(out)
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1]
        # even with nothing re-verified, the return still covers the full cached dataset
        assert len(returned) == 2
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1]

    async def test_resume_aggregates_over_full_main_jsonl_not_just_new_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The core resume-metrics guarantee: aggregate metrics are computed over the full main
        jsonl (cached + newly re-verified), not just the re-verified remainder (regression guard
        for the partial-aggregation bug)."""
        out = tmp_path / "output.jsonl"
        # tasks 0 and 1 already done in a prior run
        out.write_bytes(
            orjson.dumps({**self._row("agent_a", 0), "reward": 1.0})
            + b"\n"
            + orjson.dumps({**self._row("agent_a", 1), "reward": 1.0})
            + b"\n"
        )

        pairs = [InputRolloutPair(input=self._row("agent_a", t), rollout={"response": {}}) for t in range(3)]
        dispatched: list = []
        self._patch(monkeypatch, pairs, dispatched)
        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)

        await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True, disable_aggregation=False)
        )

        # only task 2 was re-verified...
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [2]
        # ...but aggregate metrics still see all three (cached 0,1 + fresh 2), read from the file
        agg_results, agg_rows = agg_mock.call_args.args[0], agg_mock.call_args.args[1]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in agg_results) == [0, 1, 2]
        assert len(agg_rows) == 3
        assert all(r[AGENT_REF_KEY_NAME] == {"name": "agent_a"} for r in agg_rows)


class TestResumeOfOutputCachedWithoutIdentityStamps:
    """A resume of output written before reverification kept collection's identity stamps groups as a fresh run.

    Real input, rollout and output files; the input join, cache drop, output loading and _call_aggregate_metrics
    grouping run for real. Only the /verify dispatch, the reverify-mode guard, exporters and the resources server
    behind /aggregate_metrics are stubbed. Each test reads the partition aggregation sends.
    """

    _STAMP = {"_ng_environment_server": "env_a", "_ng_result_type": "legacy_agent"}

    def _key(self, task: int) -> dict:
        return {TASK_INDEX_KEY_NAME: task, ROLLOUT_INDEX_KEY_NAME: 0}

    def _write(self, path: Path, rows: list[dict]) -> None:
        path.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))

    def _fixture(self, tmp_path: Path, *, source_stamp: dict, cached_tasks: list[int], drop_source: int | None = None):
        agent = {AGENT_REF_KEY_NAME: {"name": "agent_a"}}
        self._write(tmp_path / "inputs.jsonl", [self._key(t) | agent | {"question": f"q{t}"} for t in range(4)])
        self._write(
            tmp_path / "rollouts.jsonl",
            [
                self._key(t) | agent | source_stamp | {"response": {"output": f"answer {t}"}, "reward": 0.0}
                for t in range(4)
                if t != drop_source
            ],
        )
        # As a reverification before the identity fix wrote them: agent_ref and keys, no identity stamps.
        cached = [self._key(t) | agent | {"reward": 1.0} for t in cached_tasks]
        if cached:
            self._write(tmp_path / "output.jsonl", cached)
        return cached

    def _patch(self, monkeypatch: pytest.MonkeyPatch, dispatched: list, posted: list) -> None:
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._guard_reverify_mode", AsyncMock(return_value=None))
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)

        def fake_run(payloads, semaphore=None, timeout_s=None):
            dispatched.extend(p[TASK_INDEX_KEY_NAME] for p in payloads)

            async def fut(p: dict) -> tuple[dict, dict]:
                return p, {"reward": 0.5}

            return [fut(p) for p in payloads]

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._run_verification_payloads", fake_run)
        client = MagicMock(global_config_dict={})

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted.append(sorted(r[TASK_INDEX_KEY_NAME] for r in json.verify_responses))
            return MagicMock()

        client.post = capture_post
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: client)
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: {"agent_a": "rs_a"},
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(return_value={"agent_metrics": {}, "key_metrics": {}, "group_level_metrics": []}),
        )

    def _config(self, tmp_path: Path, *, resume: bool, **overrides: bool) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / "output.jsonl"),
            resume_from_cache=resume,
            **overrides,
        )

    async def test_cached_rows_take_their_source_stamps_and_group_with_the_new_rows(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cached = self._fixture(tmp_path, source_stamp=self._STAMP, cached_tasks=[0, 1])
        on_disk = (tmp_path / "output.jsonl").read_bytes()
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)

        returned = await RolloutReverificationHelper().run_from_config(self._config(tmp_path, resume=True))

        assert dispatched == [2, 3]
        assert posted == [[0, 1, 2, 3]]  # one group of four, as a fresh reverification
        assert {(r["_ng_environment_server"], r["_ng_result_type"]) for r in returned} == {("env_a", "legacy_agent")}
        # The cached rows keep their verdicts, and the file keeps its bytes: only the new rows were appended.
        assert [r["reward"] for r in returned] == [1.0, 1.0, 0.5, 0.5]
        assert (tmp_path / "output.jsonl").read_bytes().startswith(on_disk)
        assert [orjson.loads(line) for line in on_disk.splitlines()] == cached

    async def test_append_recovers_cached_identity_from_the_failures_sidecar(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cached = self._fixture(tmp_path, source_stamp=self._STAMP, cached_tasks=[0, 1])
        cached[1]["verdict"] = "cached-correct"
        self._write(tmp_path / "output.jsonl", cached)
        producing = [orjson.loads(line) for line in (tmp_path / "rollouts.jsonl").read_bytes().splitlines()]
        self._write(tmp_path / "rollouts.jsonl", producing[:1])
        self._write(
            tmp_path / "rollouts_failures.jsonl",
            [row | {NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS} for row in producing[1:]],
        )
        source_bytes = {name: (tmp_path / name).read_bytes() for name in ("rollouts.jsonl", "rollouts_failures.jsonl")}
        on_disk = (tmp_path / "output.jsonl").read_bytes()
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)

        returned = await RolloutReverificationHelper().run_from_config(
            self._config(tmp_path, resume=True, judge_failed_only=True, append=True)
        )

        assert dispatched == [2, 3]
        assert posted == [[0, 1, 2, 3]]
        assert returned[:2] == [row | self._STAMP for row in cached]
        assert {(r["_ng_environment_server"], r["_ng_result_type"]) for r in returned} == {("env_a", "legacy_agent")}
        assert [r["reward"] for r in returned] == [1.0, 1.0, 0.5, 0.5]
        assert (tmp_path / "output.jsonl").read_bytes().startswith(on_disk)
        assert [orjson.loads(line) for line in on_disk.splitlines()] == cached
        assert {name: (tmp_path / name).read_bytes() for name in source_bytes} == source_bytes

    async def test_a_fresh_reverification_groups_the_same_way(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._fixture(tmp_path, source_stamp=self._STAMP, cached_tasks=[])
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)

        returned = await RolloutReverificationHelper().run_from_config(self._config(tmp_path, resume=False))

        assert dispatched == [0, 1, 2, 3] and posted == [[0, 1, 2, 3]]
        assert {r["_ng_environment_server"] for r in returned} == {"env_a"}

    async def test_no_stamp_is_invented_when_the_source_has_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Rollouts collected before collection stamped Environment Servers group by agent, cached or new."""
        self._fixture(tmp_path, source_stamp={}, cached_tasks=[0, 1])
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)

        returned = await RolloutReverificationHelper().run_from_config(self._config(tmp_path, resume=True))

        assert posted == [[0, 1, 2, 3]]
        assert not any("_ng_environment_server" in r or "_ng_result_type" in r for r in returned)

    async def test_a_cached_row_without_a_source_rollout_stops_before_export_and_aggregation(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """No identity is guessed and no split group is aggregated: the run stops with the remedy, and the output
        keeps every row with its verdict."""
        cached = self._fixture(tmp_path, source_stamp=self._STAMP, cached_tasks=[0, 1], drop_source=0)
        on_disk = (tmp_path / "output.jsonl").read_bytes()
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)
        upload, metrics = MagicMock(), MagicMock()
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", lambda: [MagicMock()])
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.export_rollouts", upload)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.export_metrics", metrics)

        with pytest.raises(ConfigError, match=r"1 cached row\(s\).*\(0, 0\).*resume_from_cache=false"):
            await RolloutReverificationHelper().run_from_config(
                self._config(tmp_path, resume=True, upload_rollouts=True)
            )

        assert posted == [] and not upload.called and not metrics.called
        assert dispatched == [2, 3]
        rows = [orjson.loads(line) for line in (tmp_path / "output.jsonl").read_bytes().splitlines()]
        assert (tmp_path / "output.jsonl").read_bytes().startswith(on_disk) and rows[:2] == cached
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2, 3]

    async def test_cached_rows_without_any_stamp_still_aggregate_when_a_source_rollout_is_gone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An unstamped run stays one group by agent even if a source rollout is gone: nothing to split."""
        self._fixture(tmp_path, source_stamp={}, cached_tasks=[0, 1], drop_source=0)
        dispatched, posted = [], []
        self._patch(monkeypatch, dispatched, posted)

        returned = await RolloutReverificationHelper().run_from_config(self._config(tmp_path, resume=True))

        assert posted == [[0, 1, 2, 3]]
        assert not any("_ng_environment_server" in r for r in returned)


class TestRunFromConfigJudgeFailedOnly:
    """Smoke test: the whole `gym eval reverify --judge-failed-only` recovery path end to end.

    Fast and fully mocked (no marker, no live server): only the network dispatch, aggregate call,
    reverify-mode guard, wandb, and path resolution are stubbed. The recovery logic under test —
    seeding successes, deriving + reading the failures sidecar, the judge-failure predicate, the
    cache-drop dedup, and aggregation over the union — all runs for real off tmp_path fixtures.
    """

    def _make_config(
        self,
        tmp_path: Path,
        *,
        resume_from_cache: bool = False,
        disable_aggregation: bool = True,
        overwrite: bool = False,
        append: bool = False,
        output_name: str = "recovered.jsonl",
        **overrides: bool,
    ) -> RolloutReverificationConfig:
        return RolloutReverificationConfig(
            materialized_inputs_jsonl_fpath=str(tmp_path / "inputs.jsonl"),
            rollouts_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            output_jsonl_fpath=str(tmp_path / output_name),
            judge_failed_only=True,
            disable_aggregation=disable_aggregation,
            resume_from_cache=resume_from_cache,
            overwrite=overwrite,
            append=append,
            **overrides,
        )

    def _mat(self, task: int, rollout: int = 0, agent: str = "agent_a") -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": agent},
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "question": f"q{task}",
            "responses_create_params": {"input": f"prompt {task}"},
        }

    def _success(self, task: int, rollout: int = 0, agent: str = "agent_a", reward: float = 1.0) -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": agent},
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "response": {"o": task},
            "reward": reward,
            "verdict": "correct",
        }

    def _failure(
        self, task: int, rollout: int = 0, agent: str = "agent_a", failure_class: str = JUDGE_FAILED_FAILURE_CLASS
    ) -> dict:
        return {
            AGENT_REF_KEY_NAME: {"name": agent},
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: rollout,
            "response": {"o": task},
            "reward": 0.0,
            NG_FAILURE_CLASS_KEY: failure_class,
        }

    def _write(self, path: Path, rows: list) -> None:
        path.write_bytes(b"\n".join(orjson.dumps(r) for r in rows) + b"\n" if rows else b"")

    def _setup_fixture(self, tmp_path: Path, materialized: list, successes: list, failures: list) -> None:
        self._write(tmp_path / "inputs.jsonl", materialized)
        self._write(tmp_path / "rollouts.jsonl", successes)
        # the failures sidecar sits next to rollouts.jsonl (failures_path_for convention)
        self._write(tmp_path / "rollouts_failures.jsonl", failures)

    def _patch_with_result(self, monkeypatch: pytest.MonkeyPatch, dispatched: list, result_fn):
        """Stub the dispatch/guard/aggregate delegates; result_fn(payload) chooses each row's /verify
        result (so a test can make some rows re-fail on a first pass)."""
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._resolve_under_cwd_or_install", lambda p: Path(p))

        def fake_run(payloads, semaphore=None, timeout_s=None):
            dispatched.extend(payloads)

            async def fut(p: dict) -> tuple[dict, dict]:
                return p, dict(result_fn(p))

            return [fut(p) for p in payloads]

        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._run_verification_payloads", fake_run)
        # Recovery skips the reverify-mode guard entirely; stub it so we can assert it is never awaited.
        guard_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._guard_reverify_mode", guard_mock)
        agg_mock = AsyncMock(return_value=None)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification._call_aggregate_metrics", agg_mock)
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.get_exporters", list)
        return guard_mock, agg_mock

    def _patch(self, monkeypatch: pytest.MonkeyPatch, dispatched: list, recovered_reward: float = 0.9):
        return self._patch_with_result(
            monkeypatch, dispatched, lambda _p: {"reward": recovered_reward, "verdict": "correct"}
        )

    def _read_jsonl(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    async def test_recovered_and_carried_rows_preserve_collection_identity(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Aggregation groups by the Environment Server stamp, so a recovered row must keep it as a carried one does."""
        stamp = {
            "_ng_environment_server": "env_a",
            "_ng_result_type": "legacy_agent",
            "_ng_run_id": "source-run",
            "_ng_attempt_index": 2,
        }
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0) | stamp],
            failures=[self._failure(1) | stamp, self._failure(2) | stamp],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        rows = self._read_jsonl(tmp_path / "recovered.jsonl")
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2]
        assert {(r["_ng_environment_server"], r["_ng_result_type"]) for r in rows} == {("env_a", "legacy_agent")}
        assert {rollout_run_key(r) for r in rows} == {"env_a"}
        assert {(r["_ng_run_id"], r["_ng_attempt_index"]) for r in rows} == {("source-run", 2)}

    async def test_recovers_only_judge_failed_rows_and_merges_with_successes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(4)],
            successes=[self._success(0), self._success(1)],
            failures=[self._failure(2), self._failure(3)],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        # only the two judge-failed keys are re-verified; the two successes are not
        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched) == [2, 3]

        rows = self._read_jsonl(tmp_path / "recovered.jsonl")
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2, 3]
        # seeded successes kept their original reward; recovered rows carry the fresh reward and are no
        # longer tagged as failures
        by_task = {r[TASK_INDEX_KEY_NAME]: r for r in rows}
        assert by_task[0]["reward"] == 1.0 and by_task[1]["reward"] == 1.0
        assert by_task[2]["reward"] == 0.9 and by_task[3]["reward"] == 0.9
        assert all(NG_FAILURE_CLASS_KEY not in by_task[t] for t in (2, 3))

        # the returned union covers all four, sorted
        assert [r[TASK_INDEX_KEY_NAME] for r in returned] == [0, 1, 2, 3]

        # recovery does not apply the reverify-mode guard's outcome (the guard early-returns None for
        # judge_failed_only), so the output is un-prefixed (no `unsafe_`), regardless of RS mode
        assert (tmp_path / "recovered.jsonl").exists()
        assert not (tmp_path / "unsafe_recovered.jsonl").exists()

    @pytest.mark.parametrize(
        "omitted",
        [
            pytest.param({NG_FAILURE_CLASS_KEY: "kill_shaped"}, id="killed"),
            pytest.param({NG_FAILURE_CLASS_KEY: "cancelled", NG_DISPATCH_DRAINED_KEY: True}, id="never-started"),
            pytest.param({NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS}, id="judge-class"),
            pytest.param({NG_FAILURE_CLASS_KEY: "kill_shaped", "stage_index": 1}, id="multi-stage"),
        ],
    )
    async def test_rows_for_rollouts_with_no_result_are_not_recovered(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, omitted: dict
    ) -> None:
        """A `record_omitted_rollouts` sidecar row has no response to judge, so recovery neither re-verifies it nor
        refuses the run because of its stage."""
        omitted_row = {
            TASK_INDEX_KEY_NAME: 1,
            ROLLOUT_INDEX_KEY_NAME: 0,
            NG_NO_PERSIST_KEY: True,
            NG_OMITTED_ROLLOUT_KEY: True,
            **omitted,
        }
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0)],
            failures=[omitted_row, self._failure(2)],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [2]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in self._read_jsonl(tmp_path / "recovered.jsonl")) == [0, 2]

    async def test_rejects_multistage_rows_before_writing_anything(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The multi-stage check runs before the output is created or successes are seeded."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(2)],
            successes=[self._success(0)],
            failures=[{**self._failure(1), "stage_index": 1}],
        )
        failures = tmp_path / "rollouts_failures.jsonl"
        failures.write_bytes(b"\n \t\n" + failures.read_bytes())
        before = {name: (tmp_path / name).read_bytes() for name in ("rollouts.jsonl", "rollouts_failures.jsonl")}
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        with pytest.raises(ConfigError, match="does not support multi-stage rows"):
            await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert dispatched == []
        assert {name: (tmp_path / name).read_bytes() for name in before} == before
        assert not (tmp_path / "recovered.jsonl").exists()
        assert not (tmp_path / "recovered_failures.jsonl").exists()

    def test_staged_rows_in_the_rollouts_file_are_ignored(self, tmp_path: Path) -> None:
        staged_success = {**self._success(0), "stage_index": 1}
        self._setup_fixture(tmp_path, materialized=[], successes=[staged_success], failures=[])

        # Recovery reads only the sidecar.
        _reject_multistage_recovery_source(tmp_path / "rollouts.jsonl")

    async def test_prints_two_sources_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(0)],
            successes=[],
            failures=[self._failure(0)],
        )
        self._patch(monkeypatch, [])

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert _RECOVERY_TWO_SOURCES_WARNING in capsys.readouterr().out

    async def test_non_judge_failures_are_not_recovered(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0)],
            failures=[self._failure(1), self._failure(2, failure_class="timeout_exceeded")],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        # only the judge failure (task 1) is re-verified; the timeout failure (task 2) is skipped
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [1]
        rows = self._read_jsonl(tmp_path / "recovered.jsonl")
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1]

    async def test_aggregates_over_the_union_of_successes_and_recovered(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0)],
            failures=[self._failure(1), self._failure(2)],
        )
        dispatched: list = []
        _, agg_mock = self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, disable_aggregation=False))

        # only the two failures were re-verified...
        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched) == [1, 2]
        # ...but aggregation covers the full union (seeded success 0 + recovered 1,2)
        agg_results = agg_mock.call_args.args[0]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in agg_results) == [0, 1, 2]

    async def test_empty_successes_recovers_all_failures(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Fully-failed run: no successes to seed, every judge-failed row is recovered."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[],
            failures=[self._failure(t) for t in range(3)],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched) == [0, 1, 2]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in returned) == [0, 1, 2]

    async def test_key_present_in_both_successes_and_failures_is_not_reverified(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A key that already succeeded is seeded once and skipped by the cache-drop dedup."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(0), self._mat(1)],
            successes=[self._success(0, reward=1.0)],
            failures=[self._failure(0), self._failure(1)],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        # task 0 already succeeded → not re-verified; only task 1 is
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [1]
        rows = self._read_jsonl(tmp_path / "recovered.jsonl")
        assert [r[TASK_INDEX_KEY_NAME] for r in rows].count(0) == 1
        task0 = next(r for r in rows if r[TASK_INDEX_KEY_NAME] == 0)
        assert task0["reward"] == 1.0  # the seeded success, not a fresh re-verification

    @pytest.mark.parametrize("case", ["writes", "stops before writing", "nothing left"])
    async def test_drops_the_shard_list_of_its_output_once_it_writes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
    ) -> None:
        """A resume that fails before writing, or has nothing left to write, leaves the merged rows, and the shards
        listed for them, as they were."""
        out = tmp_path / "recovered.jsonl"
        recovered = [{**self._success(1), "reward": 0.9}] if case == "nothing left" else []
        self._write(out, [self._success(0), *recovered])
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(2)],
            successes=[self._success(0)],
            failures=[self._failure(1)],
        )
        if case == "stops before writing":
            (tmp_path / "inputs.jsonl").unlink()
        aggregation_sources_path_for(out).write_text("{}")
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        run = RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, resume_from_cache=True))
        if case == "stops before writing":
            with pytest.raises(FileNotFoundError):
                await run
        else:
            await run

        assert len(dispatched) == (1 if case == "writes" else 0)
        assert aggregation_sources_path_for(out).exists() is (case != "writes")

    async def test_resume_does_not_reseed_and_reverifies_only_still_failing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # a prior recovery invocation already produced this output (seeded success 0 + recovered 1)
        out = tmp_path / "recovered.jsonl"
        out.write_bytes(
            orjson.dumps(self._success(0, reward=1.0))
            + b"\n"
            + orjson.dumps({**self._success(1), "reward": 0.9})
            + b"\n"
        )
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0)],
            failures=[self._failure(1), self._failure(2)],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path, resume_from_cache=True))

        # tasks 0 (seeded) and 1 (already recovered) are cached; only task 2 still needs re-verifying
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [2]
        rows = self._read_jsonl(out)
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2]
        # no re-seed: task 0 appears exactly once
        assert [r[TASK_INDEX_KEY_NAME] for r in rows].count(0) == 1

    async def test_resume_as_first_invocation_still_seeds_successes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """--resume on the FIRST recovery call (no prior seeded output) must still seed the successes,
        so the aggregate covers the full population — not just the recovered rows."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0), self._success(1)],
            failures=[self._failure(2)],
        )
        dispatched: list = []
        _, agg_mock = self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True, disable_aggregation=False)
        )

        # only the judge failure is re-verified...
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [2]
        # ...but the successes were seeded despite --resume, so output + aggregate cover all three
        rows = self._read_jsonl(tmp_path / "recovered.jsonl")
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in agg_mock.call_args.args[0]) == [0, 1, 2]

    async def test_no_judge_failed_rows_warns_and_recovers_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        """A sidecar with only non-judge failures re-verifies nothing and prints a clear warning
        (guards the silent no-op)."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(0), self._mat(1)],
            successes=[self._success(0)],
            failures=[self._failure(1, failure_class="timeout_exceeded")],
        )
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        assert dispatched == []
        assert "Nothing to be re-verified" in capsys.readouterr().out
        # the seeded success is still present
        assert [r[TASK_INDEX_KEY_NAME] for r in self._read_jsonl(tmp_path / "recovered.jsonl")] == [0]

    async def test_append_adds_recovered_rows_to_existing_output_without_seeding(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """--append: the recovered judge-failure results are appended to an existing --output that already
        holds the successes; the successes are NOT re-seeded and the file is not cleared."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(3)],
            successes=[self._success(0), self._success(1)],
            failures=[self._failure(2)],
        )
        # --output is an existing file that already holds the two successes (e.g. the run's rollouts file).
        out = tmp_path / "merged.jsonl"
        self._write(out, [self._success(0), self._success(1)])
        dispatched: list = []
        self._patch(monkeypatch, dispatched)

        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, append=True, output_name="merged.jsonl")
        )

        # only the judge failure is re-verified and appended; nothing is re-seeded or cleared
        assert [p[TASK_INDEX_KEY_NAME] for p in dispatched] == [2]
        rows = self._read_jsonl(out)
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1, 2]
        assert [r[TASK_INDEX_KEY_NAME] for r in rows].count(0) == 1  # not re-seeded
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in returned) == [0, 1, 2]

    async def test_append_is_idempotent_on_rerun(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Re-running --append must not duplicate already-recovered rows (cache-drop against the output)."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(0), self._mat(1)],
            successes=[self._success(0)],
            failures=[self._failure(1)],
        )
        out = tmp_path / "merged.jsonl"
        self._write(out, [self._success(0)])
        cfg = self._make_config(tmp_path, append=True, output_name="merged.jsonl")

        self._patch(monkeypatch, [])
        await RolloutReverificationHelper().run_from_config(cfg)
        # second identical append run
        dispatched2: list = []
        self._patch(monkeypatch, dispatched2)
        await RolloutReverificationHelper().run_from_config(cfg)

        assert dispatched2 == []  # task 1 already recovered → nothing re-verified
        rows = self._read_jsonl(out)
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in rows) == [0, 1]
        assert [r[TASK_INDEX_KEY_NAME] for r in rows].count(1) == 1  # not duplicated

    async def test_missing_failures_sidecar_raises(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # inputs + successes exist, but no rollouts_failures.jsonl sidecar → recovery has nothing to read
        self._write(tmp_path / "inputs.jsonl", [self._mat(0)])
        self._write(tmp_path / "rollouts.jsonl", [self._success(0)])
        self._patch(monkeypatch, [])

        with pytest.raises(FileNotFoundError, match="rollouts_failures.jsonl"):
            await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

    async def test_resume_incrementally_recovers_judge_failures_across_invocations(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """--judge-failed-only + --resume: a first pass recovers some judge failures while others re-fail;
        a second --resume pass re-verifies ONLY the still-failing ones and completes the population.

        The resume cache is the OUTPUT file (`recovered.jsonl` / `recovered_failures.jsonl`) — a different
        name than the original --rollouts / auto-derived source sidecar — keyed on (task, rollout)."""
        self._setup_fixture(
            tmp_path,
            materialized=[self._mat(t) for t in range(4)],
            successes=[self._success(0)],
            failures=[self._failure(1), self._failure(2), self._failure(3)],
        )

        # First pass: task 1 recovers; tasks 2 & 3 hit the judge again → routed to the reverify sidecar.
        def first_pass(payload: dict) -> dict:
            if payload[TASK_INDEX_KEY_NAME] == 1:
                return {"reward": 1.0, "verdict": "correct"}
            # The verifier itself routes the failed judge call to the sidecar.
            return {"reward": 0.0, NG_FAILURE_CLASS_KEY: JUDGE_FAILED_FAILURE_CLASS}

        dispatched1: list = []
        self._patch_with_result(monkeypatch, dispatched1, first_pass)
        await RolloutReverificationHelper().run_from_config(self._make_config(tmp_path))

        # all three judge failures were attempted; output has seeded 0 + recovered 1; 2,3 in the sidecar
        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched1) == [1, 2, 3]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in self._read_jsonl(tmp_path / "recovered.jsonl")) == [0, 1]
        first_failures = self._read_jsonl(tmp_path / "recovered_failures.jsonl")
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in first_failures) == [2, 3]
        assert {r[NG_FAILURE_CLASS_KEY] for r in first_failures} == {JUDGE_FAILED_FAILURE_CLASS}

        # Second pass (--resume): only the still-failing 2,3 are retried (0,1 are cached in the output),
        # and now succeed.
        dispatched2: list = []
        self._patch_with_result(monkeypatch, dispatched2, lambda _p: {"reward": 1.0, "verdict": "correct"})
        returned = await RolloutReverificationHelper().run_from_config(
            self._make_config(tmp_path, resume_from_cache=True)
        )

        assert sorted(p[TASK_INDEX_KEY_NAME] for p in dispatched2) == [2, 3]
        assert sorted(r[TASK_INDEX_KEY_NAME] for r in returned) == [0, 1, 2, 3]
        # task 0 seeded exactly once across both invocations (idempotent seeding)
        assert [r[TASK_INDEX_KEY_NAME] for r in self._read_jsonl(tmp_path / "recovered.jsonl")].count(0) == 1


class TestVerifyAggregationRoutingConsistency:
    """Aggregation must route each result with the SAME resolver as /verify (_rs_for_row):
    a remapped row must not be verified by one server and aggregated by another."""

    def test_load_reverified_results_retains_task_source(self, tmp_path: Path) -> None:
        out = tmp_path / "out.jsonl"
        out.write_bytes(
            orjson.dumps(
                {
                    AGENT_REF_KEY_NAME: {"name": "a"},
                    TASK_SOURCE_KEY_NAME: "math_rs",
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                }
            )
            + b"\n"
        )
        _, rows = _load_reverified_results(out)
        assert rows == [{AGENT_REF_KEY_NAME: {"name": "a"}, TASK_SOURCE_KEY_NAME: "math_rs"}]

    async def test_aggregation_routes_by_task_source_like_verify(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A row whose task_source names an RS aggregates on THAT server, not on the one the
        agent's config edge points at (which is where the old grouping sent it)."""
        rows = [
            {
                AGENT_REF_KEY_NAME: {"name": "agent_a"},
                TASK_SOURCE_KEY_NAME: "math_rs",
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
            }
        ]
        results = [{"reward": 1.0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}]

        posted: list[str] = []

        async def capture_post(server_name, url_path, json, **options):  # noqa: ARG001
            posted.append(server_name)
            return MagicMock()

        mock_client = MagicMock()
        # task_source 'math_rs' resolves to an RS instance in the merged config...
        mock_client.global_config_dict = {"math_rs": {"resources_servers": {"impl": {}}}}
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.setup_server_client", lambda: mock_client)
        # ...while agent_a's config edge points somewhere else entirely.
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification._build_agent_to_resources_server_mapping",
            lambda _: {"agent_a": "other_rs"},
        )
        monkeypatch.setattr("nemo_gym.eval.rollout_reverification.raise_for_status", AsyncMock())
        monkeypatch.setattr(
            "nemo_gym.eval.rollout_reverification.get_response_json",
            AsyncMock(return_value={"agent_metrics": {}, "key_metrics": {}, "group_level_metrics": []}),
        )
        mock_client.post = capture_post

        await _call_aggregate_metrics(results, rows, tmp_path / "out.jsonl")

        assert posted == ["math_rs"]
