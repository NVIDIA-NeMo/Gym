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
import difflib
import logging
import re
import sys
import textwrap
import threading
from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from difflib import get_close_matches
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from ipaddress import ip_address
from os import environ, getenv
from pathlib import Path
from platform import python_version
from random import randint
from socket import AF_INET, SOCK_DGRAM, gethostbyname, gethostname, socket
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Type

import hydra
import rich
from omegaconf import MISSING, DictConfig, ListConfig, OmegaConf, open_dict
from omegaconf.errors import InterpolationResolutionError
from openai import __version__ as openai_version
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from nemo_gym import CACHE_DIR, RESULTS_DIR, WORKING_DIR, _resolve_under_cwd_or_install, component_search_roots
from nemo_gym.artifacts.exporters import setup_exporters
from nemo_gym.config.config_types import (
    AgentCompositionError,
    AgentWithoutEnvironmentServerError,
    AlmostServerError,
    AmbiguousAgentRenameError,
    AmbiguousResourcesRenameError,
    BaseServerConfig,
    ConfigError,
    ConfigInterpolationError,
    ConfigMissingValuesError,
    ConfigPathNotFoundError,
    HeadServerConfigMalformedError,
    InheritCycleError,
    InheritPathNotFoundError,
    MalformedConfigPathsError,
    NoServerInstancesError,
    ServerInstanceConfig,
    ServerRefNotFoundError,
    UnsupportedAgentOverrideError,
    UnsupportedAgentPairingError,
    UnsupportedModelPairingError,
    is_almost_server,
    is_server_ref,
    maybe_get_server_instance_config,
)
from nemo_gym.config.secret_utils import recursively_hide_secrets
from nemo_gym.sandbox.providers.registry import plugin_distributions
from nemo_gym.server_runtime._checkpoint.settings import CHECKPOINT_BLOCK
from nemo_gym.telemetry.setup import (
    TELEMETRY_KEY_NAME,
    configure_telemetry_env,
    installed_requirement,
    server_venv_requirements,
    telemetry_config_from_global_config,
)


logger = logging.getLogger(__name__)


def _installed_version(distribution: str) -> Optional[str]:
    """The installed version of a distribution, or None when it isn't installed."""
    try:
        return distribution_version(distribution)
    except PackageNotFoundError:
        return None


# None when Ray isn't installed. Gym imports Ray only in processes that use it.
ray_version = _installed_version("ray")

_GLOBAL_CONFIG_DICT = None
_SCOPED_GLOBAL_CONFIG_LOCK = threading.RLock()
NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME = "NEMO_GYM_CONFIG_DICT"
# Names a file that holds the config, for a config too long for an environment variable.
NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME = "NEMO_GYM_CONFIG_DICT_FILE"
# Linux refuses to start a process ("Argument list too long") when one environment variable is longer than 32
# memory pages, which is 128 KiB with 4 KiB pages, the smallest page size. A config near that length reaches a
# server in a file.
MAX_CONFIG_DICT_ENV_BYTES = 120 * 1024
NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME = "NEMO_GYM_CONFIG_PATH"
CONFIG_PATHS_KEY_NAME = "config_paths"
ENTRYPOINT_KEY_NAME = "entrypoint"
DEFAULT_HOST_KEY_NAME = "default_host"
HEAD_SERVER_KEY_NAME = "head_server"
DISALLOWED_PORTS_KEY_NAME = "disallowed_ports"
HEAD_SERVER_DEPS_KEY_NAME = "head_server_deps"
HEAD_SERVER_CONSTRAINTS_KEY_NAME = "head_server_constraints"
# true: the head server's /global_config_dict_yaml keeps credential values (api keys, passwords, *_token). By default
# it masks them: anything on the head server's network (an agent sandbox sharing its loopback) can read that route,
# and Gym-launched servers get the unmasked config from their environment instead.
HEAD_SERVER_SERVE_CREDENTIALS_KEY_NAME = "head_server_serve_credentials"
PYTHON_VERSION_KEY_NAME = "python_version"
PIP_INSTALL_VERBOSE_KEY_NAME = "pip_install_verbose"
USE_ABSOLUTE_IP = "use_absolute_ip"
# With `use_absolute_ip`, the server types (`responses_api_models`, ...) that get the resolved address; every other
# server and the head server stay on loopback. Unset or null: every server, the head included.
ABSOLUTE_IP_SERVER_TYPES_KEY_NAME = "absolute_ip_server_types"
UV_PIP_SET_PYTHON_KEY_NAME = "uv_pip_set_python"
SKIP_VENV_IF_PRESENT_KEY_NAME = "skip_venv_if_present"
H2_PING_SIDECAR_KEY_NAME = "sidecar"
COMPONENT_EXTRAS_KEY_NAME = "component_extras"
HF_TOKEN_KEY_NAME = "hf_token"
RAY_HEAD_NODE_ADDRESS_KEY_NAME = "ray_head_node_address"
PORT_RANGE_LOW_KEY_NAME = "port_range_low"
PORT_RANGE_HIGH_KEY_NAME = "port_range_high"
DRY_RUN_KEY_NAME = "dry_run"
UVICORN_TIMEOUT_WORKER_HEALTHCHECK = "uvicorn_timeout_worker_healthcheck"
SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME = "server_spinup_timeout_seconds"
SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME = "server_shutdown_timeout_seconds"
# How long the Gym servers may take to become ready when the config sets no limit.
DEFAULT_SERVER_SPINUP_TIMEOUT_SECONDS = 600
MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME = "model_endpoint_readiness_timeout_seconds"
ALLOW_OPENAI_VERSION_SKEW_KEY_NAME = "allow_openai_version_skew"
UV_CACHE_DIR_KEY_NAME = "uv_cache_dir"
UV_LOCK_TIMEOUT_KEY_NAME = "uv_lock_timeout_seconds"
UV_VENV_DIR_KEY_NAME = "uv_venv_dir"
RESULTS_DIR_KEY_NAME = "results_dir"
CACHE_DIR_KEY_NAME = "cache_dir"
INHERIT_FROM_KEY_NAME = "_inherit_from"
COPY_KEY_NAME = "_copy"
DELETE_KEY_KEY_NAME = "_delete_key"

# Sentinel returned by _recursive_index_dict_using_path when a referenced swap/copy/inherit path is
# unset (a '???' leaf or ancestor). Distinct object so callers can branch on it without mistaking a
# real config value (e.g. a literal "???" or a DictConfig) for "missing".
_MISSING_REF = object()
NEMO_GYM_LOG_DIR_KEY_NAME = "nemo_gym_log_dir"
VERBOSE_KEY_NAME = "verbose"
JSON_OUTPUT_KEY_NAME = "json"
QUERY_KEY_NAME = "query"
OBSERVABILITY_ENABLED_KEY_NAME = "observability_enabled"
# Agents add the /ng-rollout/<id> prefix to model calls without capturing them, so model servers know the rollout.
ROLLOUT_CORRELATION_KEY_NAME = "rollout_correlation"
MODEL_CALL_CAPTURE_DIR_KEY_NAME = "model_call_capture_dir"
# Run-wide training-token capture settings.
# See ``nemo_gym/models/token_capture/config.py``.
TOKEN_CAPTURE_BLOCK = "token_id_capture"
# Set by a training framework whose rows carry model-call sampling values.
# See ``ModelCallSamplingConfig`` below, and ``nemo_gym/core/model_call_sampling.py`` for the values themselves.
MODEL_CALL_SAMPLING_BLOCK = "model_call_sampling"
COMPONENT_NAME_KEY_NAME = "component_name"
SKIP_VERIFICATION_KEY_NAME = "skip_verification"
SKIP_VERIFICATION_REWARD_KEY_NAME = "skip_verification_reward"
ALLOW_UNSUPPORTED_PAIRING_KEY_NAME = "allow_unsupported_pairing"
ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME = "NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING"
ENVIRONMENT_SERVER_NAME_KEY_NAME = "environment_server_name"
ENVIRONMENT_SERVER_ROUTES_KEY_NAME = "environment_server_routes"
ENVIRONMENT_ROUTING_MODE_KEY_NAME = "environment_routing_mode"
# When set, an agent without an environment server fails config validation.
# When unset, Gym generates a legacy_agent relay for the agent and logs a deprecation warning.
ERROR_ON_AGENT_WITHOUT_ENVIRONMENT_SERVER_KEY_NAME = "error_on_agent_without_environment_server"
# When set, `openai_model` returns an upstream HTTP 400 that names invalid run settings (an output limit above the
# model's cap, a parameter the model does not accept) with its status and body, instead of HTTP 500, and an agent's
# `report_outcome` reports such a 400 as `model_request_rejected`, which is not graded. Only a task-folder run sets
# it, for a harness that reports such a refusal; every other run keeps the graded `model_request_error`.
FORWARD_CONFIGURATION_REFUSALS_KEY_NAME = "forward_configuration_refusals"
# When set with `use_absolute_ip` and `absolute_ip_server_types`, a hostname that does not resolve or resolves to
# loopback advertises the address of the default route's interface instead of failing (laptops: a macOS `*.local`
# name, Debian and Ubuntu's 127.0.1.1). Only a task-folder run sets it; every other config names its address itself.
ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME = "absolute_ip_route_fallback"
NEMO_GYM_RESERVED_TOP_LEVEL_KEYS = [
    CONFIG_PATHS_KEY_NAME,
    FORWARD_CONFIGURATION_REFUSALS_KEY_NAME,
    ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME,
    ENTRYPOINT_KEY_NAME,
    DEFAULT_HOST_KEY_NAME,
    HEAD_SERVER_KEY_NAME,
    DISALLOWED_PORTS_KEY_NAME,
    HEAD_SERVER_DEPS_KEY_NAME,
    HEAD_SERVER_CONSTRAINTS_KEY_NAME,
    HEAD_SERVER_SERVE_CREDENTIALS_KEY_NAME,
    PYTHON_VERSION_KEY_NAME,
    PIP_INSTALL_VERBOSE_KEY_NAME,
    USE_ABSOLUTE_IP,
    ABSOLUTE_IP_SERVER_TYPES_KEY_NAME,
    UV_PIP_SET_PYTHON_KEY_NAME,
    SKIP_VENV_IF_PRESENT_KEY_NAME,
    COMPONENT_EXTRAS_KEY_NAME,
    HF_TOKEN_KEY_NAME,
    RAY_HEAD_NODE_ADDRESS_KEY_NAME,
    PORT_RANGE_LOW_KEY_NAME,
    PORT_RANGE_HIGH_KEY_NAME,
    DRY_RUN_KEY_NAME,
    SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME,
    SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME,
    MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME,
    ALLOW_OPENAI_VERSION_SKEW_KEY_NAME,
    UV_CACHE_DIR_KEY_NAME,
    UV_LOCK_TIMEOUT_KEY_NAME,
    UV_VENV_DIR_KEY_NAME,
    RESULTS_DIR_KEY_NAME,
    CACHE_DIR_KEY_NAME,
    INHERIT_FROM_KEY_NAME,
    COPY_KEY_NAME,
    NEMO_GYM_LOG_DIR_KEY_NAME,
    VERBOSE_KEY_NAME,
    JSON_OUTPUT_KEY_NAME,
    QUERY_KEY_NAME,
    OBSERVABILITY_ENABLED_KEY_NAME,
    ROLLOUT_CORRELATION_KEY_NAME,
    MODEL_CALL_CAPTURE_DIR_KEY_NAME,
    TOKEN_CAPTURE_BLOCK,
    MODEL_CALL_SAMPLING_BLOCK,
    COMPONENT_NAME_KEY_NAME,
    SKIP_VERIFICATION_KEY_NAME,
    SKIP_VERIFICATION_REWARD_KEY_NAME,
    TELEMETRY_KEY_NAME,
    H2_PING_SIDECAR_KEY_NAME,
    CHECKPOINT_BLOCK,
    ALLOW_UNSUPPORTED_PAIRING_KEY_NAME,
    ENVIRONMENT_SERVER_NAME_KEY_NAME,
    ENVIRONMENT_SERVER_ROUTES_KEY_NAME,
    ENVIRONMENT_ROUTING_MODE_KEY_NAME,
]

# The keys of a sandbox block that are settings, not providers: every other key names a provider, as the sandbox
# layer reads the block (`nemo_gym.sandbox.config.SANDBOX_BLOCK_RESERVED_KEYS`; a test keeps the two equal).
SANDBOX_BLOCK_SETTINGS_KEYS = frozenset({"default_metadata", "volume_sources", "owner_concurrency"})

AGENT_SERVER_TYPE_KEY_NAME = "responses_api_agents"
# The field an environment server names its agent in.
AGENT_SERVER_REF_KEY_NAME = "agent_server"
ENVIRONMENT_SERVER_TYPE_KEY_NAME = "environment_servers"
# Agent types whose servers implement agent sessions (`_seed_agent_session_state`), so an environment server
# such as `single_agent_turn_legacy` can drive them. Config composition cannot import agent apps to ask,
# so this list is the source of truth; a unit test keeps it in step with the agent apps.
AGENT_SESSION_AGENT_TYPES = frozenset(
    {
        "agentic_mme_agent",
        "agentvista_agent",
        "browsecomp_agent",
        "claude_code_agent",
        "cline_agent",
        "codex_agent",
        "copilot_agent",
        "crewai_agent",
        "direct_vision_agent",
        "droid_agent",
        "goose_agent",
        "harbor_oracle_agent",
        "hermes_agent",
        "langgraph_agent",
        "legal_agent_bench_native",
        "kilocode_agent",
        "langchain_deepagents_agent",
        "kimi_code_agent",
        "mini_swe_agent",
        "miniswe_sandboxed_agent",
        "nooa_agent",
        "openclaw_agent",
        "opencode_agent",
        "openhands_agent",
        "pi_agent",
        "pool_agent",
        "prime_agent",
        "qwen_code_agent",
        "simple_agent",
        "simple_strands_agent",
        "stirrup_agent",
        "terminus_2_agent",
        "terminus_2_sandboxed_agent",
        "wildclawbench_agent",
    }
)
# Agent types whose sessions an environment server can drive one step per activation (single_agent_turn's
# max_episode_steps): an activation that carries the episode's step limit (`x-ng-agent-episode-step-limit`) runs one
# model call and the tool calls it makes, whatever the agent's own step limit. Keeping a session is not enough, since
# another session agent runs its whole loop in an activation. A subset of AGENT_SESSION_AGENT_TYPES; a unit test keeps
# it in step with the agent apps.
STEP_DRIVEN_AGENT_TYPES = frozenset({"simple_agent"})
# Agent types whose runs an environment server can stop in flight (POST /rollouts/{rollout_id}/stop, which ends the
# harness in its sandbox): single_agent_turn's end_on_task_state without max_episode_steps stops a run so once its task
# has ended. A subset of AGENT_SESSION_AGENT_TYPES; a unit test keeps it in step with the agent apps that return their
# sandbox session for a stop (`_rollout_sandbox_session`).
ROLLOUT_STOP_AGENT_TYPES = frozenset(
    {
        "cline_agent",
        "codex_agent",
        "crewai_agent",
        "droid_agent",
        "goose_agent",
        "kimi_code_agent",
        "langchain_deepagents_agent",
        "mini_swe_agent",
        "openhands_agent",
        "pi_agent",
        "prime_agent",
        "qwen_code_agent",
        "stirrup_agent",
        "terminus_2_agent",
    }
)
# Where a session agent keeps the config that composes it onto a benchmark whose resources server lends no
# sandbox, relative to the harness's `configs/` folder. It leaves `resources_server.name` unset (`???`).
AGENT_BENCHMARK_PROFILE = "profiles/benchmark.yaml"
# Session agents whose swap-source template (`resources_server.name: ???`) runs on the host through /run.
# Their sessions need an explicitly bound sandbox template, so a swap keeps the legacy_agent relay.
HOST_RUN_SWAP_AGENT_TYPES = frozenset({"prime_agent", "simple_strands_agent"})
# An environment server type that drives its agent through agent sessions, and keeps the agent's /run as a
# fallback through a legacy_agent relay.
SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE = "single_agent_turn_legacy"
# The environment server types that run their one agent through an agent session. Any other type relays to the
# agent's own /run or orders its own episode.
_AGENT_SESSION_ENVIRONMENT_SERVER_TYPES = frozenset({SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE, "single_agent_turn"})
LEGACY_AGENT_SERVER_TYPE = "legacy_agent"
# The settings a resources server names the provider of the task sandboxes it creates with. One that lends them to
# the agent (`SandboxAccess`) sets either.
_RESOURCES_SERVER_SANDBOX_PROVIDER_KEYS = ("sandbox_provider", "sandbox_provider_ref")
# Kept when a single_agent_turn_legacy server falls back to a legacy_agent relay; the rest only applies to sessions.
_LEGACY_RELAY_KEPT_KEYS = (
    "entrypoint",
    AGENT_SERVER_REF_KEY_NAME,
    "host",
    "port",
    "num_workers",
    "uvicorn_reuse_port",
    "default_episode_timeout_seconds",
)
# Carried over from the environment's agent instance onto the composed agent; every other key is dropped.
_COMPOSED_AGENT_CARRY_OVER_KEYS = ("resources_server", "model_server", "datasets")
# Declared on a resources server: the agent types it is known to score correctly. Absent means any harness.
ALLOWED_AGENTS_KEY_NAME = "allowed_agents"
# Declared on a resources server: the model adapter types that can carry its workload. Absent means any adapter.
ALLOWED_MODEL_TYPES_KEY_NAME = "allowed_model_types"
MODEL_SERVER_TYPE_KEY_NAME = "responses_api_models"
RESOURCES_SERVER_TYPE_KEY_NAME = "resources_servers"

# Public config-group keys, in discovery order, for Gym and downstream integrations.
SERVER_TYPE_KEYS: Tuple[str, ...] = (
    RESOURCES_SERVER_TYPE_KEY_NAME,
    AGENT_SERVER_TYPE_KEY_NAME,
    MODEL_SERVER_TYPE_KEY_NAME,
    ENVIRONMENT_SERVER_TYPE_KEY_NAME,
)


class ModelCallSamplingConfig(BaseModel):
    """The global ``model_call_sampling`` block. A training framework sets it when its rows carry values.

    Its presence marks the run: resources servers then send ``null`` with the model calls they make through Gym's
    server client while handling a request, so their judges keep their own sampling.
    """

    model_config = ConfigDict(extra="forbid")

    # Model Servers of the agents the framework trains. A generation call without a segment fails on them, so a path
    # that drops the values fails instead of sampling with others. They cannot also pin sampling with
    # ``sampling_overrides``; they may pin only ``logprobs`` and ``top_logprobs``, which change what the engine reports.
    required_model_servers: list[str] = Field(default_factory=list)


def model_call_sampling_config(global_config_dict: Optional[Mapping[str, Any]]) -> Optional[ModelCallSamplingConfig]:
    """Return the run's ``model_call_sampling`` block, or ``None`` when the run sets none.

    Raises ``ValueError`` when ``required_model_servers`` names a server that is not a Model Server of the run: a
    misspelled name would otherwise leave the trained agent's Model Server unenforced, without an error.
    """
    if not isinstance(global_config_dict, Mapping):
        return None
    block = global_config_dict.get(MODEL_CALL_SAMPLING_BLOCK)
    if block is None:
        return None
    config = ModelCallSamplingConfig.model_validate(block)
    model_servers = {
        name
        for name, value in global_config_dict.items()
        if isinstance(value, Mapping) and MODEL_SERVER_TYPE_KEY_NAME in value
    }
    if unknown := sorted(set(config.required_model_servers) - model_servers):
        raise ValueError(
            f"{MODEL_CALL_SAMPLING_BLOCK}.required_model_servers names servers that are not Model Servers in this "
            f"run: {unknown}"
        )
    return config


def environment_server_agent_refs(server: DictConfig) -> list[DictConfig]:
    """Return the agent references in one environment server's config.

    An environment server can front several agents, such as a user and an assistant.
    Any top-level field whose value has `type: responses_api_agents` references an agent.
    So does `agent_server`, whose type may be left out.
    `scripts/add_legacy_agent_environment_servers.py` applies the same rule.
    """
    return [
        reference
        for field, reference in server.items()
        if isinstance(reference, DictConfig)
        and (
            reference.get("type") == AGENT_SERVER_TYPE_KEY_NAME
            or (field == AGENT_SERVER_REF_KEY_NAME and reference.get("type") is None)
        )
    ]


def environment_server_agent_names(server: DictConfig) -> list[str]:
    """Return the names of the agents one environment server's config references."""
    return [
        str(reference["name"])
        for reference in environment_server_agent_refs(server)
        if reference.get("name") is not None
    ]


def environment_server_attributed_agent(server: DictConfig) -> Optional[str]:
    """Return the agent that results from one environment server are attributed to.

    That is the server's `agent_server`, or the only agent it references.
    A server that fronts several agents without an `agent_server` has no single agent to attribute.
    """
    agent_ref = server.get(AGENT_SERVER_REF_KEY_NAME)
    if isinstance(agent_ref, DictConfig):
        return agent_ref.get("name")
    agents = environment_server_agent_names(server)
    return agents[0] if len(agents) == 1 else None


@dataclass(frozen=True)
class _AgentInstance:
    """A top-level agent instance, with its single agent type already unwrapped."""

    name: str
    agent_type: str
    server_config: DictConfig


# Data keys
TASK_INDEX_KEY_NAME = "_ng_task_index"
ROLLOUT_INDEX_KEY_NAME = "_ng_rollout_index"
# Resume re-dispatch attempt counter (0 on the first attempt); distinguishes retries of the same
# (task, rollout) so their captured model calls stay separable.
ATTEMPT_INDEX_KEY_NAME = "_ng_attempt_index"
# An explicit capture id replaces the task and rollout derivation.
# Set it when dispatches reuse task and rollout indices.
# Otherwise two dispatches would share one capture key.
# The suffix "-a<N>" is reserved for attempt-qualified ids, so a dataset row's id must not end with it.
ROLLOUT_ID_KEY_NAME = "_ng_rollout_id"
# Sampling values a training framework sets for one rollout's trained agent; see nemo_gym/core/model_call_sampling.py.
MODEL_SAMPLING_KEY_NAME = "_ng_model_sampling"
# A training framework sets it to true on a rollout it does not train on, such as a validation rollout, so none of
# the rollout's model calls is captured. False or absent leaves capture to the run's token_id_capture block.
SKIP_TOKEN_CAPTURE_KEY_NAME = "_ng_skip_token_capture"
RESPONSES_CREATE_PARAMS_KEY_NAME = "responses_create_params"
RESPONSE_KEY_NAME = "response"
AGENT_REF_KEY_NAME = "agent_ref"
# Stamped by rollout collection on every record: the Environment Server that ran the rollout.
ENVIRONMENT_SERVER_STAMP_KEY_NAME = "_ng_environment_server"
# The config instance that declares the row's dataset (a resources server normally; the agent
# itself for self-contained environments). Stamped into derived artifacts at collate/load time;
# resolved to an agent at dispatch time. See the dataset-decoupling RFC.
TASK_SOURCE_KEY_NAME = "task_source"
# The taskset a flat row's dataset declares. Collation stamps it on each flat row of a dataset whose taskset has no
# `environment_server_routes` entry, and rollout collection copies the taskset onto every record, so each result names
# its taskset whether it ran as a flat row or as an episode request (which carries it in `task_id.taskset`).
TASKSET_STAMP_KEY_NAME = "_ng_taskset"
SKILLS_REF_KEY_NAME = "skills_ref"
REWARD_KEY_NAME = "reward"

# Per-task keys in `group_level_metrics`.
ROLLOUT_INFOS_KEY_NAME = "rollout_infos"
NUM_ROLLOUTS_KEY_NAME = "num_rollouts"
EXPECTED_NUM_ROLLOUTS_KEY_NAME = "expected_num_rollouts"
MISSING_NUM_ROLLOUTS_KEY_NAME = "missing_num_rollouts"

POLICY_BASE_URL_KEY_NAME = "policy_base_url"
POLICY_API_KEY_KEY_NAME = "policy_api_key"  # pragma: allowlist secret
POLICY_MODEL_NAME_KEY_NAME = "policy_model_name"
POLICY_MODEL_KEY_NAME = "policy_model"

DEFAULT_HEAD_SERVER_PORT = 11000


# HuggingFace
def get_hf_token() -> Optional[str]:  # pragma: no cover
    return get_global_config_dict().get(HF_TOKEN_KEY_NAME)


# OmegaConf new resolvers
OmegaConf.register_new_resolver("inherit_from", lambda a: f"${{inherit_from:{a}}}")
OmegaConf.register_new_resolver("copy", lambda a: f"${{copy:{a}}}")


def rollout_run_key(row: Mapping[str, Any]) -> Optional[str]:
    """Identify what ran a rollout, for grouping: its Environment Server.

    Records written before rollout collection stamped the Environment Server fall back to their agent.
    """
    server = row.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME)
    if server is not None:
        return server
    return (row.get(AGENT_REF_KEY_NAME) or {}).get("name")


def label_runs(agent_by_key: Mapping[str, Optional[str]]) -> Dict[str, str]:
    """Label each run key by its agent's name when that name identifies exactly one run, else by the key.

    A run with one Environment Server per agent keeps its agent's name, so existing labels do not change.
    Every run of an agent that several Environment Servers front is labelled by its own Environment Server.
    A label that would still repeat, because one server's name equals another run's agent name, also falls back
    to the key. The result depends only on the mapping, not on its order, and every label is unique.
    """
    keys_by_agent: Dict[str, set] = defaultdict(set)
    for key, agent_name in agent_by_key.items():
        if agent_name is not None:
            keys_by_agent[agent_name].add(key)
    labels = {
        key: agent_name if agent_name is not None and len(keys_by_agent[agent_name]) == 1 else key
        for key, agent_name in agent_by_key.items()
    }
    while True:
        counts = Counter(labels.values())
        clashing = [key for key, label in labels.items() if counts[label] > 1 and label != key]
        if not clashing:
            return labels
        for key in clashing:
            labels[key] = key


def rollout_run_labels(rows: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    """Label each ``rollout_run_key`` for reports, the same way rollout collection labels aggregate metrics.

    See ``label_runs``. A row without an ``agent_ref`` is labelled by its Environment Server.
    """
    agent_by_key: Dict[str, Optional[str]] = {}
    for row in rows:
        key = rollout_run_key(row)
        if key is not None and key not in agent_by_key:
            agent_by_key[key] = (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
    return label_runs(agent_by_key)


def rollout_agent_label(row: Mapping[str, Any]) -> Optional[str]:
    """Name the agent that acted in one rollout, for per-rollout output such as trajectories and debug lines.

    Rows without an ``agent_ref``, such as episode rows, use their Environment Server.
    """
    agent_name = (row.get(AGENT_REF_KEY_NAME) or {}).get("name")
    if agent_name is not None:
        return agent_name
    return row.get(ENVIRONMENT_SERVER_STAMP_KEY_NAME)


class GlobalConfigDictParserConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    dotenv_path: Optional[Path] = None
    initial_global_config_dict: Optional[DictConfig] = None
    skip_load_from_cli: bool = False
    skip_load_from_dotenv: bool = False

    hide_secrets: bool = False
    # Static inspection avoids network and process side effects. Assigned ports are placeholders,
    # not evidence that a runtime is ready.
    offline: bool = False
    # Leave live exporters unopened. Like `offline`, this is set by a command in code, not by users: nothing on the
    # command line reaches this model. `gym eval export` sets it because it opens its own backend session, so
    # parsing its config must not also start a live exporter, which would log the run twice.
    skip_exporters: bool = False

    # This is a shorthand we use for config resolution use cases that shouldn't require a model
    # e.g. data loading, etc
    NO_MODEL_GLOBAL_CONFIG_DICT: ClassVar[DictConfig] = DictConfig(
        {
            POLICY_BASE_URL_KEY_NAME: "",
            POLICY_API_KEY_KEY_NAME: "",
            POLICY_MODEL_NAME_KEY_NAME: "",
            POLICY_MODEL_KEY_NAME: {"responses_api_models": {"dummy_model": {"entrypoint": "app.py"}}},
        }
    )


def _load_config_yaml(config_path):
    """`OmegaConf.load`, converting a YAML syntax error into a clean `ConfigError` naming file + line/column.

    `FileNotFoundError` is left to propagate so callers can report a missing-path error themselves.
    """
    from yaml import YAMLError

    try:
        return OmegaConf.load(config_path)
    except YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        problem = getattr(e, "problem", None) or str(e).splitlines()[0]
        raise ConfigError(f"Malformed YAML in '{config_path}'{location}: {problem}") from e


def _nemo_gym_openai_requirement() -> Optional[str]:
    """Return nemo-gym's own openai requirement string (name plus specifier, as declared in its metadata).

    Returns ``None`` when the requirement cannot be determined (nemo-gym not
    installed as a distribution, ``packaging`` unavailable, only marker'd
    requirements found).
    """
    try:
        # Lazy imports: `packaging` is not a declared nemo-gym dependency; any
        # import or lookup failure means "constraint unknown".
        from importlib.metadata import requires

        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        for req_str in requires("nemo-gym") or []:
            req = Requirement(req_str)
            if canonicalize_name(req.name) == "openai" and req.marker is None:
                return req_str
        return None
    except Exception:
        return None


def _openai_version_matches_nemo_gym_constraint(version: str) -> bool:
    """True when `version` satisfies nemo-gym's own openai requirement.

    head_server_deps normally pins the parent process's openai version into every
    sub-venv for consistency. When the parent environment ships an openai release
    outside nemo-gym's own constraint (e.g. the base image preinstalls a newer
    openai than nemo-gym's cap allows), that pin makes every
    sub-venv resolution unsatisfiable — and the dry-run prefetch then bakes
    venvs that contain nothing but pip. The parser uses this to fail fast (or,
    with the explicit opt-in, to fall back to nemo-gym's own resolution) instead
    of emitting an impossible pin. Returns True (preserving the original
    pin-the-parent behavior) when the constraint cannot be determined.
    """
    req_str = _nemo_gym_openai_requirement()
    if req_str is None:
        return True
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        return Requirement(req_str).specifier.contains(Version(version), prereleases=True)
    except Exception:
        return True


def _advertisable(address: str) -> bool:
    """Whether ``address`` can name this host to a sandbox: not loopback, not unspecified."""
    parsed = ip_address(address)
    return not (parsed.is_loopback or parsed.is_unspecified)


def _default_route_address() -> Optional[str]:
    """This host's address on the interface its default route uses, or ``None`` without one.

    Connecting a UDP socket sends nothing; it only selects the route and the local address the kernel would use.
    The target is a documentation address (TEST-NET-1), so no real host is named.
    """
    try:
        with socket(AF_INET, SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
    except OSError:
        return None
    return address if _advertisable(address) else None


class GlobalConfigDictParser(BaseModel):
    def parse_global_config_dict_from_cli(self) -> DictConfig:
        # We need to monkeypatch hydra here so that it doesn't use Hydra help so that we can use our own help down the line
        hydra_main_module = import_module("hydra.main")
        original_get_args_parser = hydra_main_module.get_args_parser

        def new_get_args_parser():
            # Python 3.14's argparse checks each help string in add_argument and rejects hydra-core 1.3.x's
            # `--shell-completion`, whose help is an object rather than a str ("badly formed help string"). The check
            # is skipped only while hydra builds its parser; Gym replaces hydra's help, so that string is never shown.
            # hydra-core 1.4 applies the same workaround itself; remove this once Gym requires hydra-core>=1.4.
            original_check_help = getattr(ArgumentParser, "_check_help", None)
            if original_check_help is not None:
                ArgumentParser._check_help = lambda self, action: None
            try:
                parser: ArgumentParser = original_get_args_parser()
            finally:
                if original_check_help is not None:
                    ArgumentParser._check_help = original_check_help
            # Set the conflict handlers to resolve so we can disable the help.
            parser.conflict_handler = "resolve"
            for action_group in parser._action_groups:
                action_group.conflict_handler = "resolve"

            parser.add_argument("--help", "-h", action="store_false", default=False)

            # Reset to the original conflict_handler error scheme
            parser.conflict_handler = "error"
            for action_group in parser._action_groups:
                action_group.conflict_handler = "error"

            return parser

        # This function is just to get the config object out of the hydra main call.
        # Need a closure. We simply use an outer ref of a list
        config_list = []

        @hydra.main(config_path=None, version_base=None)
        def inner_hydra_wrapper(cfg: DictConfig) -> DictConfig:
            config_list.append(cfg)

        # Patched for this call only and restored after it: hydra reads the parser at call time, and a patch left
        # behind would wrap the previous call's wrapper, one level per `gym` command parsed in a process, until a
        # long test session (hundreds of `main()` calls) hits the recursion limit inside the nested wrappers.
        hydra_main_module.get_args_parser = new_get_args_parser
        try:
            inner_hydra_wrapper()
        finally:
            hydra_main_module.get_args_parser = original_get_args_parser

        # Hydra installs a console log handler on stdout; move it to stderr so command stdout stays machine-readable
        # (e.g. `gym ... --json`). Diagnostics belong on stderr; only the requested data goes to stdout.
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
                handler.setStream(sys.stderr)

        global_config_dict: DictConfig = config_list[0]

        return global_config_dict

    def load_extra_config_paths(self, config_paths: List[str]) -> Tuple[List[str], List[DictConfig]]:
        """
        Returns the new total config_paths and the extra configs, ordered for merging.

        Two rules decide precedence:

        - A config named in another config's ``config_paths`` is *inner*. The config
          that pulled it in overrides it, however deep the nesting goes.
        - Configs listed together are siblings, in the order they were listed. A later
          sibling overrides an earlier one, and so does everything it pulled in.

        The returned configs are ordered so that a left-to-right ``OmegaConf.merge``
        produces both rules: the include tree flattened so that a config follows
        everything it pulled in, with each subtree kept contiguous.
        """
        config_paths = config_paths.copy()
        # The entries the caller passed; everything appended below was pulled in by one
        # of them, directly or transitively.
        root_count = len(config_paths)
        # Entries pulled in by each entry, parallel to config_paths, in listed order.
        children: List[List[int]] = [[] for _ in config_paths]

        extra_configs: List[DictConfig] = []
        duplicate_config_paths: List[str] = []
        # Just a careful note here that we explicitly mutate config_paths as it is being appended to
        for index, config_path in enumerate(config_paths):
            original_entry = config_path
            config_path = Path(config_path)
            # Search NEMO_GYM_EXTRA_ROOTS, cwd, then the install root (see _resolve_under_cwd_or_install).
            if config_path.is_absolute():
                searched_locations = [config_path]
            else:
                searched_locations = [root / config_path for root in component_search_roots()]
            config_path = _resolve_under_cwd_or_install(original_entry)

            try:
                extra_config = _load_config_yaml(config_path)
            except FileNotFoundError as e:
                searched = "\n".join(f"  - {p}" for p in searched_locations)
                raise ConfigPathNotFoundError(
                    f"""config_paths entry '{original_entry}' was not found. Looked in:
{searched}
Check the path is spelled correctly and is relative to your working directory, an extra root
(NEMO_GYM_EXTRA_ROOTS / --search-dir), or the Gym install root."""
                ) from e
            for new_config_path in extra_config.get(CONFIG_PATHS_KEY_NAME) or []:
                if new_config_path not in config_paths:
                    config_paths.append(new_config_path)
                    children.append([])
                    children[index].append(len(config_paths) - 1)
                else:
                    duplicate_config_paths.append(new_config_path)
            extra_configs.append(extra_config)

        if duplicate_config_paths:
            duplicate_config_paths_str = "".join(f"- {p}\n" for p in duplicate_config_paths)
            # Diagnostics go to stderr so that `--json` output on stdout stays machine-readable.
            print(
                f"""Found configs that reference the same source config path. You may want to double check whether the configs you have need to use different configs for the same server.
In cases like these, you may want to consider using the `inherit_from` OmegaConf directive e.g. '++my_specific_server=${{inherit_from:generic_server}}' and then overriding config parameters in `my_specific_server`.
Duplicate config paths:
{duplicate_config_paths_str}""",
                file=sys.stderr,
            )

        # Flatten the include tree so that every config merges after -- and therefore
        # overrides -- the ones it pulled in, and each subtree stays contiguous in
        # listed order, so a later sibling and its own includes override an earlier
        # sibling's. Iterative post-order, since include chains can nest arbitrarily.
        merge_order: List[int] = []
        pending: List[Tuple[int, bool]] = [(root, False) for root in reversed(range(root_count))]
        while pending:
            index, children_visited = pending.pop()
            if children_visited:
                merge_order.append(index)
                continue
            pending.append((index, True))
            pending.extend((child, False) for child in reversed(children[index]))
        extra_configs = [extra_configs[i] for i in merge_order]

        return config_paths, extra_configs

    def filter_for_server_instance_configs(self, global_config_dict: DictConfig) -> List[ServerInstanceConfig]:
        # Get the non-reserved top level items
        non_reserved_items = [
            (key, v) for key, v in global_config_dict.items() if key not in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS
        ]

        # Do one pass to get the server instance configs
        server_instance_configs: List[ServerInstanceConfig] = []
        for server_name, server_type_config_dict in non_reserved_items:
            maybe_server_instance_config, _ = maybe_get_server_instance_config(
                name=server_name, server_type_config_dict=server_type_config_dict
            )
            if maybe_server_instance_config is not None:
                server_instance_configs.append(maybe_server_instance_config)

        return server_instance_configs

    def raise_on_no_server_instances(self, global_config_dict: DictConfig) -> None:
        """Fail fast if a run has no server instances to start.

        Without this, `gym env start` with an empty/omitted `config_paths` starts the head server and Ray
        and then hangs with nothing to run. We catch it before Ray initialises with an actionable
        message instead.
        """
        if self.filter_for_server_instance_configs(global_config_dict):
            return

        raise NoServerInstancesError(
            """No server instances are configured, so there is nothing to run. Pass one or more configs, e.g.:
  gym env start --config resources_servers/<env>/configs/<env>.yaml --config responses_api_models/<model>/configs/<model>.yaml"""
        )

    def validate_and_populate_defaults(
        self,
        server_instance_configs: List[ServerInstanceConfig],
        default_host: str,
        port_range_low: int,
        port_range_high: int,
        initial_disallowed_ports: Optional[List[int]] = None,
        skip_verification: Optional[bool] = None,
        skip_verification_reward: Optional[float] = None,
        probe_ports: bool = True,
        host_by_server_type: Optional[Mapping[str, str]] = None,
    ) -> List[int]:
        """``host_by_server_type`` overrides ``default_host`` for the server types it names (a server with its own
        ``host`` keeps it either way): the scoped form of ``use_absolute_ip``."""
        server_refs = [c.get_server_ref() for c in server_instance_configs]
        host_by_server_type = host_by_server_type or {}

        disallowed_ports = initial_disallowed_ports.copy() if initial_disallowed_ports is not None else []

        for server_instance_config in server_instance_configs:
            run_server_config_dict = server_instance_config.get_inner_run_server_config_dict()

            # Check server refs
            for field_name, v in run_server_config_dict.items():
                maybe_server_ref = is_server_ref(v)
                if not maybe_server_ref:
                    continue

                if maybe_server_ref not in server_refs:
                    same_type_names = [ref.name for ref in server_refs if ref.type == maybe_server_ref.type]
                    suggestions = get_close_matches(maybe_server_ref.name, same_type_names, n=3, cutoff=0.6)
                    if suggestions:
                        hint = "Did you mean: " + ", ".join(repr(s) for s in suggestions) + "?"
                    else:
                        available = ", ".join(repr(n) for n in sorted(same_type_names)) or "(none)"
                        hint = f"Available {maybe_server_ref.type}: {available}"
                    if (
                        maybe_server_ref.type == AGENT_SERVER_TYPE_KEY_NAME
                        and server_instance_config.get_server_ref().type == ENVIRONMENT_SERVER_TYPE_KEY_NAME
                    ):
                        hint += (
                            "\nGym follows top-level `_inherit_from` agent renames when there is one destination "
                            "and it still defines exactly one agent."
                            f"\nFor other inheritance patterns, point this server's {field_name}.name "
                            "at an existing agent."
                        )
                    raise ServerRefNotFoundError(
                        f"""In server instance '{server_instance_config.name}', field '{field_name}' references {maybe_server_ref.type}/'{maybe_server_ref.name}', which is not defined in the merged config.
{hint}"""
                    )

            # Populate the host and port values if they are not present in the config.
            with open_dict(run_server_config_dict):
                if not run_server_config_dict.get("host"):
                    run_server_config_dict["host"] = host_by_server_type.get(
                        server_instance_config.SERVER_TYPE, default_host
                    )
                if not run_server_config_dict.get("port"):
                    if probe_ports:
                        port = _find_open_port_using_range(
                            disallowed_ports=disallowed_ports,
                            port_range_low=port_range_low,
                            port_range_high=port_range_high,
                        )
                    else:
                        # Offline resolution must not imply that a runnable port was allocated.
                        port = -1
                    run_server_config_dict["port"] = port
                    if probe_ports:
                        disallowed_ports.append(port)  # Disallow newly allocated port.
                else:
                    # Port already exists, add it to the disallowed list.
                    disallowed_ports.append(run_server_config_dict["port"])

                if server_instance_config.SERVER_TYPE == "responses_api_agents":
                    if skip_verification is not None and SKIP_VERIFICATION_KEY_NAME not in run_server_config_dict:
                        run_server_config_dict[SKIP_VERIFICATION_KEY_NAME] = skip_verification
                    if (
                        skip_verification_reward is not None
                        and SKIP_VERIFICATION_REWARD_KEY_NAME not in run_server_config_dict
                    ):
                        run_server_config_dict[SKIP_VERIFICATION_REWARD_KEY_NAME] = skip_verification_reward

        return disallowed_ports

    def collect_missing_value_paths(self, config: DictConfig) -> List[str]:
        """Return the dotted paths of every unset (OmegaConf '???') leaf, without raising.

        We convert to a plain container with `resolve=False, throw_on_missing=False` so that
        neither MISSING values nor unresolved interpolations (`${...}`) cause an exception — then
        walk the plain structure. Iterating or indexing the live DictConfig would raise.
        """
        container = OmegaConf.to_container(config, resolve=False, throw_on_missing=False)
        return self._walk_missing_value_paths(container)

    def _walk_missing_value_paths(self, node, prefix: str = "") -> List[str]:
        missing_paths: List[str] = []
        if isinstance(node, dict):
            for key, value in node.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if value == MISSING:
                    missing_paths.append(path)
                else:
                    missing_paths.extend(self._walk_missing_value_paths(value, path))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                path = f"{prefix}[{i}]"
                if value == MISSING:
                    missing_paths.append(path)
                else:
                    missing_paths.extend(self._walk_missing_value_paths(value, path))
        return missing_paths

    def _agent_instances(self, global_config_dict: DictConfig) -> List[_AgentInstance]:
        """Return every top-level agent instance in the config."""
        instances: List[_AgentInstance] = []
        for name, value in global_config_dict.items_ex(resolve=False):
            if name in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS or not isinstance(value, DictConfig):
                continue
            if AGENT_SERVER_TYPE_KEY_NAME not in value:
                continue
            agents = value[AGENT_SERVER_TYPE_KEY_NAME]
            # Not our error to report: the type config pins exactly one, and almost-server detection flags it.
            if not isinstance(agents, DictConfig) or len(agents) != 1:
                continue
            agent_type = str(next(iter(agents)))
            server_config = agents._get_node(agent_type)
            # An unset block is read as a node rather than resolved: resolving raises MissingMandatoryValue,
            # which is not a ConfigError, so the CLI would print a traceback instead of the usual report.
            if not isinstance(server_config, DictConfig):
                continue
            instances.append(_AgentInstance(name=str(name), agent_type=agent_type, server_config=server_config))
        return instances

    @staticmethod
    def _resources_server_reference(server_config: DictConfig) -> Optional[DictConfig]:
        """The agent's `resources_server` block, or None when it declares none.

        Selected rather than indexed because a self-contained agent omits the key, which a struct-mode
        config rejects outright.
        """
        reference = OmegaConf.select(server_config, "resources_server")
        return reference if isinstance(reference, DictConfig) else None

    @staticmethod
    def _model_server_reference(server_config: DictConfig) -> Optional[DictConfig]:
        """The agent's `model_server` block, or None when it declares none."""
        reference = OmegaConf.select(server_config, "model_server")
        return reference if isinstance(reference, DictConfig) else None

    def raise_on_invalid_gzip_configuration(self, global_config_dict: DictConfig) -> None:
        """Require gzip to be configured on a supported agent pointing to a model server."""
        boolean = TypeAdapter(bool)
        supported_agent_types = {"codex_agent", "hermes_agent", "opencode_agent", "pi_agent"}
        key = "gzip_requests_enabled"
        errors: List[str] = []
        for agent in self._agent_instances(global_config_dict):
            if key not in agent.server_config:
                continue
            setting = f"{agent.name}.{AGENT_SERVER_TYPE_KEY_NAME}.{agent.agent_type}.{key}"
            if agent.agent_type not in supported_agent_types:
                errors.append(f"'{setting}' is not supported by this agent type. Remove the setting.")
                continue
            try:
                gzip_enabled = boolean.validate_python(agent.server_config[key])
            except ValidationError:
                errors.append(f"'{setting}' must be a boolean or a value accepted as a boolean.")
                continue
            if not gzip_enabled:
                continue

            reference = self._model_server_reference(agent.server_config)
            if reference is None or reference.get("type") != MODEL_SERVER_TYPE_KEY_NAME:
                errors.append(
                    f"{setting}=true requires a model_server reference to a NeMo Gym model server "
                    f"of type '{MODEL_SERVER_TYPE_KEY_NAME}'."
                )
        if errors:
            raise ConfigError("Invalid gzip configuration:\n" + "\n".join(errors))

    def raise_on_unsupported_model_pairings(self, global_config_dict: DictConfig) -> None:
        """Reject resource/model bindings that explicitly disallow the selected model adapter.

        This runs while parsing the merged config, before Ray or any server subprocess starts. A resources
        server opts in with ``allowed_model_types``; existing configs that do not declare it stay unrestricted.
        """
        if pairing_override_enabled(global_config_dict):
            return

        restrictions: List[List[str]] = []
        rejected: List[Tuple[_AgentInstance, str, str, str, List[str]]] = []
        for agent in self._agent_instances(global_config_dict):
            resources_reference = self._resources_server_reference(agent.server_config)
            if not resources_reference or resources_reference.get("type") != RESOURCES_SERVER_TYPE_KEY_NAME:
                continue
            resources_server_name = resources_reference.get("name")
            allowed = allowed_model_types_for(global_config_dict, resources_server_name)
            if allowed is None:
                continue

            model_reference = self._model_server_reference(agent.server_config)
            if not model_reference or model_reference.get("type") != MODEL_SERVER_TYPE_KEY_NAME:
                continue
            model_server_name = model_reference.get("name")
            model_type = model_type_for(global_config_dict, model_server_name)
            # ``dummy_model`` is injected for parser clients that only need benchmark data or static config
            # inspection (for example, ``gym eval prepare``). It is not a runtime model selection.
            if model_type is None or model_type == "dummy_model":
                continue

            restrictions.append(allowed)
            if model_type not in allowed:
                rejected.append((agent, str(resources_server_name), str(model_server_name), model_type, allowed))

        if not rejected:
            return

        rejected_list = "\n".join(
            f"  - agent '{agent.name}' uses model server '{model_server_name}' (type '{model_type}'), "
            f"but resources server '{resources_server_name}' accepts only: {', '.join(allowed)}"
            for agent, resources_server_name, model_server_name, model_type, allowed in rejected
        )
        supported = [
            model_type
            for model_type in restrictions[0]
            if all(model_type in restriction for restriction in restrictions[1:])
        ]
        if supported:
            remedy = (
                f"Select a compatible model adapter (for example, --model-type {supported[0]}). "
                f"Supported model types: {', '.join(supported)}."
            )
        else:
            remedy = "No single model type satisfies all of these resources servers."
        raise UnsupportedModelPairingError(
            "The selected Gym model-server adapter is not compatible with this workload:\n"
            f"{rejected_list}\n\n"
            f"{remedy} Or pass --allow-unsupported-pairing (or set "
            f"{ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME}=1) to bypass the check."
        )

    def _runs_against_a_resources_server(self, server_config: DictConfig) -> bool:
        """True when the agent has a task to hand over, so another agent can take its place.

        Self-contained agents own their environment and declare no `resources_server`; swapping one out
        would leave the incoming agent with nothing to bind to.
        """
        return self._resources_server_reference(server_config) is not None

    def _is_unbound_agent(self, server_config: DictConfig) -> bool:
        """True when the agent declares a `resources_server` but leaves its name unset, marking it a swap source."""
        # Absent is not unset: self-contained agents omit the key entirely and must never match.
        reference = self._resources_server_reference(server_config)
        return reference is not None and OmegaConf.is_missing(reference, "name")

    def _agent_composition_sources(
        self, instances: List[_AgentInstance], *, selected_agent: Optional[str] = None
    ) -> List[_AgentInstance]:
        """Include an explicitly selected model-only flavor without treating every null binding as unbound."""
        return [
            instance
            for instance in instances
            if self._is_unbound_agent(instance.server_config)
            or (instance.name == selected_agent and instance.agent_type == "langgraph_agent")
        ]

    def compose_unbound_agent(
        self,
        global_config_dict: DictConfig,
        held_agent_overrides: Optional[DictConfig] = None,
        *,
        selected_agent: Optional[str] = None,
    ) -> None:
        """Rehost every other agent instance on the config's unbound agent, then drop that agent.

        `held_agent_overrides` are command line overrides keyed by the name each instance is renamed to.
        """
        instances = self._agent_instances(global_config_dict)
        sources = self._agent_composition_sources(instances, selected_agent=selected_agent)
        if not sources:
            return

        if len(sources) > 1:
            raise AgentCompositionError(
                f"{len(sources)} agent instances leave their 'resources_server' unset, so there is no single "
                f"agent to compose onto the others: {', '.join(sorted(repr(s.name) for s in sources))}. "
                f"Load exactly one standalone agent config, or bind the others in your own config."
            )

        source = sources[0]
        targets = [
            instance
            for instance in instances
            if instance.name != source.name and self._runs_against_a_resources_server(instance.server_config)
        ]
        if not targets:
            raise AgentCompositionError(
                f"Agent instance '{source.name}' leaves its 'resources_server' unset, but the merged config "
                f"defines no other agent instance to rehost it on. Select an environment, benchmark, or "
                f"resources server alongside the agent so there is a task for it to run."
            )

        self._raise_on_unsupported_pairing(global_config_dict, source, targets)

        renames = {target.name: self._composed_instance_name(target, source.agent_type) for target in targets}
        self._raise_on_name_collision(global_config_dict, renames, source.name)

        # Struct mode would reject the key removals below - we need open_dict to allow it.
        with open_dict(global_config_dict):
            # delete the source instance before any renames to avoid corner cases
            global_config_dict.pop(source.name)
            for target in targets:
                composed = deepcopy(source.server_config)
                self._carry_over_agent_bindings(target.server_config, composed)
                self._apply_held_agent_override(
                    held_agent_overrides, renames[target.name], source.agent_type, composed
                )

                # extract the target instance, remove the old agent config, add the new agent
                # and add the whole thing back to the config under the new name
                instance = global_config_dict.pop(target.name)
                agents = instance[AGENT_SERVER_TYPE_KEY_NAME]
                agents.pop(target.agent_type)
                agents[source.agent_type] = composed
                global_config_dict[renames[target.name]] = instance

            self._retarget_environment_servers(global_config_dict, renames, agent_type=source.agent_type)
            if source.agent_type not in AGENT_SESSION_AGENT_TYPES or source.agent_type in HOST_RUN_SWAP_AGENT_TYPES:
                self._relay_agents_without_sessions(global_config_dict, set(renames.values()))
            self._raise_on_outdated_routing(global_config_dict, renames)
            self._route_rows_stamped_before_the_swap(global_config_dict, renames)

        self._raise_on_unapplied_agent_overrides(held_agent_overrides, set(renames.values()))

    @staticmethod
    def _retarget_environment_servers(
        global_config_dict: DictConfig, renames: dict[str, str], *, agent_type: Optional[str] = None
    ) -> None:
        """Point each environment server at the agent composition put in place of the one it named.

        The server is named after the environment, not the agent, so a swap leaves its own name
        alone and only its references to the swapped agent have to follow.
        """
        for instance in global_config_dict.values():
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            if not isinstance(servers, DictConfig):
                continue
            for server_type, server in servers.items():
                if not isinstance(server, DictConfig):
                    continue
                for reference in environment_server_agent_refs(server):
                    if reference.get("name") in renames:
                        reference["name"] = renames[reference["name"]]
                        if (
                            agent_type in {"langgraph_agent", "langchain_deepagents_agent"}
                            and server_type == SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE
                        ):
                            # These graphs only call models; the environment still owns verification,
                            # but must not grant resource tools the selected agent cannot consume.
                            server["resources_tool_transports"] = []

    @staticmethod
    def _relay_agents_without_sessions(global_config_dict: DictConfig, agent_names: set[str]) -> None:
        """Replace each single_agent_turn_legacy server fronting one of `agent_names` with a legacy_agent relay.

        Those agents either do not implement agent sessions or are in HOST_RUN_SWAP_AGENT_TYPES, whose swap template
        runs on the host through /run, so single_agent_turn_legacy would fail every episode.
        The relay calls the agent's own /run, as the environment did before it moved to agent sessions.
        """
        for instance_name, instance in global_config_dict.items():
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            if not isinstance(servers, DictConfig):
                continue
            server = servers.get(SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE)
            if not isinstance(server, DictConfig):
                continue
            agent_name = (server.get(AGENT_SERVER_REF_KEY_NAME) or {}).get("name")
            if agent_name not in agent_names:
                continue
            logger.info(
                f"Environment server '{instance_name}' runs '{agent_name}' through a legacy_agent relay: "
                f"that agent type has no agent sessions, or its swap template runs on the host through /run."
            )
            servers[LEGACY_AGENT_SERVER_TYPE] = {key: server[key] for key in _LEGACY_RELAY_KEPT_KEYS if key in server}
            servers.pop(SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE)

    @staticmethod
    def _composed_instance_name(target: _AgentInstance, agent_type: str) -> str:
        """Rename the instance after swapping the agent.

        Substituting the trailing agent type keeps the environment prefix that makes the name readable
        (`gpqa_mcqa_simple_agent` -> `gpqa_mcqa_hermes_agent`); names not ending in their agent type just
        gain the suffix. Safe because routing resolves `task_source` through the resources server edge,
        not through this name.
        """
        stem = target.name.removesuffix(f"_{target.agent_type}").removesuffix(target.agent_type).rstrip("_")
        if stem == target.name:
            # The name does not end in its agent type, so fall back to the generic suffix most of them
            # share; without this the whole old name survives and the result carries two agent names.
            stem = target.name.removesuffix("_agent").rstrip("_")
        return f"{stem}_{agent_type}" if stem else agent_type

    @staticmethod
    def _raise_on_name_collision(global_config_dict: DictConfig, renames: dict, source_name: str) -> None:
        # The source instance is dropped by the composition, so its name is free to reuse.
        taken = set(global_config_dict) - set(renames) - {source_name}
        clashes = sorted(
            f"{old} -> {new}" for old, new in renames.items() if new in taken or list(renames.values()).count(new) > 1
        )
        if clashes:
            raise AgentCompositionError(
                f"Composing would give two instances the same name: {', '.join(clashes)}. "
                f"Rename the environment's agent instance or compose the config manually."
            )

    @staticmethod
    def _raise_on_outdated_routing(global_config_dict: DictConfig, renames: Dict[str, str]) -> None:
        """Reject routing that sends rows to an instance the swap renamed away.

        Destinations name a server that has to exist: `agent_name`, `agent_map` values and `fan_out`
        entries. Their keys are matching bases read off the data, so those may name the old instance.
        """
        outdated = []
        selected = global_config_dict.get("agent_name")
        if selected in renames:
            outdated.append(("agent_name", selected))

        declared = global_config_dict.get("agent_map")
        if isinstance(declared, DictConfig):
            outdated += [(f"agent_map[{key}]", value) for key, value in declared.items() if value in renames]

        listed = global_config_dict.get("fan_out")
        if isinstance(listed, DictConfig):
            outdated += [
                (f"fan_out[{key}]", agent) for key, agents in listed.items() for agent in agents if agent in renames
            ]
        if not outdated:
            return
        listing = "\n".join(f"  - {where}: '{name}' is now '{renames[name]}'" for where, name in outdated)
        raise AgentCompositionError(
            f"""Routing names agent instances that no longer exist once the agent is swapped:
{listing}

Use the name the composed config reports."""
        )

    @staticmethod
    def _route_rows_stamped_before_the_swap(global_config_dict: DictConfig, renames: Dict[str, str]) -> None:
        """Map the pre-swap instance name onto the composed one, for rows stamped before it happened.

        Only a matching base is added, so a route the user declared still wins.
        """
        declared = global_config_dict.get("agent_map")
        routes = dict(renames)
        if isinstance(declared, DictConfig):
            routes.update({str(key): value for key, value in declared.items()})
        global_config_dict["agent_map"] = routes

    def _raise_on_unsupported_pairing(
        self, global_config_dict: DictConfig, source: _AgentInstance, targets: List[_AgentInstance]
    ) -> None:
        """Reject swapping `source` onto any target whose resources server does not declare support for it.

        Compatibility is declared verifier-side because that is where it is known: an environment's author
        knows which harnesses score their task correctly, while a generic harness cannot know that for every
        environment. A server that declares nothing accepts any harness.
        """
        if pairing_override_enabled(global_config_dict):
            return

        restrictions: List[Set[str]] = []
        rejected: List[Tuple[_AgentInstance, List[str]]] = []
        for target in targets:
            reference = self._resources_server_reference(target.server_config)
            allowed = allowed_agents_for(global_config_dict, reference.get("name") if reference else None)
            if allowed is None:
                continue
            restrictions.append(set(allowed))
            if source.agent_type not in allowed:
                rejected.append((target, allowed))
        if not rejected:
            return

        # Report every rejected instance at once: a config can bring in several, and fixing them one
        # error at a time means one full re-resolve per instance.
        rejected_list = "\n".join(
            f"  - {target.name} uses {target.server_config['resources_server']['name']} "
            f"and accepts {', '.join(allowed)}"
            for target, allowed in rejected
        )
        supported = sorted(set.intersection(*restrictions))
        remedy = f"Select one of: {', '.join(supported)}." if supported else "No single agent satisfies all of them."
        raise UnsupportedAgentPairingError(
            f"""'{source.agent_type}' is not declared compatible with {len(rejected)} of the agent instance(s) """
            f"""it would replace, so it cannot be scored correctly:
{rejected_list}

{remedy} Or pass --allow-unsupported-pairing (or set {ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME}=1) to bypass \
the check."""
        )

    def _benchmark_profile_advice(
        self,
        global_config_dict: DictConfig,
        selected_config_path: str | None,
        selected_instances: list[_AgentInstance],
        *,
        selected_agent: str | None = None,
    ) -> str | None:
        """What to tell the user who selected a session agent by name on a workload that binds another agent.

        A session agent's own config sets `resources_server: null`, so selecting it adds an instance no task
        routes to (see `_raise_on_ignored_agent_type`). A harness that can run a benchmark in a sandbox it creates
        says how in `configs/profiles/benchmark.yaml`, which leaves `resources_server.name` unset and so composes
        onto the workload's agent. The advice names that selection when the profile suits the workload: no
        resources server creates the task's sandbox, and a single-agent-turn environment server runs every agent
        through an agent session, and composing it would pass the pairing checks. Otherwise it says which of these
        does not hold. Nothing is composed here: the user selects the profile.

        Returns None when the selection is not a session agent with `resources_server: null`.
        """
        if not selected_config_path or not selected_instances:
            return None
        if self._agent_composition_sources(self._agent_instances(global_config_dict), selected_agent=selected_agent):
            return None
        if any(
            instance.agent_type not in AGENT_SESSION_AGENT_TYPES
            or self._resources_server_reference(instance.server_config) is not None
            for instance in selected_instances
        ):
            return None

        harness = ", ".join(sorted({instance.agent_type for instance in selected_instances}))
        profile = Path(selected_config_path).parent / AGENT_BENCHMARK_PROFILE
        if not profile.is_file():
            return f"{harness} ships no benchmark profile ({profile}) to compose onto the workload's agent."
        obstacle, targets = self._benchmark_profile_obstacle(global_config_dict, harness)
        if obstacle:
            return obstacle
        selection = f"{profile.parents[2].name}/{Path(AGENT_BENCHMARK_PROFILE).with_suffix('')}"
        # The checks composition would run on the profile, so the advice never names a selection that is refused.
        composed = _AgentInstance(
            name=harness, agent_type=selected_instances[0].agent_type, server_config=DictConfig({})
        )
        bound = [instance for instance in self._agent_instances(global_config_dict) if instance.name in targets]
        try:
            self._raise_on_unsupported_pairing(global_config_dict, composed, bound)
        except UnsupportedAgentPairingError as refusal:
            return f"Its benchmark profile, `--agent {selection}`, would be refused too:\n{refusal}"
        return (
            f"Did you mean `--agent {selection}`? That profile composes {harness} onto the workload's agent "
            "and runs each task in a sandbox the agent creates; `--sandbox <provider>` chooses its provider."
        )

    def _benchmark_profile_obstacle(
        self, global_config_dict: DictConfig, harness: str
    ) -> tuple[str | None, list[str]]:
        """Why the benchmark profile of `harness` would not run this workload's tasks in a sandbox the agent
        creates, or None when it would, with the agent instances the profile would take the place of."""
        # The profile is for a harness that creates its own sandbox. A resources server that names a sandbox
        # provider creates the task's sandbox and lends it, which needs a binding the workload writes.
        lenders: list[str] = []
        custom: list[str] = []
        in_sessions: set[str] = set()
        for name, instance in global_config_dict.items_ex(resolve=False):
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(RESOURCES_SERVER_TYPE_KEY_NAME)
            if isinstance(servers, DictConfig) and any(
                isinstance(server, DictConfig) and server.get(key) is not None
                for server in servers.values()
                for key in _RESOURCES_SERVER_SANDBOX_PROVIDER_KEYS
            ):
                lenders.append(str(name))
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            for server_type, server in servers.items() if isinstance(servers, DictConfig) else ():
                if server_type in _AGENT_SESSION_ENVIRONMENT_SERVER_TYPES and isinstance(server, DictConfig):
                    in_sessions.update(ref.get("name") for ref in environment_server_agent_refs(server))
                elif server_type != LEGACY_AGENT_SERVER_TYPE:
                    custom.append(f"{name} ({server_type})")
        if custom:
            # Such a server orders its own episode, and may run several agents in different roles; composition
            # would put the harness in place of each of them.
            return (
                f"The benchmark profile of {harness} takes the place of the one agent a single_agent_turn or "
                f"{SINGLE_AGENT_TURN_LEGACY_SERVER_TYPE} environment server runs, but the workload's episodes are "
                f"ordered by {', '.join(sorted(custom))}, which needs a config that binds the agent."
            ), []
        if lenders:
            return (
                f"The benchmark profile of {harness} runs each task in a sandbox the agent creates, but "
                f"{', '.join(sorted(lenders))} creates the task's sandbox and lends it to the agent, which needs a "
                "config that binds the agent."
            ), []
        # The profile's agent runs a task in a sandbox only through an agent session. An agent the workload reaches
        # through its own /run (a legacy_agent relay, or no environment server) would run the harness on the host.
        targets = [
            instance.name
            for instance in self._agent_instances(global_config_dict)
            if self._runs_against_a_resources_server(instance.server_config)
            and not self._is_unbound_agent(instance.server_config)
        ]
        # A workload with no agent bound to a resources server has no instance for the profile to compose onto.
        if not targets:
            return (
                f"The benchmark profile of {harness} composes onto an agent that is bound to a resources server, and "
                "the workload has none: its agent owns its environment."
            ), targets
        relayed = sorted(set(targets) - in_sessions)
        if relayed:
            return (
                f"The benchmark profile of {harness} runs a task only through an agent session, but the workload "
                f"reaches {', '.join(relayed)} through the agent's own /run (a {LEGACY_AGENT_SERVER_TYPE} relay), "
                "which owns the episode."
            ), targets
        return None, targets

    def _composed_instance_names(
        self, config_dict: DictConfig, *, selected_agent: str | None = None, exclude: Iterable[str] = ()
    ) -> set[str]:
        """The instance names composition will produce, worked out before it runs, leaving out the instances named
        in `exclude`."""
        instances = [instance for instance in self._agent_instances(config_dict) if instance.name not in exclude]
        sources = self._agent_composition_sources(instances, selected_agent=selected_agent)
        if len(sources) != 1:
            return set()
        return {
            self._composed_instance_name(target, sources[0].agent_type)
            for target in instances
            if target.name != sources[0].name
        }

    def _hold_back_composed_agent_overrides(
        self, cli_global_config_dict: DictConfig, config_dict: DictConfig, *, selected_agent: str | None = None
    ) -> DictConfig:
        """Take command line or env.yaml overrides naming an instance composition is about to create out of the dict.

        That instance does not exist yet, so merging them now would build a partial server beside it.
        Returned to be applied to the composed agent instead.
        """
        composed_names = self._composed_instance_names(config_dict, selected_agent=selected_agent)
        held = OmegaConf.create({})
        for name in list(cli_global_config_dict.keys()):
            if name not in composed_names:
                continue
            with open_dict(cli_global_config_dict), open_dict(held):
                held[name] = cli_global_config_dict.pop(name)
        return held

    def _selected_agent_instances(self, selected_config_path: str | None) -> tuple[list[_AgentInstance], str | None]:
        """The agent instances of the config an agent selection loaded, and the instance composition puts in place
        of the workload's agent when the selection is a LangGraph agent."""
        if not selected_config_path:
            return [], None
        selected_instances = self._agent_instances(_load_config_yaml(selected_config_path))
        if any(instance.agent_type == "langgraph_agent" for instance in selected_instances):
            if len(selected_instances) != 1:
                raise AgentCompositionError("The selected LangGraph config must declare exactly one LangGraph agent.")
            return selected_instances, selected_instances[0].name
        return selected_instances, None

    def _loaded_agent_instances(
        self, extra_configs: list[DictConfig], *layers: DictConfig, also_load: Iterable[DictConfig] = ()
    ) -> tuple[list[str], set[str]]:
        """The agent instances of the loaded configs once inheritance is applied, and the agent types of those
        the config files define.

        Worked out on a copy, before the real merge, because an agent to run has to be loaded before it. Only an
        instance of the merged configs counts, including one that composition of an unbound agent they load will
        create. A block consumed by `_inherit_from`, and the unbound agent itself, which composition drops, are not
        instances: such a name is the name of an agent to run.
        """
        # `also_load` supplies blocks to inherit from; what it defines is not an instance of the workload.
        merged = OmegaConf.merge(*also_load, *extra_configs, *layers)
        self._recursively_swap_keys(merged)
        bound = [
            instance
            for instance in self._agent_instances(merged)
            if not self._is_unbound_agent(instance.server_config)
        ]
        # A config may itself load an unbound agent, which composition puts in place of the bound ones under new
        # names. Both the names it creates and the ones it renames away are instances to the caller: routing
        # reports a renamed one with the name that replaced it (`_raise_on_outdated_routing`).
        # Only a config file defines an instance. A block that env.yaml or the command line alone gives is a set
        # of overrides, addressed to the agent's own block or to the instance composition will create.
        in_configs = {name for extra_config in extra_configs for name in extra_config}
        bound = [instance for instance in bound if instance.name in in_configs]
        names = sorted({instance.name for instance in bound} | self._composed_instance_names(merged))
        # An unbound agent the run loads, from a config file or env.yaml, is put in place of the bound ones,
        # so its type is the one the workload runs.
        composed_types = {
            instance.agent_type
            for instance in self._agent_instances(merged)
            if self._is_unbound_agent(instance.server_config)
        }
        return names, composed_types or {instance.agent_type for instance in bound}

    def _config_for_named_agent(
        self, name: str, config_path: str, workload_agent_types: set[str]
    ) -> tuple[str | None, bool]:
        """The config `--agent NAME` selects for an agent to run, and whether it is the agent's benchmark profile.

        A workload whose agents are all of the named agent's type already runs it, so the plain name selects
        nothing (None) and the workload keeps its own instances and their settings.

        A session agent's own config sets `resources_server: null`, so it runs only where a workload binds an
        agent of its type. On a workload with no agent of that type, the plain name selects the agent's benchmark
        profile (`configs/profiles/benchmark.yaml`), which composes onto the workload's agent and runs each task
        in a sandbox the agent creates. A name that spells out a config (`NAME/FLAVOR`) selects exactly that
        config.
        """
        if "/" in name:
            return config_path, False
        instances, _ = self._selected_agent_instances(config_path)
        agent_types = {instance.agent_type for instance in instances}
        if agent_types and workload_agent_types == agent_types:
            return None, False
        profile = Path(config_path).parent / AGENT_BENCHMARK_PROFILE
        if (
            not instances
            or not profile.is_file()
            or any(
                instance.agent_type not in AGENT_SESSION_AGENT_TYPES
                or self._resources_server_reference(instance.server_config) is not None
                for instance in instances
            )
            or workload_agent_types & agent_types
        ):
            return config_path, False
        return str(profile), True

    def unknown_agent_name_advice(self, global_config_dict: DictConfig) -> str | None:
        """What to tell the user whose `agent_name` (`--agent`, or `+agent_name`) names no agent instance of the
        config, or None when it names one or the config has no agent instance.

        For a command that starts the servers of `global_config_dict`. It is advice and not a refusal: rows that
        an environment server routes do not use the name, so such a run still collects, while rows routed by
        agent name fail when they are dispatched. `--agent NAME` alone gets here only with a name that is neither
        an instance nor an agent to run, since `parse` selects an agent to run.
        """
        selected = global_config_dict.get("agent_name")
        instances = sorted(instance.name for instance in self._agent_instances(global_config_dict))
        if not isinstance(selected, str) or not instances or selected in instances:
            return None
        folder = selected.partition("/")[0]
        folders = sorted(
            {
                path.name
                for root in component_search_roots()
                for path in (root / AGENT_SERVER_TYPE_KEY_NAME).glob("*")
                if path.is_dir() and not path.name.startswith(("_", "."))
            }
        )
        message = (
            f"agent_name '{selected}' names no agent instance of this config, so rows routed by agent name will "
            f"not reach an agent. Agent instances: {', '.join(instances)}."
        )
        if selected in folders and any(
            (root / AGENT_SERVER_TYPE_KEY_NAME / selected / "configs" / f"{selected}.yaml").is_file()
            for root in component_search_roots()
        ):
            message += (
                f" `{selected}` is an agent to run, not an instance: pass `--agent {selected}` on its own, without "
                "`--agent-type` or `+agent_name`, to run it in place of the configured agent."
            )
        elif selected in folders:
            message += (
                f" `{selected}` is an agent folder that ships no config of that name: pass one of its configs as "
                f"`--agent {selected}/FLAVOR` (`gym list agents`)."
            )
        elif close := difflib.get_close_matches(folder, [*instances, *folders], n=3):
            message += f" Did you mean {' or '.join(f'`{match}`' for match in close)}?"
        return message

    def _hold_back_late_composed_agent_overrides(
        self,
        global_config_dict: DictConfig,
        held_agent_overrides: DictConfig,
        command_line_only: list[str],
        *,
        selected_agent: str | None = None,
    ) -> None:
        """Move into `held_agent_overrides` the merged instances that only the command line defines and that name
        an instance composition is about to create, now that inheritance has given every agent its type.

        Left in the config, such an override is a partial server under the composed instance's name, and
        composition refuses to give two instances one name.
        """
        candidates = {name for name in command_line_only if name in global_config_dict}
        if not candidates:
            return
        composed_names = self._composed_instance_names(
            global_config_dict, selected_agent=selected_agent, exclude=candidates
        )
        for name in candidates & composed_names:
            with open_dict(global_config_dict), open_dict(held_agent_overrides):
                held_agent_overrides[name] = global_config_dict.pop(name)

    @staticmethod
    def _named_sandbox_provider_blocks(config: DictConfig) -> set[str]:
        """The top-level block names that sandbox provider settings anywhere in `config` point to.

        A setting is `sandbox_provider`, a field whose name ends in `_sandbox_provider` (a server's second
        provider), or `sandbox_provider_ref`. Read without resolving: a setting names a block by its name, as
        the block itself (`${sandbox}`), or through an `oc.select`, whose key names the block when `config` sets
        it and whose default does otherwise; any other interpolation and an inline mapping name no block.
        """
        names: set[str] = set()
        raw = OmegaConf.to_container(config, resolve=False)

        def named(value: object, depth: int = 0) -> str | None:
            if not isinstance(value, str) or depth > 2:
                return None
            value = value.strip()
            if not value.startswith("${"):
                return value or None
            if match := re.fullmatch(r"\$\{\s*([A-Za-z0-9_]+)\s*\}", value):
                return match.group(1)
            if match := re.fullmatch(r"\$\{\s*oc\.select:\s*([^,}]+?)\s*,\s*(.*?)\s*\}", value):
                selected: object = raw
                for part in match.group(1).strip("'\"").split("."):
                    selected = selected.get(part) if isinstance(selected, dict) else None
                if selected is not None:
                    return named(selected, depth + 1)
                default = match.group(2)
                if default[:1] in ("'", '"'):
                    return named(default.strip("'\""), depth + 1)
                # An unquoted default that is not a name (`null`, a boolean, a number) names no block.
                if default in ("null", "true", "false") or re.fullmatch(r"[-+]?[0-9.]+", default):
                    return None
                return named(default, depth + 1)
            return None

        def walk(node: object) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    names_a_block = isinstance(key, str) and (
                        key in ("sandbox_provider", "sandbox_provider_ref") or key.endswith("_sandbox_provider")
                    )
                    if names_a_block:
                        if name := named(value):
                            names.add(name)
                    else:
                        walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(raw)
        return names

    @staticmethod
    def _sandbox_blocks_derived_from(
        config: DictConfig, block_names: set[str], *, with_aliases: bool = False
    ) -> dict[str, list[str]]:
        """Per block name, the top-level blocks written as a copy of it (`_copy`, `_inherit_from`), directly or
        through another copy or an alias (`other: ${block}`). With `with_aliases`, the aliases are listed too.
        Read without resolving, before the directives are applied."""
        raw = OmegaConf.to_container(config, resolve=False)
        sources: dict[str, str] = {}
        aliases: set[str] = set()
        for name, value in raw.items():
            source = None
            if isinstance(value, dict):
                source = value.get(COPY_KEY_NAME) or value.get(INHERIT_FROM_KEY_NAME)
            elif isinstance(value, str) and value.startswith(("${inherit_from:", "${copy:")):
                source = value.partition(":")[2].removesuffix("}")
            elif isinstance(value, str) and (match := re.fullmatch(r"\$\{\s*([A-Za-z0-9_]+)\s*\}", value.strip())):
                source = match.group(1)
                aliases.add(str(name))
            if isinstance(source, str):
                sources[str(name)] = source
        derived: dict[str, list[str]] = {name: [] for name in block_names}
        for name in sources:
            seen, source = {name}, sources[name]
            while source in sources and source not in derived and source not in seen:
                seen.add(source)
                source = sources[source]
            if source in derived and name not in derived and (with_aliases or name not in aliases):
                derived[source].append(name)
        return derived

    def _config_files_view(self, config_files: list[DictConfig]) -> DictConfig:
        """The config files merged with their directives applied, without env.yaml and the command line. Left
        as merged where a directive needs a value only those give."""
        merged = OmegaConf.merge(*config_files) if config_files else DictConfig({})
        try:
            applied = deepcopy(merged)
            self._recursively_swap_keys(applied)
        except Exception:  # noqa: BLE001 - any directive failure means the files alone do not define the blocks
            return merged
        return applied

    @staticmethod
    def _shipped_sandbox_labels(provider_config_path: Path) -> dict[str, dict[str, Any]]:
        """Per provider that ships a config, beside `provider_config_path`'s provider or in a search root, the
        `default_metadata` labels that config sets in its blocks."""
        labels: dict[str, dict[str, Any]] = {}
        # Beside the selected provider's config and in every search root: the replaced provider may ship elsewhere.
        folders = [provider_config_path.parents[2]]
        folders += [root / "nemo_gym" / "sandbox" / "providers" for root in component_search_roots()]
        for path in (path for folder in folders for path in sorted(folder.glob("*/configs/*.yaml"))):
            if path.stem != path.parents[1].name or path.stem in labels:
                continue
            for block in OmegaConf.to_container(_load_config_yaml(path), resolve=False).values():
                if isinstance(block, dict) and isinstance(block.get("default_metadata"), dict):
                    labels.setdefault(path.stem, {}).update(block["default_metadata"])
        return labels

    @staticmethod
    def _hold_sandbox_blocks_to_selected_provider(
        global_config_dict: DictConfig,
        selected: DictConfig,
        derived: Mapping[str, list[str]],
        *,
        config_files: DictConfig,
        existed: set[str],
        shipped_labels: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Leave the selected provider as the only provider of each sandbox block `--sandbox` chose, and of the
        blocks written as a copy of one.

        Runs on the merged config after its directives are applied, so a block is read as the run would read
        it: with what it inherits, and through an alias to another block. A sandbox block holds exactly one
        provider, and resolving one with two fails when the first sandbox is created, after the servers are up.

        - A block the config files already give the selected provider, and nothing else, is left as it is.
        - Otherwise the block's settings stay, the settings given for the selected provider win over the
          provider's own config, and settings for another provider go, with a warning.
        - A copy that no longer carries a provider of the block it copies is another block of the workload.

        `config_files` is the config files' view of the blocks, `existed` the blocks the merged config held
        before its directives were applied, and `shipped_labels` each provider's own `default_metadata`.
        """
        for block_name, shipped in selected.items():
            shipped = OmegaConf.to_container(shipped, resolve=False)
            selected_providers = [key for key in shipped if key not in SANDBOX_BLOCK_SETTINGS_KEYS]
            source_providers: set[str] = set(selected_providers)
            source_moved = source_bare = False
            for target in (block_name, *derived.get(block_name, ())):
                # Selected, not read from the raw config: an alias to another block resolves in the whole config.
                block = OmegaConf.select(global_config_dict, target)
                if block is None and target in existed:
                    # A directive moved the block to another name; the block under that name is held below.
                    source_moved = True
                    continue
                if block is not None and not isinstance(block, DictConfig):
                    logger.warning(
                        f"--sandbox is ignored for the `{target}` block: it is not a mapping of sandbox settings."
                    )
                    continue
                # No config, env.yaml or command line value gives the block: the provider's config is the block.
                settings = OmegaConf.to_container(block, resolve=False) if block is not None else {}
                present = {str(key) for key in settings if key not in SANDBOX_BLOCK_SETTINGS_KEYS}
                if target == block_name:
                    source_providers |= present
                    # A block that held settings and no provider: its copies hold none either.
                    source_bare = block is not None and not present
                elif not source_moved and not present & source_providers and not (source_bare and not present):
                    continue
                dropped = sorted(present - set(selected_providers))
                in_files = OmegaConf.select(config_files, target, default=None, throw_on_resolution_failure=False)
                if (
                    not dropped
                    and isinstance(in_files, DictConfig)
                    and all(key in in_files and key in settings for key in selected_providers)
                ):
                    continue
                held = {key: value for key, value in settings.items() if key in SANDBOX_BLOCK_SETTINGS_KEYS}
                for key in selected_providers:
                    given = settings.get(key)
                    if isinstance(given, dict):
                        # The settings given for the selected provider win over the provider's defaults.
                        given = OmegaConf.to_container(
                            OmegaConf.merge(OmegaConf.create(shipped[key]), OmegaConf.create(given)), resolve=False
                        )
                    held[key] = shipped[key] if given is None else given
                labels, given_labels = shipped.get("default_metadata"), settings.get("default_metadata")
                if isinstance(labels, dict) and isinstance(given_labels, (dict, type(None))):
                    # The selected provider's labels are defaults under the labels given, apart from the ones a
                    # replaced provider's own config set for itself.
                    replaced = {
                        label: value
                        for provider in dropped
                        for label, value in shipped_labels.get(provider, {}).items()
                    }
                    held["default_metadata"] = {
                        **labels,
                        **{
                            label: value
                            for label, value in (given_labels or {}).items()
                            if not (label in replaced and replaced[label] == value)
                        },
                    }
                with open_dict(global_config_dict):
                    global_config_dict[target] = OmegaConf.create(held)
                if dropped:
                    logger.warning(
                        f"--sandbox selected the {', '.join(selected_providers)} provider for the `{target}` block, "
                        "so the settings given for another provider no longer apply: "
                        f"{', '.join(f'{target}.{key}' for key in dropped)}"
                    )

    @staticmethod
    def _apply_held_agent_override(
        held_agent_overrides: Optional[DictConfig], name: str, agent_type: str, composed: DictConfig
    ) -> None:
        """Merge the override held for `name` onto the composed agent, in place, after the bindings."""
        if held_agent_overrides is None:
            return
        override = OmegaConf.select(held_agent_overrides, f"{name}.{AGENT_SERVER_TYPE_KEY_NAME}.{agent_type}")
        with open_dict(held_agent_overrides):
            held_agent_overrides.pop(name, None)
        if not isinstance(override, DictConfig):
            return
        # Struct mode is what makes a field the agent does not declare an error rather than a silent add.
        OmegaConf.set_struct(composed, True)
        composed.merge_with(override)

    @staticmethod
    def _raise_on_unapplied_agent_overrides(held_agent_overrides: Optional[DictConfig], composed_names: set) -> None:
        """Report held overrides that named an instance composition did not produce."""
        unapplied = sorted(name for name in (held_agent_overrides or {}) if name not in composed_names)
        if not unapplied:
            return
        raise UnsupportedAgentOverrideError(
            "Command line overrides name agent instances that do not exist:\n"
            + "\n".join(f"  - {name}" for name in unapplied)
            + "\nUse the instance name the composed config reports, e.g. from `gym env resolve`."
        )

    @staticmethod
    def _carry_over_agent_bindings(original: DictConfig, composed: DictConfig) -> None:
        """Move the environment's bindings onto the composed agent config, in place.

        A binding left explicitly unset is carried over still unset, so it is reported rather than
        silently resolving to whatever the incoming agent happens to declare. It needs its own branch
        because OmegaConf reports a '???' value as absent.
        """
        for key in _COMPOSED_AGENT_CARRY_OVER_KEYS:
            if key in original:
                composed[key] = deepcopy(original[key])
            elif OmegaConf.is_missing(original, key):
                composed[key] = MISSING

    def _raise_on_ignored_agent_type(
        self,
        global_config_dict: DictConfig,
        selected_instances: list[_AgentInstance],
        *,
        profile_advice: str | None = None,
    ) -> None:
        """Refuse an `--agent` or `--agent-type` selection that no task of the composed config runs on.

        Composition puts the selected agent in place of the workload's only when the selected config leaves
        `resources_server.name` unset (`???`) or is a LangGraph agent. Session agents (codex_agent, hermes_agent,
        opencode_agent, ...) set `resources_server: null` instead, so selecting one only adds an instance nothing
        routes to, while every task still runs on the agent the workload binds. Each dataset the run would collect
        (those of type `split`, when the run sets one) must resolve, as rollout dispatch resolves it, to an agent of
        a type the selected config declares. A config that declares no agent instance selects nothing to check, and
        a dataset that cannot be routed is left to data preparation to report.
        `profile_advice` says whether the session agent's benchmark profile would run these tasks, and how to
        select it (`_benchmark_profile_advice`); the message leads with it.
        """
        selected_types = {instance.agent_type for instance in selected_instances}
        if not selected_types:
            return
        loaded = [instance.name for instance in selected_instances if instance.name in global_config_dict]
        bind_name = loaded[0] if len(loaded) == 1 else "<selected agent instance>"
        split = global_config_dict.get("split")
        agent_types = {agent.name: agent.agent_type for agent in self._agent_instances(global_config_dict)}
        mismatches: List[str] = []
        rebinds: List[str] = []
        for owner_name, owner in global_config_dict.items_ex(resolve=False):
            if owner_name in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS or not isinstance(owner, DictConfig):
                continue
            servers = owner.get(RESOURCES_SERVER_TYPE_KEY_NAME, owner.get(AGENT_SERVER_TYPE_KEY_NAME))
            if not isinstance(servers, DictConfig) or len(servers) != 1:
                continue
            server = next(iter(servers.values()))
            datasets = server.get("datasets") if isinstance(server, DictConfig) else None
            for dataset in datasets if isinstance(datasets, ListConfig) else []:
                if not isinstance(dataset, DictConfig) or (split is not None and dataset.get("type") != split):
                    continue
                taskset = dataset.get("taskset")
                try:
                    agent_name = resolve_dataset_agent(
                        global_config_dict, str(owner_name), dataset.get("agent"), taskset=taskset
                    )
                except ConfigError:
                    continue
                agent_type = agent_types.get(agent_name) if agent_name is not None else None
                if agent_type is None or agent_type in selected_types:
                    continue
                source = f"taskset {taskset!r}" if taskset is not None else f"dataset {dataset.get('name')!r}"
                environment_name = taskset_environment_server_name(global_config_dict, taskset)
                if environment_name is None:
                    mismatches.append(f"  - {source} of {owner_name} runs on {agent_name} ({agent_type})")
                    continue
                server_type = next(iter(global_config_dict[environment_name][ENVIRONMENT_SERVER_TYPE_KEY_NAME]))
                mismatches.append(
                    f"  - {source} of {owner_name} routes to {environment_name}, which runs {agent_name} ({agent_type})"
                )
                rebinds.append(
                    f"++{environment_name}.{ENVIRONMENT_SERVER_TYPE_KEY_NAME}.{server_type}.{AGENT_SERVER_REF_KEY_NAME}"
                    f".name={bind_name}"
                )
        if not mismatches:
            return

        selected = ", ".join(f"{instance.name} ({instance.agent_type})" for instance in selected_instances)
        listing = "\n".join(dict.fromkeys(mismatches))
        message = (
            f"--agent loaded {selected}, but these tasks would still run on another agent:\n{listing}\n\n"
            + (f"{profile_advice}\n\n" if profile_advice else "")
            + "An agent can be put in place of a benchmark's agent by name when it is a plain agent (its config "
            "leaves `resources_server.name` unset, `???`), a LangGraph agent, or an agent that ships a benchmark "
            "profile (`configs/profiles/benchmark.yaml`)."
            + ("" if profile_advice else " The selected agent is none of these, so nothing in this run would use it.")
            + " Drop --agent to run the benchmark's own agent, or run a config that pairs the two: `gym list "
            "benchmarks` lists the benchmark configs that ship, and 'Swap the agent or the benchmark' in the "
            "Integrate Existing Agents guide shows how to write one."
        )
        if rebinds:
            message += (
                "\nTo bind it from the command line, override the Environment Server's agent_server; the routed "
                "resources server's `allowed_agents` must list the agent, or pass --allow-unsupported-pairing:\n"
                + "\n".join(f"  {rebind}" for rebind in dict.fromkeys(rebinds))
            )
        raise AgentCompositionError(message)

    def _front_agents_without_environment_server(self, global_config_dict: DictConfig) -> None:
        """Give every agent an environment server, since rollout collection reaches agents only through one.

        Runs after composition, so every agent left is one a run can dispatch to.
        An agent that no environment server names gets a generated `legacy_agent` relay.
        The relay is the same block that scripts/add_legacy_agent_environment_servers.py declares.
        One deprecation warning lists every generated relay and how to declare it.
        This keeps configs written before environment servers running.
        With `error_on_agent_without_environment_server` set, such an agent is an error instead.

        Only agents with no environment server are touched.
        A generated relay therefore never makes an agent's routing ambiguous, and no existing reference is rewritten.
        """
        with_environment_server = set()
        for instance in global_config_dict.values():
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            if not isinstance(servers, DictConfig):
                continue
            for server in servers.values():
                if not isinstance(server, DictConfig):
                    continue
                for reference in environment_server_agent_refs(server):
                    if reference.get("name") is not None:
                        with_environment_server.add(reference["name"])

        without_environment_server = sorted(
            agent.name
            for agent in self._agent_instances(global_config_dict)
            if not self._is_unbound_agent(agent.server_config)
            and agent.name not in with_environment_server
            and agent.server_config.get("entrypoint") is not None
        )
        if not without_environment_server:
            return

        if global_config_dict.get(ERROR_ON_AGENT_WITHOUT_ENVIRONMENT_SERVER_KEY_NAME, False):
            listing = "\n".join(f"  - {name}" for name in without_environment_server)
            raise AgentWithoutEnvironmentServerError(
                f"""Agent instance(s) have no environment server, so rollout collection cannot reach them:
{listing}

Declare one for each, naming the agent in its `{AGENT_SERVER_REF_KEY_NAME}` reference.
To add them automatically, run `python scripts/add_legacy_agent_environment_servers.py <your config paths>` from a NeMo Gym checkout.
Unset {ERROR_ON_AGENT_WITHOUT_ENVIRONMENT_SERVER_KEY_NAME} to generate a legacy_agent relay for each instead, with a deprecation warning."""
            )

        agent_types = {agent.name: agent.agent_type for agent in self._agent_instances(global_config_dict)}
        generated = {}
        for agent_name in without_environment_server:
            server_name = legacy_environment_server_name(agent_name, agent_types[agent_name])
            if server_name in global_config_dict or server_name in generated.values():
                server_name = f"{agent_name}{LEGACY_ENVIRONMENT_SERVER_SUFFIX}"
            while server_name in global_config_dict:
                server_name = f"{server_name}{LEGACY_ENVIRONMENT_SERVER_SUFFIX}"
            with open_dict(global_config_dict):
                global_config_dict[server_name] = legacy_environment_server_block(agent_name)
            generated[agent_name] = server_name

        logger.warning(agents_without_environment_server_deprecation(generated))

    def raise_on_missing_values(self, global_config_dict: DictConfig) -> None:
        """Fail fast with one actionable error listing every unset '???' value.

        Without this, the first unset value surfaces deep in the run pipeline as an opaque
        omegaconf MissingMandatoryValue, one field at a time and with no override guidance.
        """
        missing_paths = self.collect_missing_value_paths(global_config_dict)
        if not missing_paths:
            return

        missing_list = "\n".join(f"  - {p}" for p in missing_paths)
        override_examples = "\n".join(f"  ++{p}=<value>" for p in missing_paths[:3])
        raise ConfigMissingValuesError(
            f"""{len(missing_paths)} required config value(s) are unset (still '???') after merging:
{missing_list}

Provide each value via a CLI override, in env.yaml, or in a config you pass via config_paths.
For example, on the command line:
{override_examples}"""
        )

    def _recursively_swap_keys(self, dict_config: DictConfig) -> None:
        frozen_dict_config = deepcopy(dict_config)
        original_agents = {agent.name for agent in self._agent_instances(frozen_dict_config)}
        original_resources = {
            name
            for name, instance in frozen_dict_config.items_ex(resolve=False)
            if isinstance(instance, DictConfig)
            and isinstance(instance.get(RESOURCES_SERVER_TYPE_KEY_NAME), DictConfig)
        }
        destinations: dict[str, list[str]] = defaultdict(list)
        # Only a top-level move retargets an environment participant. Copies and
        # nested inheritance keep the original binding; multiple destinations need an explicit choice.
        for name, value in frozen_dict_config.items_ex(resolve=False):
            source = None
            if isinstance(value, str) and value.startswith("${inherit_from:"):
                source = value.removeprefix("${inherit_from:").removesuffix("}")
            elif isinstance(value, DictConfig) and not OmegaConf.is_missing(value, INHERIT_FROM_KEY_NAME):
                source = value.get(INHERIT_FROM_KEY_NAME)
            if isinstance(source, str) and source in original_agents | original_resources:
                destinations[source].append(name)

        with open_dict(dict_config):
            self._recursively_swap_keys_helper(dict_config, dict_config, frozen_dict_config)
            self._retarget_environment_resources(
                dict_config,
                {source: targets for source, targets in destinations.items() if source in original_resources},
            )
            final_agents = {agent.name for agent in self._agent_instances(dict_config)}
            destinations = {
                source: [target for target in targets if target in final_agents]
                for source, targets in destinations.items()
                if source in original_agents
            }
            renames = {
                source: targets[0]
                for source, targets in destinations.items()
                if source not in dict_config and len(targets) == 1
            }
            ambiguous = {
                source: targets
                for source, targets in destinations.items()
                if source not in dict_config and len(targets) > 1
            }
            if ambiguous:
                self._raise_on_ambiguous_environment_agent_renames(dict_config, ambiguous)
            if renames:
                self._retarget_environment_servers(dict_config, renames)

    @staticmethod
    def _retarget_environment_resources(dict_config: DictConfig, destinations: dict[str, list[str]]) -> None:
        # The Environment Server owns its resources binding. Follow only a consumed resources
        # instance, without consulting the agent's compatibility /run configuration.
        destinations = {
            source: [
                target
                for target in targets
                if isinstance(dict_config.get(target), DictConfig)
                and isinstance(dict_config[target].get(RESOURCES_SERVER_TYPE_KEY_NAME), DictConfig)
            ]
            for source, targets in destinations.items()
            if source not in dict_config
        }
        for name, instance in dict_config.items_ex(resolve=False):
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            if not isinstance(servers, DictConfig):
                continue
            for server_type, server in servers.items_ex(resolve=False):
                if not isinstance(server, DictConfig):
                    continue
                for field, reference in server.items_ex(resolve=False):
                    if not isinstance(reference, DictConfig):
                        continue
                    if OmegaConf.is_missing(reference, "type") or OmegaConf.is_missing(reference, "name"):
                        continue
                    if reference.get("type") != RESOURCES_SERVER_TYPE_KEY_NAME and not (
                        field == "resources_server" and reference.get("type") is None
                    ):
                        continue
                    source = reference.get("name")
                    targets = destinations.get(source, [])
                    if len(targets) == 1:
                        reference["name"] = targets[0]
                    elif len(targets) > 1:
                        path = f"{name}.{ENVIRONMENT_SERVER_TYPE_KEY_NAME}.{server_type}.{field}.name"
                        raise AmbiguousResourcesRenameError(
                            f"Resources server '{source}' was inherited into several names: "
                            f"{', '.join(repr(target) for target in targets)}. "
                            f"'{path}' still references '{source}'. "
                            "Set this Environment Server's resources reference to the intended instance."
                        )

    @staticmethod
    def _raise_on_ambiguous_environment_agent_renames(
        dict_config: DictConfig, ambiguous: Dict[str, List[str]]
    ) -> None:
        # Several benchmarks may inherit the same agent. Only a reference still naming
        # the removed source requires the user to choose a destination.
        for name, instance in dict_config.items_ex(resolve=False):
            if not isinstance(instance, DictConfig):
                continue
            servers = instance.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME)
            if not isinstance(servers, DictConfig):
                continue
            for server_type, server in servers.items_ex(resolve=False):
                if not isinstance(server, DictConfig):
                    continue
                for field, reference in server.items_ex(resolve=False):
                    if not isinstance(reference, DictConfig):
                        continue
                    if OmegaConf.is_missing(reference, "type") or OmegaConf.is_missing(reference, "name"):
                        continue
                    if reference.get("type") != AGENT_SERVER_TYPE_KEY_NAME and not (
                        field == AGENT_SERVER_REF_KEY_NAME and reference.get("type") is None
                    ):
                        continue
                    source = reference.get("name")
                    if source in ambiguous:
                        targets = ", ".join(repr(target) for target in ambiguous[source])
                        path = f"{name}.{ENVIRONMENT_SERVER_TYPE_KEY_NAME}.{server_type}.{field}.name"
                        raise AmbiguousAgentRenameError(
                            f"Agent '{source}' was inherited into several names: {targets}. "
                            f"'{path}' still references '{source}'. "
                            f"Give each new agent its own environment server that inherits '{name}' "
                            "and references that agent, or point this field at the one agent that should use "
                            "this server and ensure the other agents also have environment servers."
                        )

    def _recursively_swap_keys_helper(
        self,
        dict_config: DictConfig,
        original_dict_config: DictConfig,
        frozen_dict_config: DictConfig,
        inherit_chain: tuple[str, ...] = (),
    ) -> None:
        # items_ex(resolve=False) yields raw values: directive strings like "${inherit_from:...}"
        # come back unresolved (so the swap detection below still matches), and a missing ('???')
        # leaf is returned as-is instead of raising MissingMandatoryValue mid-swap. Any genuinely
        # unset values are reported together by raise_on_missing_values, which runs after this pass.
        for k, v in list(dict_config.items_ex(resolve=False)):
            if k not in dict_config:
                # An earlier sibling's `_inherit_from` moved this entry; resolving it again would re-add it.
                continue
            is_delete_property = isinstance(v, DictConfig) and DELETE_KEY_KEY_NAME in v

            if is_delete_property:
                keys_to_delete = v.pop(DELETE_KEY_KEY_NAME).split(",")
                keys_to_delete = set(map(str.strip, keys_to_delete))

                # Delete first so we don't resolve the deleted keys
                # but only delete keys that are present in case the key-to-delete comes from a downstream inherit or swap
                existing_keys = set(k for k in keys_to_delete if k in v)
                for key in existing_keys:
                    v.pop(key)
                keys_to_delete -= existing_keys

            if isinstance(v, (DictConfig, dict)):
                self._recursively_swap_keys_helper(v, original_dict_config, frozen_dict_config, inherit_chain)
            elif isinstance(v, (ListConfig, list)):
                # Iterate without resolving so a missing ('???') element doesn't raise mid-swap (it's
                # a scalar, so it's skipped here and reported later by raise_on_missing_values).
                for i in range(len(v)):
                    if isinstance(v, ListConfig) and OmegaConf.is_missing(v, i):
                        continue
                    inner_v = v[i]
                    if isinstance(inner_v, (DictConfig, dict)):
                        self._recursively_swap_keys_helper(
                            inner_v, original_dict_config, frozen_dict_config, inherit_chain
                        )

            # e.g. ${inherit_from:grpo.num_prompts_per_step}
            is_swap_str = isinstance(v, str) and v.startswith("${inherit_from:")
            is_swap_property = isinstance(v, DictConfig) and INHERIT_FROM_KEY_NAME in v
            is_swap = is_swap_str or is_swap_property

            is_copy_str = isinstance(v, str) and v.startswith("${copy:")
            is_copy_property = isinstance(v, DictConfig) and COPY_KEY_NAME in v
            is_copy = is_copy_str or is_copy_property
            if not (is_swap or is_copy):
                continue

            if is_swap_str:
                path_to_swap = v.removeprefix("${inherit_from:").removesuffix("}")
            elif is_swap_property:
                path_to_swap = v.pop(INHERIT_FROM_KEY_NAME)

            if is_copy_str:
                path_to_swap = v.removeprefix("${copy:").removesuffix("}")
            elif is_copy_property:
                path_to_swap = v.pop(COPY_KEY_NAME)

            path_to_swap = path_to_swap.split(".")

            # Pop the swapped value. A '???' leaf or ancestor on the source path comes back as the
            # _MISSING_REF sentinel (not a dict/str), so guard the .pop()/.merge() that would crash on it.
            dict_containing_key_to_swap = self._recursive_index_dict_using_path(
                original_dict_config, path_to_swap[:-1]
            )
            if is_swap and dict_containing_key_to_swap is not _MISSING_REF:
                # Pop with a default since multiple configs may refer to the same path
                # We don't want to pop if it's just a copy
                dict_containing_key_to_swap.pop(path_to_swap[-1], None)

            swapped_value = self._recursive_index_dict_using_path(frozen_dict_config, path_to_swap)

            # If the source (leaf or an ancestor) is unset, the target inherits MISSING; skip the
            # property-merge and _delete_key handling and let raise_on_missing_values report it.
            if dict_containing_key_to_swap is _MISSING_REF or swapped_value is _MISSING_REF:
                dict_config[k] = "???"
                continue

            # The source is read from the frozen copy, so its own directives are still raw. In a chain
            # (target -> source -> base) the source's `_inherit_from` would otherwise reach the target
            # unresolved, so resolve a copy of the source first.
            if isinstance(swapped_value, DictConfig):
                swapped_value = self._resolve_swap_source(
                    swapped_value, path_to_swap, original_dict_config, frozen_dict_config, inherit_chain
                )

            if is_swap_property or is_copy_property:
                swapped_value = OmegaConf.merge(swapped_value, v)

            dict_config[k] = swapped_value

            if is_delete_property:
                # Enforce that every key-to-delete exists
                for key in keys_to_delete:
                    dict_config[k].pop(key)

    def _resolve_swap_source(
        self,
        source: DictConfig,
        path: List[str],
        original_dict_config: DictConfig,
        frozen_dict_config: DictConfig,
        inherit_chain: tuple[str, ...],
    ) -> DictConfig:
        """Return ``source`` with its own swap, copy and delete directives applied, leaving the frozen copy intact."""
        source_path = ".".join(path)
        if source_path in inherit_chain:
            cycle = " -> ".join((*inherit_chain, source_path))
            raise InheritCycleError(f"Config inheritance forms a cycle: {cycle}")
        holder = DictConfig({path[-1]: deepcopy(source)})
        self._recursively_swap_keys_helper(
            holder, original_dict_config, frozen_dict_config, (*inherit_chain, source_path)
        )
        return holder[path[-1]]

    def _recursive_index_dict_using_path(self, dict_config: DictConfig, path: List[str]) -> "DictConfig | object":
        for k in path:
            # Use _get_node so a referenced value that is unset ('???') can be detected without
            # resolving it (indexing a MISSING leaf would raise an opaque error). A genuinely
            # absent key still errors clearly.
            node = dict_config._get_node(k) if isinstance(dict_config, DictConfig) else None
            if node is None:
                raise InheritPathNotFoundError(f"Path specified does not exist in config: {path}")

            # The referenced value (or an ancestor of it) is unset. Return the _MISSING_REF sentinel
            # so the caller makes the swap/copy/inherit target '???' too (instead of calling .pop()/
            # OmegaConf.merge() on a bare string and crashing); raise_on_missing_values then reports
            # it with an actionable message instead of an opaque interpolation error.
            if OmegaConf.is_missing(dict_config, k):
                return _MISSING_REF

            dict_config = dict_config[k]

        return dict_config

    def parse(self, parse_config: Optional[GlobalConfigDictParserConfig] = None) -> DictConfig:
        if parse_config is None:
            parse_config = GlobalConfigDictParserConfig()

        cli_global_config_dict = (
            DictConfig(dict()) if parse_config.skip_load_from_cli else self.parse_global_config_dict_from_cli()
        )
        # @bxyu-nvidia: Hydra returns `cli_global_config_dict` as a struct, but this causes problems in downstream swapping/merging.
        OmegaConf.set_struct(cli_global_config_dict, False)

        # The config `--agent-type` loaded. Its LangGraph agent is the one composition puts in place of the workload's
        # agent, and after composition the workload must run the selected agent (see _raise_on_ignored_agent_type).
        selected_config_path = cli_global_config_dict.pop("_selected_agent_config", None)
        selected_instances, selected_agent = self._selected_agent_instances(selected_config_path)
        # `--agent NAME` on a command that starts servers and collects rollouts, and the config NAME would load
        # as an agent to run, if it is one. Which it is depends on the loaded configs (decided below).
        named_agent = cli_global_config_dict.pop("_agent", None)
        named_agent_config_path = cli_global_config_dict.pop("_agent_type_config", None)
        # A command that starts servers without collecting rollouts has no instance to collect from.
        named_agent_only_selects = bool(cli_global_config_dict.pop("_agent_only_selects", False))
        named_agent_profile = False

        # The provider config `--sandbox` loaded for a run that composes its servers from configs.
        selected_sandbox_config_path = cli_global_config_dict.pop("_selected_sandbox_config", None)

        # Command line overrides function input.
        initial_global_config_dict = OmegaConf.create(parse_config.initial_global_config_dict or dict())
        global_config_dict: DictConfig = OmegaConf.merge(initial_global_config_dict, cli_global_config_dict)

        # Load the env.yaml config. We load it early so that people can use it to conveniently store config paths.
        # Search NEMO_GYM_EXTRA_ROOTS, cwd, then the install root.
        if parse_config.dotenv_path:
            dotenv_path = parse_config.dotenv_path
        else:
            dotenv_path = _resolve_under_cwd_or_install("env.yaml")

        dotenv_extra_config = DictConfig({})
        if dotenv_path.exists() and not parse_config.skip_load_from_dotenv:
            dotenv_extra_config = _load_config_yaml(dotenv_path)

        merged_config_for_config_paths = OmegaConf.merge(dotenv_extra_config, global_config_dict)
        ta = TypeAdapter(List[str])
        config_paths = merged_config_for_config_paths.get(CONFIG_PATHS_KEY_NAME) or []
        try:
            config_paths = ta.validate_python(config_paths)
        except ValidationError as e:
            raise MalformedConfigPathsError(
                f"""'{CONFIG_PATHS_KEY_NAME}' must be a list of paths. Got: {config_paths!r}.
Pass each config with --config (it builds the list for you), e.g.:
  gym env start --config resources_servers/<env>/configs/<env>.yaml"""
            ) from e

        # Returned in merge order: a config follows everything it pulled in, so it
        # overrides them; siblings in listed order, so a later one overrides earlier.
        requested_config_paths = list(config_paths)
        config_paths, extra_configs = self.load_extra_config_paths(config_paths)
        if named_agent is not None:
            layers = (dotenv_extra_config, initial_global_config_dict, cli_global_config_dict)
            try:
                loaded_instances, workload_agent_types = self._loaded_agent_instances(extra_configs, *layers)
            except InheritPathNotFoundError:
                # The workload inherits from a block that only the agent's own config supplies.
                if named_agent_config_path is None:
                    raise
                loaded_instances, _ = self._loaded_agent_instances(
                    extra_configs, *layers, also_load=self.load_extra_config_paths([named_agent_config_path])[1]
                )
                # The workload needs the agent's config loaded, so the name always selects it.
                workload_agent_types = set()
            if named_agent in loaded_instances:
                # The workload's own instance: the one to collect from. A command that only starts the servers
                # has nothing to select, and starts the workload as its configs wrote it.
                # An `agent_name` the command line also gives is the more specific choice, null included.
                if not named_agent_only_selects and "agent_name" not in cli_global_config_dict:
                    cli_global_config_dict["agent_name"] = named_agent
            elif named_agent_config_path is not None:
                # Selected as `--agent-type` selects it: loaded after the other configs and checked below. The
                # plain name of a session agent selects its benchmark profile, and a workload that already runs
                # only that agent keeps it (`_config_for_named_agent`).
                named_config_path, named_agent_profile = self._config_for_named_agent(
                    named_agent, named_agent_config_path, workload_agent_types
                )
                if named_config_path is not None:
                    selected_config_path = named_config_path
                    selected_instances, selected_agent = self._selected_agent_instances(selected_config_path)
                    config_paths, extra_configs = self.load_extra_config_paths(
                        [*requested_config_paths, selected_config_path]
                    )
            elif named_agent_only_selects:
                raise AgentCompositionError(
                    f"--agent {named_agent} names neither an agent to run (`gym list agents`) nor an agent instance "
                    f"of the loaded configs ({', '.join(loaded_instances) or 'none'})."
                )
            else:
                # Neither: kept as the instance name it was before this flag could select an agent, so a run that
                # does not route by agent name resolves as it did. `unknown_agent_name_advice` reports it.
                cli_global_config_dict.setdefault("agent_name", named_agent)

        if selected_sandbox_config_path:
            # The selected provider becomes the only provider of the blocks of the same name that this run
            # creates sandboxes from. Nothing is merged here: the merged block is held to the selected provider
            # once the configs' directives are applied, with the provider's config as the defaults under what
            # the configs give (`_hold_sandbox_blocks_to_selected_provider`).
            selected_sandbox_config = _load_config_yaml(selected_sandbox_config_path)
            loaded_blocks = OmegaConf.merge(*extra_configs) if extra_configs else DictConfig({})
            # A block is this run's when a config file, env.yaml or the command line names it as a sandbox
            # provider or defines it, or when the agent selection's own config loads it. A server that names the
            # block only through the default of its config class is not seen here, so the run says what to set.
            # A provider config binds one block name, so a server that names another block keeps the provider
            # its config wrote, and the run says so.
            agent_blocks = (
                OmegaConf.merge(*self.load_extra_config_paths([selected_config_path])[1])
                if selected_config_path
                else DictConfig({})
            )
            run_blocks = OmegaConf.merge(loaded_blocks, dotenv_extra_config, cli_global_config_dict)
            named_blocks = self._named_sandbox_provider_blocks(run_blocks)
            # A block written as a copy of a selected block, or as an alias to one, directly or through
            # other copies and aliases, follows it. Read from the raw config: an alias to a block this flag
            # supplies does not resolve before the merge.
            selected_names = {str(name) for name in selected_sandbox_config}
            following = {
                name: set(names)
                for name, names in self._sandbox_blocks_derived_from(
                    run_blocks, selected_names, with_aliases=True
                ).items()
            }
            used_blocks = named_blocks | set(agent_blocks) | {str(name) for name in run_blocks}
            # A block is also this run's when a server names a block that follows it.
            used_blocks |= {name for name in selected_names if named_blocks & following[name]}
            for block_name in [name for name in selected_sandbox_config if name not in used_blocks]:
                selected_sandbox_config.pop(block_name)
                other_blocks = ", ".join(f"`{name}`" for name in sorted(named_blocks))
                logger.warning(
                    f"--sandbox is ignored: it chooses the provider of the `{block_name}` block, and no config "
                    "file, env.yaml or command line value of this run names or defines that block. For a server "
                    f"that creates sandboxes from it by default, set its `sandbox_provider: {block_name}`."
                    + (
                        f" Sandboxes created from {other_blocks} keep the provider their config sets."
                        if other_blocks
                        else ""
                    )
                )
            kept_blocks = sorted(
                named_blocks
                - {str(name) for name in selected_sandbox_config}
                - {name for names in following.values() for name in names}
            )
            if kept_blocks and selected_sandbox_config:
                logger.warning(
                    f"--sandbox chooses the provider of the {', '.join(f'`{name}`' for name in selected_sandbox_config)} "
                    f"block. Sandboxes created from {', '.join(f'`{name}`' for name in kept_blocks)} keep the "
                    "provider their config sets."
                )
            selected_sandbox_blocks = OmegaConf.create(OmegaConf.to_container(selected_sandbox_config, resolve=False))

        # An agent override naming an instance no config file defines is addressed to one composition is about
        # to create, so it is held back from the merge below, which has nowhere to put it, and applied there
        # instead. env.yaml and the command line can both carry one; the command line's wins.
        config_files_dict = OmegaConf.merge(*extra_configs, initial_global_config_dict)
        held_dotenv_overrides = self._hold_back_composed_agent_overrides(
            dotenv_extra_config, config_files_dict, selected_agent=selected_agent
        )
        # An env.yaml block for an instance a config file defines tunes that instance, as before: it stays in
        # the merge even when composition reuses the instance's name.
        for name in [name for name in held_dotenv_overrides if name in config_files_dict]:
            with open_dict(dotenv_extra_config), open_dict(held_dotenv_overrides):
                dotenv_extra_config[name] = held_dotenv_overrides.pop(name)
            # The agent composition puts under that name takes the instance's place without them, apart from
            # the bindings composition carries over from it.
            agents = dotenv_extra_config[name].get("responses_api_agents")
            left_out = sorted(
                {
                    f"{agent_type}.{key}"
                    for agent_type, settings in (agents.items() if isinstance(agents, DictConfig) else ())
                    if isinstance(settings, DictConfig)
                    for key in settings
                    if key not in _COMPOSED_AGENT_CARRY_OVER_KEYS
                }
            )
            if left_out:
                logger.warning(
                    f"The env.yaml settings {', '.join(f'`{key}`' for key in left_out)} for `{name}` are not "
                    "applied: another agent config of this run takes the place of that agent. A setting that "
                    f"agent's config declares can be given on the command line (`++{name}.responses_api_agents...`)."
                )

        # Dot env overrides previous configs
        extra_configs_from_files = list(extra_configs)
        extra_configs.append(dotenv_extra_config)

        # Merge config dicts
        # global_config_dict is the last config arg here since we want command line args to override everything else.
        loaded_config_dict = OmegaConf.merge(*extra_configs, initial_global_config_dict)
        held_agent_overrides = OmegaConf.merge(
            held_dotenv_overrides,
            self._hold_back_composed_agent_overrides(
                cli_global_config_dict, loaded_config_dict, selected_agent=selected_agent
            ),
        )
        # Rebuilt rather than reused: the command line dict was trimmed after the early merge above.
        global_config_dict = OmegaConf.merge(
            *extra_configs, OmegaConf.merge(initial_global_config_dict, cli_global_config_dict)
        )

        # Update the config paths after postprocessing
        if config_paths:
            with open_dict(global_config_dict):
                global_config_dict[CONFIG_PATHS_KEY_NAME] = config_paths

        if selected_sandbox_config_path:
            # A block nothing defines is the provider's own config. It goes in before the directives are
            # applied, so that a copy of it resolves.
            for name, shipped_block in selected_sandbox_blocks.items():
                if name not in global_config_dict:
                    with open_dict(global_config_dict):
                        global_config_dict[name] = deepcopy(shipped_block)
            # Read before the directives are applied: which blocks are copies of a selected block, and which
            # blocks exist at all (a directive may move one to another name).
            derived_sandbox_blocks = self._sandbox_blocks_derived_from(
                global_config_dict, {str(name) for name in selected_sandbox_blocks}
            )
            existing_blocks = {str(name) for name in global_config_dict}
        self._recursively_swap_keys(global_config_dict)
        if selected_sandbox_config_path:
            self._hold_sandbox_blocks_to_selected_provider(
                global_config_dict,
                selected_sandbox_blocks,
                derived_sandbox_blocks,
                config_files=self._config_files_view(extra_configs_from_files),
                existed=existing_blocks,
                shipped_labels=self._shipped_sandbox_labels(Path(selected_sandbox_config_path)),
            )
        # An agent that inherits its implementation (`_inherit_from`) has no agent type until the swap above, so
        # the overrides addressed to the instance composed from it could not be recognized before the merge.
        self._hold_back_late_composed_agent_overrides(
            global_config_dict,
            held_agent_overrides,
            [name for name in cli_global_config_dict if name not in loaded_config_dict]
            + [name for name in dotenv_extra_config if name not in config_files_dict],
            selected_agent=selected_agent,
        )

        # Must run after the swap above (inherited bindings must exist to carry over) and before the
        # missing-value check below (it removes the unbound agent instance that still carries '???').
        # NOTE(martas): this is the logic for legacy config structure. after migration
        # to environment servers, this should be updated.
        # Worked out before composition, which leaves a selection that nothing runs as it found it.
        profile_advice = self._benchmark_profile_advice(
            global_config_dict, selected_config_path, selected_instances, selected_agent=selected_agent
        )
        if named_agent_profile:
            # The plain name asks for the agent, not for a config: refuse a workload its profile would not run
            # in a sandbox the agent creates, instead of composing onto it.
            obstacle, _ = self._benchmark_profile_obstacle(global_config_dict, named_agent)
            if obstacle:
                raise AgentCompositionError(
                    f"--agent {named_agent} cannot run these tasks. {obstacle}\n\n"
                    "Drop --agent to run the configured agent, or run a config that binds the selected one: "
                    "`gym list benchmarks` lists the benchmark configs that ship, and 'Swap the agent or the "
                    "benchmark' in the Integrate Existing Agents guide shows how to write one."
                )
        self.compose_unbound_agent(global_config_dict, held_agent_overrides, selected_agent=selected_agent)
        global_config_dict = OmegaConf.merge(global_config_dict, held_agent_overrides)

        # Fail fast with one actionable error if any required value is still '???'. Runs *after*
        # _recursively_swap_keys so that _delete_key/_inherit_from/_copy have been applied first —
        # a '???' in a deleted or overwritten branch is not reported. Otherwise the first unset
        # value surfaces as an opaque MissingMandatoryValue deep in the pipeline.
        self.raise_on_missing_values(global_config_dict)
        # Before the relays below, so an ignored selection fails before the warning about its unrouted instance.
        self._raise_on_ignored_agent_type(global_config_dict, selected_instances, profile_advice=profile_advice)
        # NOTE(martas): this is for catching agents not attached to an environment server
        self._front_agents_without_environment_server(global_config_dict)

        # TODO @bxyu-nvidia: We need a better way of handling dummy model configs
        with open_dict(global_config_dict):
            for top_level_value in global_config_dict.values():
                if not (
                    isinstance(top_level_value, (DictConfig))
                    and "responses_api_models" in top_level_value
                    # We check `len(top_level_value) > 1` in case the policy model is inherited from.
                    and (len(top_level_value) > 1 or len(top_level_value["responses_api_models"]) > 1)
                    and "dummy_model" in top_level_value["responses_api_models"]
                ):
                    continue

                dummy_value = top_level_value["responses_api_models"].pop("dummy_model")
                actual_key = next(iter(top_level_value["responses_api_models"]))
                top_level_value["responses_api_models"][actual_key] = OmegaConf.merge(
                    dummy_value, top_level_value["responses_api_models"][actual_key]
                )

        # Almost-server detection and reporting
        almost_servers = self.detect_and_report_almost_servers(global_config_dict)

        if almost_servers:
            # Diagnostics go to stderr so that `--json` output on stdout stays machine-readable.
            rich.print("[yellow]═══════════════════════════════════════════════════[/yellow]", file=sys.stderr)
            rich.print("[yellow]Configuration Warnings: Almost-Servers Detected[/yellow]", file=sys.stderr)
            rich.print("[yellow]═══════════════════════════════════════════════════[/yellow]", file=sys.stderr)

            for server_name, error in almost_servers:
                rich.print(format_almost_server_warning(server_name, error), file=sys.stderr)

            rich.print("[yellow]═══════════════════════════════════════════════════[/yellow]\n", file=sys.stderr)

            error_on_almost_servers = global_config_dict.get("error_on_almost_servers", True)
            if error_on_almost_servers:
                config_dict_to_log = deepcopy(global_config_dict)
                recursively_hide_secrets(config_dict_to_log)
                config_to_log_yaml = OmegaConf.to_yaml(config_dict_to_log)

                error_msg = f"""Found {len(almost_servers)} almost-server(s) with validation errors. Fix the issues above or set error_on_almost_servers=false to bypass this error.
Found global config dict yaml:
{config_to_log_yaml}"""

                raise AlmostServerError(error_msg)

        server_instance_configs = self.filter_for_server_instance_configs(global_config_dict)
        self.raise_on_unsupported_model_pairings(global_config_dict)

        with open_dict(global_config_dict):
            use_absolute_ip = global_config_dict.setdefault(USE_ABSOLUTE_IP, False)
        # An explicit address wins, including on machines whose short hostname has no DNS entry.
        default_host = global_config_dict.get(DEFAULT_HOST_KEY_NAME)
        if not default_host and use_absolute_ip and not parse_config.offline:
            hostname = gethostname()
            address_hint = (
                "Set +default_host=<host address reachable from the sandbox>, or set +use_absolute_ip=false "
                "only when the caller shares the servers' network namespace."
            )
            # Only a task-folder run falls back to the default route's address, and only scoped to the servers a
            # sandbox must reach: unscoped, that address would reach every server, the head server's config endpoint
            # included. Every other config fails here as it always has and names its address itself.
            route_fallback = bool(global_config_dict.get(ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME)) and (
                global_config_dict.get(ABSOLUTE_IP_SERVER_TYPES_KEY_NAME) is not None
            )
            try:
                resolved = gethostbyname(hostname)
            except OSError as exc:
                if not route_fallback:
                    raise ConfigError(
                        f"Cannot resolve host {hostname!r} for use_absolute_ip=true. {address_hint}"
                    ) from exc
                resolved = None
            if resolved is not None and _advertisable(resolved):
                default_host = resolved
            elif not route_fallback:
                raise ConfigError(
                    f"Host {hostname!r} resolves to {resolved}, which cannot advertise this host to a sandbox. "
                    f"{address_hint}"
                )
            else:
                # Laptops and desktops: a macOS `*.local` name often has no DNS entry, and Debian/Ubuntu map the
                # hostname to 127.0.1.1. The address of the interface the default route leaves through is what a
                # local container (Docker's bridge) or another machine reaches this host on. Only the server
                # types `absolute_ip_server_types` names move to it (a task-folder run names the model server).
                found = "does not resolve" if resolved is None else f"resolves to {resolved}"
                default_host = _default_route_address()
                if default_host is None:
                    raise ConfigError(
                        f"Host {hostname!r} {found}, and no non-loopback address was found on the default route, "
                        f"so use_absolute_ip=true cannot advertise this host to a sandbox. {address_hint}"
                    )
                logger.warning(
                    "Host %r %s; advertising %s, the address of the default route's interface, to sandboxes. "
                    "Set +default_host=<address> if they reach this host on another address.",
                    hostname,
                    found,
                    default_host,
                )
        # `absolute_ip_server_types` scopes the resolved address to the servers a sandbox must reach (a Harbor run
        # names the model server): the head server, whose unauthenticated config endpoint returns the merged
        # config, and every other server stay on loopback as without `use_absolute_ip`. An explicit
        # `default_host` is the broader opt-in and applies to every server, as does an unset list.
        host_by_server_type: dict[str, str] = {}
        server_types = global_config_dict.get(ABSOLUTE_IP_SERVER_TYPES_KEY_NAME)
        if server_types is not None:
            if isinstance(server_types, str) or not isinstance(server_types, Sequence):
                raise ConfigError(
                    f"`{ABSOLUTE_IP_SERVER_TYPES_KEY_NAME}` must be a list of server types "
                    f"({', '.join(SERVER_TYPE_KEYS)}) or null; got {server_types!r}"
                )
            unknown = [t for t in server_types if t not in SERVER_TYPE_KEYS]
            if unknown:
                raise ConfigError(
                    f"`{ABSOLUTE_IP_SERVER_TYPES_KEY_NAME}` names unknown server types {unknown!r}; expected "
                    f"a subset of {', '.join(SERVER_TYPE_KEYS)}"
                )
            if default_host and not global_config_dict.get(DEFAULT_HOST_KEY_NAME):
                host_by_server_type = {str(t): default_host for t in server_types}
                default_host = None
        default_host = default_host or "127.0.0.1"

        # Only an absent or null block means "all defaults"; any other non-mapping (incl. false, 0, "" and []) is
        # malformed. `host` is not read here: it may reference a server host that validate_and_populate_defaults
        # fills in below.
        head_server = global_config_dict.get(HEAD_SERVER_KEY_NAME)
        if head_server is None:
            head_server = {}
        elif not isinstance(head_server, Mapping):
            raise HeadServerConfigMalformedError(
                f"""'{HEAD_SERVER_KEY_NAME}' must be a mapping of `host` and `port`. Got: {head_server!r}.
Set the keys individually, in a config or as overrides, e.g.:
  ++{HEAD_SERVER_KEY_NAME}.host=127.0.0.1 ++{HEAD_SERVER_KEY_NAME}.port={DEFAULT_HEAD_SERVER_PORT}"""
            )

        # The port is coerced so a quoted `port: "11000"` still keeps it away from the allocator. A port that does
        # not coerce is left to the full check below, which reports it together with any `host` problem.
        try:
            initial_disallowed_ports = [
                TypeAdapter(int).validate_python(head_server.get("port", DEFAULT_HEAD_SERVER_PORT))
            ]
        except ValidationError:
            initial_disallowed_ports = []

        with open_dict(global_config_dict):
            port_range_low = global_config_dict.setdefault(PORT_RANGE_LOW_KEY_NAME, 10_001)
            port_range_high = global_config_dict.setdefault(PORT_RANGE_HIGH_KEY_NAME, 20_000)

        disallowed_ports = self.validate_and_populate_defaults(
            server_instance_configs=server_instance_configs,
            default_host=default_host,
            initial_disallowed_ports=initial_disallowed_ports,
            port_range_low=port_range_low,
            port_range_high=port_range_high,
            skip_verification=global_config_dict.get(SKIP_VERIFICATION_KEY_NAME),
            skip_verification_reward=global_config_dict.get(SKIP_VERIFICATION_REWARD_KEY_NAME),
            probe_ports=not parse_config.offline,
            host_by_server_type=host_by_server_type,
        )
        self.raise_on_invalid_gzip_configuration(global_config_dict)

        with open_dict(global_config_dict):
            # Head server defaults, filled per key so a config may pin just one.
            head_server.setdefault("host", default_host)
            head_server.setdefault("port", DEFAULT_HEAD_SERVER_PORT)
            global_config_dict[HEAD_SERVER_KEY_NAME] = head_server

        # Validated here, still in the config parse, rather than where the block is next built into a
        # BaseServerConfig (ServerClient.load_head_server_config, after Ray is up for `gym env start`):
        # BaseServerConfig is not a CLI config, so its pydantic error would otherwise escape `main()` as a raw
        # traceback (#2686). Not earlier: a `host` that references another server's host only resolves once
        # validate_and_populate_defaults has filled that host in.
        # Validate-only: the block is left as written, so `gym env resolve` prints what the user configured.
        try:
            BaseServerConfig.model_validate(head_server)
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join([HEAD_SERVER_KEY_NAME, *map(str, error['loc'])])} ({error['msg']})" for error in e.errors()
            )
            raise HeadServerConfigMalformedError(
                f"""'{HEAD_SERVER_KEY_NAME}' is invalid: {problems}.
`{HEAD_SERVER_KEY_NAME}.host` must be a hostname or IP; `{HEAD_SERVER_KEY_NAME}.port` and, if set, `{HEAD_SERVER_KEY_NAME}.num_workers` must be integers. Set them in a config or as overrides, e.g.:
  ++{HEAD_SERVER_KEY_NAME}.host=127.0.0.1 ++{HEAD_SERVER_KEY_NAME}.port={DEFAULT_HEAD_SERVER_PORT}"""
            ) from e

        with open_dict(global_config_dict):
            # Store final list of disallowed ports.
            global_config_dict[DISALLOWED_PORTS_KEY_NAME] = disallowed_ports

            # Constrain sensitive package versions
            head_server_deps = []
            # The ray version is very sensitive: a server that joins this process's Ray cluster must run exactly
            # the same version. Pin it as a constraint rather than a requirement, so a server venv gets Ray only
            # when that server's own dependencies ask for it.
            global_config_dict[HEAD_SERVER_CONSTRAINTS_KEY_NAME] = [f"ray=={ray_version}"] if ray_version else []
            # OpenAI version is also sensitive since it changes so often and may introduce subtle
            # incompatibilities — but only pin the parent's version when nemo-gym's own constraint
            # accepts it; otherwise the sub-venv resolutions are unsatisfiable and the venvs come
            # out empty (see _openai_version_matches_nemo_gym_constraint).
            allow_openai_skew = global_config_dict.setdefault(ALLOW_OPENAI_VERSION_SKEW_KEY_NAME, False)
            if not isinstance(allow_openai_skew, bool):
                raise ConfigError(
                    f"{ALLOW_OPENAI_VERSION_SKEW_KEY_NAME} must be a boolean (true/false), got {allow_openai_skew!r}."
                )
            if _openai_version_matches_nemo_gym_constraint(openai_version):
                head_server_deps.append(f"openai=={openai_version}")
            elif allow_openai_skew:
                logger.warning(
                    f"Not pinning the parent process's openai=={openai_version} into server venvs: "
                    f"it does not satisfy nemo-gym's own constraint ({_nemo_gym_openai_requirement()}). "
                    "Server venvs resolve openai from nemo-gym's constraint instead, so the parent and "
                    "the servers exchange requests across the HTTP boundary with different openai "
                    f"versions ({ALLOW_OPENAI_VERSION_SKEW_KEY_NAME}=true)."
                )
            else:
                raise ConfigError(
                    f"The parent process runs openai=={openai_version}, which does not satisfy "
                    f"nemo-gym's own openai constraint ({_nemo_gym_openai_requirement()}). Pinning it "
                    "into the server venvs would make every server venv resolution unsatisfiable "
                    "(and the dry-run prefetch would bake venvs containing nothing but pip). "
                    "Install an openai version compatible with nemo-gym in the parent environment, "
                    f"or set {ALLOW_OPENAI_VERSION_SKEW_KEY_NAME}=true to let server venvs resolve "
                    "openai from nemo-gym's own constraint (the parent and the servers then run "
                    "different openai versions across the HTTP boundary)."
                )
            # Telemetry, when enabled. Server venvs install nemo-gym[dev], not
            # nemo-gym[telemetry], so without this the supervisor would export spans and
            # every server process would silently have no telemetry at all — a trace with a
            # hole in the middle. Translating the config into the environment first is what
            # lets server_venv_requirements() see that telemetry is on.
            configure_telemetry_env(telemetry_config_from_global_config(global_config_dict))
            head_server_deps.extend(server_venv_requirements())
            # A server venv is built from that server's own requirements, so a provider
            # installed only in this process would be unknown there.
            for dist_name in plugin_distributions():
                requirement = installed_requirement(dist_name, dist_name)
                if requirement is not None:
                    head_server_deps.append(requirement)

            global_config_dict[HEAD_SERVER_DEPS_KEY_NAME] = head_server_deps

            # Constrain python version since ray is sensitive to this.
            global_config_dict[PYTHON_VERSION_KEY_NAME] = python_version()

            # Skip venv setup is opt-in and defaults to False.
            global_config_dict.setdefault(SKIP_VENV_IF_PRESENT_KEY_NAME, False)

            global_config_dict.setdefault(DRY_RUN_KEY_NAME, False)

            # Bound server startup independently of model-endpoint readiness. Multi-worker
            # supervisors can otherwise replace a deterministically failing worker forever.
            global_config_dict.setdefault(
                SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME, DEFAULT_SERVER_SPINUP_TIMEOUT_SECONDS
            )
            global_config_dict.setdefault(SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME, 1)

            # How long `gym env start` waits for the model endpoints named in the config to accept
            # a connection. Generous because vLLM can take minutes to load weights; 0 skips it.
            global_config_dict.setdefault(MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME, 600)

            # Artifact roots. `results_dir` is where servers write run artifacts;
            # `cache_dir` is where they keep reusable setup trees (clones, venvs,
            # toolchains). Overridable independently, so a run can point results at
            # a shared filesystem while caches stay on fast local (or baked
            # container) storage. Normalized to absolute here: children resolve
            # relative paths against their own cwd, which differs per process.
            for dir_key_name, dir_default in (
                (RESULTS_DIR_KEY_NAME, RESULTS_DIR),
                (CACHE_DIR_KEY_NAME, CACHE_DIR),
            ):
                dir_value = global_config_dict.setdefault(dir_key_name, str(dir_default))
                if not isinstance(dir_value, str) or not dir_value:
                    raise ConfigError(f"{dir_key_name} must be a non-empty path string, got {dir_value!r}.")
                global_config_dict[dir_key_name] = str(Path(dir_value).expanduser().resolve())

            # UV related configuration
            # An explicit `uv_cache_dir` wins, then a UV_CACHE_DIR the user already exported, then a
            # local folder under the cache root.
            exported_uv_cache_dir = environ.get("UV_CACHE_DIR", "").strip()
            global_config_dict.setdefault(
                UV_CACHE_DIR_KEY_NAME,
                exported_uv_cache_dir or str(Path(global_config_dict[CACHE_DIR_KEY_NAME]) / "uv"),
            )
            # Runtime subprocesses inherit the configured cache directory.
            if not parse_config.offline:
                environ["UV_CACHE_DIR"] = global_config_dict[UV_CACHE_DIR_KEY_NAME]
            # Every server installs into that one shared cache, and they all start at once, so
            # exactly one holds uv's distribution-cache lock while the rest wait out its cold
            # resolve and download. uv's own default is 300s, which is shorter than a cold install
            # of a large dependency set - the waiters then abort and the run dies during spinup.
            # An explicit key wins, then a UV_LOCK_TIMEOUT the user already exported, then 1800.
            # A null key exports nothing, so the inherited environment (or uv's default) applies.
            exported_uv_lock_timeout = environ.get("UV_LOCK_TIMEOUT", "").strip()
            global_config_dict.setdefault(
                UV_LOCK_TIMEOUT_KEY_NAME,
                int(exported_uv_lock_timeout) if exported_uv_lock_timeout.isdecimal() else 1800,
            )
            uv_lock_timeout = global_config_dict[UV_LOCK_TIMEOUT_KEY_NAME]
            if not parse_config.offline and uv_lock_timeout is not None:
                environ["UV_LOCK_TIMEOUT"] = str(uv_lock_timeout)
            # By default, build the directories in their individual folders using the root repository
            # e.g. WORKING_DIR/responses_api_models/my_server
            # Deliberately anchored at WORKING_DIR rather than the cache root: venv
            # trees don't relocate safely once built, and the key is independently
            # overridable for deployments that want them elsewhere.
            global_config_dict.setdefault(UV_VENV_DIR_KEY_NAME, str(WORKING_DIR))

        if parse_config.hide_secrets:  # pragma: no cover
            recursively_hide_secrets(global_config_dict)

        # Set up exporters and log config. This must happen at the very last step.
        if not parse_config.offline and not parse_config.skip_exporters:  # pragma: no cover
            setup_exporters(global_config_dict)

        return global_config_dict

    def parse_no_environment(
        self,
        initial_global_config_dict: Optional[DictConfig] = None,
    ) -> DictConfig:
        return self.parse(
            parse_config=GlobalConfigDictParserConfig(
                dotenv_path=None,
                initial_global_config_dict=initial_global_config_dict,
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
            )
        )

    def detect_and_report_almost_servers(
        self,
        global_config_dict: DictConfig,
    ) -> List[Tuple[str, ValidationError]]:
        non_reserved_items = [
            (key, v) for key, v in global_config_dict.items() if key not in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS
        ]

        almost_servers = []

        # Try to get config with error capture.
        for server_name, server_type_config_dict in non_reserved_items:
            config, error = maybe_get_server_instance_config(
                name=server_name, server_type_config_dict=server_type_config_dict
            )

            # Failed validation but looks like a server = almost-server
            if config is None and error is not None:
                if is_almost_server(server_type_config_dict):
                    almost_servers.append((server_name, error))

        return almost_servers


def maybe_get_global_config_dict() -> Optional[DictConfig]:
    """The global config dict when this process already has one; never triggers a CLI parse.

    Returns the cached dict, or the one the parent injected via
    NEMO_GYM_CONFIG_DICT or the file NEMO_GYM_CONFIG_DICT_FILE names (caching it),
    or None in a bare process. Library code
    that only wants to *consult* the config should use this instead of
    `get_global_config_dict`, which falls through to a full CLI/hydra parse.
    """
    global _GLOBAL_CONFIG_DICT
    if _GLOBAL_CONFIG_DICT is not None:
        return _GLOBAL_CONFIG_DICT

    nemo_gym_config_dict_str_from_env = getenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME)
    config_dict_file = getenv(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME)
    if not nemo_gym_config_dict_str_from_env and config_dict_file:
        nemo_gym_config_dict_str_from_env = Path(config_dict_file).read_text(encoding="utf-8")
    if nemo_gym_config_dict_str_from_env:
        global_config_dict = OmegaConf.create(nemo_gym_config_dict_str_from_env)

        _GLOBAL_CONFIG_DICT = global_config_dict

        _apply_verbosity(global_config_dict)
        return global_config_dict

    return None


def reset_global_config_dict() -> None:
    """Forget the cached global config dict, so the next `get_global_config_dict` resolves the command line again.

    For a command that builds the configuration it dispatches (a run config written on the way), whatever this
    process resolved before, for other tokens, must not stand in for it.
    """
    global _GLOBAL_CONFIG_DICT
    _GLOBAL_CONFIG_DICT = None


@contextmanager
def scoped_global_config_dict(global_config_dict: DictConfig) -> Iterator[None]:
    """Make `global_config_dict` this process's global config inside the block, and restore the previous one after.

    For a library caller whose code, such as a benchmark's prepare script, reads `get_global_config_dict()`
    and must see the config it was given, not one resolved from the host program's command line. The global is
    process-wide, so concurrent blocks are serialized.
    """
    global _GLOBAL_CONFIG_DICT
    with _SCOPED_GLOBAL_CONFIG_LOCK:
        previous = _GLOBAL_CONFIG_DICT
        _GLOBAL_CONFIG_DICT = global_config_dict
        try:
            yield
        finally:
            _GLOBAL_CONFIG_DICT = previous


def get_global_config_dict(
    global_config_dict_parser_config: Optional[GlobalConfigDictParserConfig] = None,
    global_config_dict_parser_cls: Type[GlobalConfigDictParser] = GlobalConfigDictParser,
) -> DictConfig:
    """
    This function provides a handle to the global configuration dict `global_config_dict`. We try to have one source of truth for everything in NeMo gym.
    This config is resolved once and only once, immediately on a run command.

    On first initialization, the global config dict will be loaded from the following sources in order of priority (later items are higher priority):
    1. Configuration yamls specified in `config_paths` parameter.
    2. Configuration (usually sensitive values like API keys, etc) from a local `.env.yaml` file.
    3. Command line argument configuration.

    Validation is performed on the passed in configs:
    1. If a host or port is not provided for a server, defaults will be provided. Ports are resolved by the OS.
    2. If there are server reference configs, the respective server names and types will be validated against the remainder of the config.

    Then, the global config dict will be cached and reused.

    If this function is run by a child server of the main proc, that child will have been spun up with an environment variable with key NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, or with NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME naming a file for a config too long for a variable. The config dict will be read directly off this variable or file, cached, and returned with no additional validation.
    """
    existing_global_config_dict = maybe_get_global_config_dict()
    if existing_global_config_dict is not None:
        return existing_global_config_dict

    set_global_config_dict(
        global_config_dict_parser_config=global_config_dict_parser_config,
        global_config_dict_parser_cls=global_config_dict_parser_cls,
    )

    _apply_verbosity(_GLOBAL_CONFIG_DICT)
    return _GLOBAL_CONFIG_DICT


def _apply_verbosity(global_config_dict: DictConfig) -> None:
    """Set logging to DEBUG when `verbose` is in the config. Runs in the CLI process and, because the
    config dict is forwarded to every spun-up server, in each server process too."""
    if global_config_dict.get(VERBOSE_KEY_NAME):
        logging.basicConfig(level=logging.DEBUG)
        logging.getLogger().setLevel(logging.DEBUG)


def translate_interpolation_error(e: InterpolationResolutionError) -> ConfigInterpolationError:
    """Same class of user error as an unset '???' (see raise_on_missing_values), reported the same way
    instead of letting omegaconf's traceback reach the top level. Covers both a missing `${key}`
    (InterpolationKeyError) and a failing resolver such as `${oc.env:VAR}`, which carries its own
    message and so is passed through as-is."""
    match = re.search(r"Interpolation key '([^']+)' not found", str(e))
    if not match:
        return ConfigInterpolationError(str(e))
    key = match.group(1)
    return ConfigInterpolationError(
        f"""Config value '{e.full_key}' references '{key}', which is not set after merging.

Provide it via a CLI override, in env.yaml, or in a config you pass via config_paths.
For example, on the command line:
  ++{key}=<value>"""
    )


def set_global_config_dict(
    global_config_dict_parser_config: Optional[GlobalConfigDictParserConfig] = None,
    global_config_dict_parser_cls: Type[GlobalConfigDictParser] = GlobalConfigDictParser,
) -> None:
    global _GLOBAL_CONFIG_DICT
    try:
        global_config_dict = global_config_dict_parser_cls().parse(global_config_dict_parser_config)
    except InterpolationResolutionError as e:
        raise translate_interpolation_error(e) from e

    _GLOBAL_CONFIG_DICT = global_config_dict


def get_first_server_config_dict(global_config_dict: DictConfig, top_level_path: str) -> DictConfig:
    # Traverse three levels deep total
    server_config_dict = global_config_dict[top_level_path]
    server_config_dict = list(server_config_dict.values())[0]
    server_config_dict = list(server_config_dict.values())[0]

    return server_config_dict


def allowed_agents_for(global_config_dict: DictConfig, resources_server_name: Optional[str]) -> Optional[List[str]]:
    """The agent types `resources_server_name` declares support for, or None when it declares none.

    A bare string is accepted as a single entry: an `++...allowed_agents=name` override arrives before the
    server model is validated, and iterating it would read the name as its characters.
    """
    instance = global_config_dict.get(resources_server_name) if resources_server_name else None
    if not isinstance(instance, DictConfig) or RESOURCES_SERVER_TYPE_KEY_NAME not in instance:
        return None
    servers = instance[RESOURCES_SERVER_TYPE_KEY_NAME]
    if not isinstance(servers, DictConfig) or len(servers) != 1:
        return None
    implementation = next(iter(servers))
    declared = servers[implementation].get(ALLOWED_AGENTS_KEY_NAME)
    if not declared:
        return None
    if isinstance(declared, str):
        return [declared]
    if not isinstance(declared, ListConfig):
        raise ConfigError(
            f"'{resources_server_name}.{RESOURCES_SERVER_TYPE_KEY_NAME}.{implementation}."
            f"{ALLOWED_AGENTS_KEY_NAME}' must be a list of agent types, got {type(declared).__name__}."
        )
    return [str(name) for name in declared]


def allowed_model_types_for(
    global_config_dict: DictConfig, resources_server_name: Optional[str]
) -> Optional[List[str]]:
    """The model adapter types `resources_server_name` declares support for, or None when unrestricted."""
    instance = global_config_dict.get(resources_server_name) if resources_server_name else None
    if not isinstance(instance, DictConfig) or RESOURCES_SERVER_TYPE_KEY_NAME not in instance:
        return None
    servers = instance[RESOURCES_SERVER_TYPE_KEY_NAME]
    if not isinstance(servers, DictConfig) or len(servers) != 1:
        return None
    implementation = next(iter(servers))
    declared = servers[implementation].get(ALLOWED_MODEL_TYPES_KEY_NAME)
    if not declared:
        return None
    if isinstance(declared, str):
        return [declared]
    if not isinstance(declared, ListConfig):
        raise ConfigError(
            f"'{resources_server_name}.{RESOURCES_SERVER_TYPE_KEY_NAME}.{implementation}."
            f"{ALLOWED_MODEL_TYPES_KEY_NAME}' must be a list of model types, got {type(declared).__name__}."
        )
    return [str(name) for name in declared]


def model_type_for(global_config_dict: DictConfig, model_server_name: Optional[str]) -> Optional[str]:
    """The single model adapter type hosted by `model_server_name`, or None when it cannot be determined."""
    instance = global_config_dict.get(model_server_name) if model_server_name else None
    if not isinstance(instance, DictConfig) or MODEL_SERVER_TYPE_KEY_NAME not in instance:
        return None
    models = instance[MODEL_SERVER_TYPE_KEY_NAME]
    if not isinstance(models, DictConfig) or len(models) != 1:
        return None
    return str(next(iter(models)))


LEGACY_ENVIRONMENT_SERVER_SUFFIX = "_environment_server"


def legacy_environment_server_name(agent_name: str, agent_type: str) -> str:
    """Name an agent's legacy_agent relay after its environment, as the migration script does.

    The agent type, or else a trailing `_agent`, is stripped from the agent name.
    For example, `workplace_assistant_simple_agent` becomes `workplace_assistant_environment_server`.
    The name then stays the same when the agent is swapped for another type.
    """
    stem = agent_name.removesuffix(f"_{agent_type}").removesuffix(agent_type).rstrip("_")
    if stem == agent_name:
        stem = agent_name.removesuffix("_agent").rstrip("_")
    return f"{stem or agent_type}{LEGACY_ENVIRONMENT_SERVER_SUFFIX}"


def legacy_environment_server_block(agent_name: str) -> dict[str, Any]:
    """The legacy_agent environment server config that relays to one agent."""
    return {
        ENVIRONMENT_SERVER_TYPE_KEY_NAME: {
            "legacy_agent": {
                "entrypoint": "app.py",
                AGENT_SERVER_REF_KEY_NAME: {"type": AGENT_SERVER_TYPE_KEY_NAME, "name": agent_name},
            }
        }
    }


def agents_without_environment_server_deprecation(generated: Mapping[str, str]) -> str:
    """Explain the deprecation and how to migrate, with the exact config to add for each agent."""
    blocks = "\n".join(
        OmegaConf.to_yaml({server: legacy_environment_server_block(agent)}) for agent, server in generated.items()
    )
    agents = ", ".join(f"`{agent}`" for agent in generated)
    return f"""DEPRECATED: agents without an environment server: {agents}.
Rollout collection reaches an agent only through an environment server.
This run generated a legacy_agent environment server for each agent above.
Each one relays /run to its agent unchanged, so results are not affected.
A future release will reject these configs with AgentWithoutEnvironmentServerError.

To migrate, declare the environment servers in your config. Either:

1. Run the migration script from a NeMo Gym checkout on your config files or directories:

     python scripts/add_legacy_agent_environment_servers.py path/to/config.yaml [more paths] [--check]

   --check reports what would change without writing.

2. Or add these blocks yourself, at the same level as the agents:

{textwrap.indent(blocks, "     ")}
To make this an error now, set {ERROR_ON_AGENT_WITHOUT_ENVIRONMENT_SERVER_KEY_NAME}: true in your config.
You can also pass +{ERROR_ON_AGENT_WITHOUT_ENVIRONMENT_SERVER_KEY_NAME}=true on the command line."""


def pairing_override_enabled(global_config_dict: DictConfig) -> bool:
    """True when a declared agent/model compatibility guard has been explicitly waived."""
    return bool(global_config_dict.get(ALLOW_UNSUPPORTED_PAIRING_KEY_NAME)) or getenv(
        ALLOW_UNSUPPORTED_PAIRING_ENV_VAR_NAME, ""
    ).lower() not in ("", "0", "false")


def agents_by_resources_server(global_config_dict: DictConfig) -> Dict[str, List[str]]:
    """Invert the agent -> resources_server edges of a merged config.

    Returns {resources server instance name: [agent instance names referencing it]}. This is the
    lookup that routes task_source-stamped rows to an agent (and, transitionally, lets collate
    dual-stamp a legacy agent_ref). Template placeholders (``name: ???``) and malformed blocks are
    skipped: they are not routable candidates.
    """
    result: Dict[str, List[str]] = defaultdict(list)
    for instance_name, block in global_config_dict.items():
        if not isinstance(block, DictConfig) or "responses_api_agents" not in block:
            continue
        try:
            inner = get_first_server_config_dict(global_config_dict, instance_name)
            rs_name = (inner.get("resources_server") or {}).get("name")
        except Exception:
            continue
        if isinstance(rs_name, str):
            result[rs_name].append(str(instance_name))
    return result


def dataset_agent_pins(global_config_dict: DictConfig, instance_name: str) -> List[str]:
    """Distinct dataset-level ``agent:`` pins declared by one server instance, in declaration order."""
    try:
        inner = get_first_server_config_dict(global_config_dict, instance_name)
    except Exception:
        return []
    pins: List[str] = []
    for dataset in inner.get("datasets") or []:
        if not isinstance(dataset, (dict, DictConfig)):
            continue
        pin = dataset.get("agent")
        if isinstance(pin, str) and pin not in pins:
            pins.append(pin)
    return pins


def taskset_environment_server_name(global_config_dict: DictConfig, taskset: Optional[str]) -> Optional[str]:
    """The Environment Server ``environment_server_routes`` names for a taskset, or None without one."""
    routes = global_config_dict.get(ENVIRONMENT_SERVER_ROUTES_KEY_NAME)
    name = routes.get(taskset) if taskset is not None and isinstance(routes, DictConfig) else None
    return name if isinstance(name, str) else None


def resolve_dataset_agent(
    global_config_dict: DictConfig,
    declaring_instance_name: str,
    pin: Optional[str] = None,
    *,
    taskset: Optional[str] = None,
) -> Optional[str]:
    """Resolve the agent that runs a dataset declared by ``declaring_instance_name``.

    Shared by benchmark discovery, preparation, manifest validation, and flat-row dispatch.
    A declared ``taskset`` that ``environment_server_routes`` lists routes to that Environment Server, not
    to an agent, so its dataset cannot pin one. Resolution checks the route: every agent the server
    references (``environment_server_agent_refs``) must exist, a declaring agent must be one of them,
    and a declaring resources server must be the one the server binds. It returns the declaring agent,
    or the server's attributed agent (``environment_server_attributed_agent``), or None when the server
    fronts several agents, such as a user and an assistant, without an ``agent_server``. It does not
    require an agent -> resources edge.
    A taskset without a route only names the dataset's tasks: its rows stay flat, and the dataset resolves like
    one that declares no taskset. Otherwise, first hit wins:

    1. ``pin`` (the dataset's ``agent:`` key) — validated: it must name the declaring agent
       itself, or an agent referencing the declaring resources server. Anything else is a hard
       error, never a silent re-route (rows carry only the declaring instance name).
    2. The declaring agent block itself.
    3. The unique agent referencing the declaring resources server; zero or 2+ is a hard error.
    """
    block = global_config_dict.get(declaring_instance_name)
    is_agent = isinstance(block, DictConfig) and "responses_api_agents" in block

    routes = global_config_dict.get(ENVIRONMENT_SERVER_ROUTES_KEY_NAME)
    if (
        taskset is not None
        and ENVIRONMENT_SERVER_ROUTES_KEY_NAME in global_config_dict
        and not isinstance(routes, DictConfig)
    ):
        # Only an absent key means no routes: collation and `gym eval run` refuse anything but a mapping, so a
        # list, a string or null here must not fall back to flat rows.
        raise ConfigError(
            f"environment_server_routes must map each taskset to an Environment Server, not {type(routes).__name__}."
        )
    if taskset is not None and isinstance(routes, DictConfig) and taskset in routes:
        environment_name = routes.get(taskset)
        if not isinstance(environment_name, str) or not environment_name:
            raise ConfigError(
                f"The environment_server_routes entry for taskset {taskset!r} must name an Environment Server."
            )
        environment = global_config_dict.get(environment_name)
        servers = environment.get(ENVIRONMENT_SERVER_TYPE_KEY_NAME) if isinstance(environment, DictConfig) else None
        if not isinstance(servers, DictConfig) or len(servers) != 1:
            raise ConfigError(f"Taskset {taskset!r} route {environment_name!r} must name an Environment Server.")
        environment_config = next(iter(servers.values()))
        if not isinstance(environment_config, DictConfig):
            raise ConfigError(f"Environment Server {environment_name!r} must have a configuration mapping.")
        agent_names = []
        for agent_ref in environment_server_agent_refs(environment_config):
            name = agent_ref.get("name")
            agent = global_config_dict.get(name) if isinstance(name, str) else None
            if not isinstance(agent, DictConfig) or AGENT_SERVER_TYPE_KEY_NAME not in agent:
                raise ConfigError(
                    f"Environment Server {environment_name!r} references {name!r}, which is not an agent. "
                    "Its agent_server and other agent references must name agents."
                )
            agent_names.append(name)
        if not agent_names:
            raise ConfigError(
                f"Environment Server {environment_name!r} must bind a valid agent_server for this dataset."
            )
        if pin is not None:
            raise ConfigError(
                f"Taskset {taskset!r} pins agent {pin!r}, but a taskset routes to Environment Server "
                f"{environment_name!r} through environment_server_routes, not to an agent. Remove the `agent` key."
            )
        if is_agent and declaring_instance_name not in agent_names:
            raise ConfigError(f"Taskset {taskset!r} must route to its declaring agent {declaring_instance_name!r}.")
        if not is_agent:
            resources_ref = environment_config.get("resources_server")
            if (
                not isinstance(resources_ref, DictConfig)
                or resources_ref.get("name") != declaring_instance_name
                or resources_ref.get("type", RESOURCES_SERVER_TYPE_KEY_NAME) != RESOURCES_SERVER_TYPE_KEY_NAME
            ):
                raise ConfigError(
                    f"Environment Server {environment_name!r} must bind declaring resources server "
                    f"{declaring_instance_name!r} for taskset {taskset!r}."
                )
        if is_agent:
            return str(declaring_instance_name)
        return environment_server_attributed_agent(environment_config)

    if is_agent:
        if pin is not None and pin != declaring_instance_name:
            raise ConfigError(
                f"dataset declared by agent {declaring_instance_name!r} pins agent {pin!r}, but rows are "
                f"dispatched to the declaring agent, so the pin would silently not apply. Drop the `agent:` "
                "key, or declare the dataset on the resources server and pin there."
            )
        return str(declaring_instance_name)

    candidates = agents_by_resources_server(global_config_dict).get(str(declaring_instance_name), [])
    if pin is not None:
        if pin not in candidates:
            raise ConfigError(
                f"the dataset pins agent {pin!r}, but no agent of that name references resources server "
                f"{declaring_instance_name!r} (rows are dispatched along the agent -> resources server edge). "
                f"Agents referencing it: {sorted(candidates) if candidates else 'none'}."
            )
        return pin
    if not candidates:
        raise ConfigError(
            f"no agent in the running config references resources server {declaring_instance_name!r}. "
            "Point an agent's `resources_server` at it, or declare the dataset on the agent."
        )
    if len(candidates) > 1:
        raise ConfigError(
            f"{len(candidates)} agents reference this resources server ({sorted(candidates)}). "
            "Pin the harness with an `agent:` key on the dataset declaration, or pass "
            f"+agent_map={{{declaring_instance_name}: <agent>}} to pick one at run time."
        )
    return candidates[0]


def find_open_port(
    disallowed_ports: Optional[List[int]] = None,
    max_retries: int = 50,
) -> int:  # pragma: no cover
    if disallowed_ports is None:
        disallowed_ports = []

    global_config_dict = get_global_config_dict()

    return _find_open_port_using_range(
        disallowed_ports=disallowed_ports,
        max_retries=max_retries,
        port_range_low=global_config_dict[PORT_RANGE_LOW_KEY_NAME],
        port_range_high=global_config_dict[PORT_RANGE_HIGH_KEY_NAME],
    )


def _find_open_port_using_range(
    disallowed_ports: List[int],
    port_range_low: int,
    port_range_high: int,
    max_retries: int = 50,
) -> int:  # pragma: no cover
    # Find an open port that doesn't conflict with disallowed ports.

    with socket() as s:
        for _ in range(max_retries):
            # Pick a random port in our range that is not disallowed
            port = None
            while port is None or port in disallowed_ports:
                port = randint(port_range_low, port_range_high)

            try:
                s.bind(("", port))
                return port
            except OSError:
                pass

    raise RuntimeError(
        f"Unable to find an open port that doesn't conflict with disallowed ports "
        f"{disallowed_ports} after {max_retries} attempts"
    )


def format_almost_server_warning(server_name: str, error: ValidationError) -> str:
    """Format user-friendly warning. Union literal errors are consolidated.
    Union discriminator noise is filtered out. Explanation:
    Pydantic validation is quirky- it will report all failures in the union if any union member fails. Example:
    If an agent server contains an invalid license, it will not only show the error for the invalid license in ResponsesAPIAgentServerInstanceConfig, but also missing values for ResponsesAPIModelServerInstanceConfig `responses_api_models` and ResourcesServerInstanceConfig `resources_servers`.
    """

    errors = error.errors()

    # Identify the actual server type from the error (excluding Union discriminator noise)
    actual_server_type = None

    # Example error structure: ('ResponsesAPIAgentServerInstanceConfig', 'responses_api_agents', 'simple_agent', 'datasets', 0, 'license')
    for err in errors:
        loc = err["loc"]
        # loc[1] is the actual server type key.
        # Skip "missing" errors from the irrelevant Union variants.
        if len(loc) > 1 and loc[1] in SERVER_TYPE_KEYS and err["type"] != "missing":
            actual_server_type = loc[1]
            break

    # Fallback: if all errors are "missing", check the input dict for the actual server type.
    if not actual_server_type:  # pragma: no cover
        for err in errors:
            if "input" in err and isinstance(err["input"], dict):
                for key in SERVER_TYPE_KEYS:
                    if key in err["input"]:
                        actual_server_type = key
                        break
                if actual_server_type:
                    break

    # Filter out Union discriminator false positives.
    filtered_errors = []
    for err in errors:
        loc = err["loc"]

        # Filter out "Field required" errors from wrong Union variants.
        if (
            err["type"] == "missing"
            and len(loc) > 1
            and loc[1] in SERVER_TYPE_KEYS
            and actual_server_type
            and loc[1] != actual_server_type
        ):
            continue

        filtered_errors.append(err)

    # Group errors by location to consolidate Union literals.
    error_groups = defaultdict(list)

    for err in filtered_errors:
        loc = err["loc"]

        # Check if literal union error (starts with "literal[").
        if loc and isinstance(loc[-1], str) and loc[-1].startswith("literal["):
            # Group without the literal type prefix.
            base_loc = loc[:-1]
            error_groups[base_loc].append(err)
        else:
            error_groups[loc].append(err)

    error_details = []
    for loc, errs in error_groups.items():
        if len(errs) > 1 and all(isinstance(e["loc"][-1], str) and e["loc"][-1].startswith("literal[") for e in errs):
            # Consolidate errors for literals into "Must be one of: X, Y, Z" format.
            loc_str = " -> ".join(str(item) for item in loc)
            valid_options = []
            for e in errs:
                literal_str = e["loc"][-1]
                if literal_str.startswith("literal["):
                    value = literal_str[8:-2]  # Remove "literal['" and "']"
                    valid_options.append(value)

            if valid_options:
                options_str = "', ".join(valid_options)
                error_details.append(f"  - {loc_str}: Must be one of: {options_str}'")
            else:
                error_details.append(f"  - {loc_str}: {errs[0]['msg']}")

        else:
            err = errs[0]
            loc_str = " -> ".join(str(item) for item in err["loc"])
            error_details.append(f"  - {loc_str}: {err['msg']}")

    error_str = "\n".join(error_details)

    return f"""
    Almost-Server Detected: '{server_name}'
    This server configuration failed validation:

{error_str}

    This server will NOT be started.
    """


# Serves the names this module had before token_id_capture was renamed token_capture, with a warning.
from nemo_gym._moved_paths import moved_names_getattr  # noqa: E402


__getattr__ = moved_names_getattr(__name__)
