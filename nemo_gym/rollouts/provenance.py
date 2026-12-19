# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run metadata kept with a result: allowlisted identifiers, fingerprints of prompts and inputs, and the
resolved config with secrets masked."""

import logging
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Literal

import orjson
from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import BaseModel, Field, JsonValue

from nemo_gym.config.secret_utils import is_credential_name, looks_like_secret_key, url_without_credentials
from nemo_gym.data.prompt import load_prompt_config
from nemo_gym.package_info import __version__
from nemo_gym.utils.gym_commit import installed_gym_commit
from nemo_gym.utils.path_utils import provenance_path_for


logger = logging.getLogger(__name__)
INPUT_SAMPLING_ROW_LIMIT = 100
# Names settings found at the top level of the config, such as `policy_model_name` in a `--no-serve` run.
TOP_LEVEL_PATH = "<top-level>"


_SAMPLING_KEYS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "max_tokens",
        "max_output_tokens",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "n",
    }
)
_MODEL_KEYS = frozenset(
    {
        "model",
        "openai_model",
        "model_name",
        "served_model_name",
        "checkpoint",
        "checkpoint_path",
        "policy_model_name",
        "judge_model_name",
    }
)
# Agent server settings that name the agent harness or pin its version, read from the agent server's own settings and
# from `agent_kwargs`, the settings a wrapper agent passes to the harness it runs. A wrapper's agent type does not say
# which harness ran: configs of one benchmark that differ only in harness can share it and differ only in these.
_HARNESS_KEYS = frozenset(
    {
        # The harness a wrapper agent runs.
        "agent",  # harness_agent, harness_exa_search
        "agent_framework",  # swe_agents
        "agent_server_module",  # anyswe_agent, anyterminal_agent, cvdp_agent
        "adapter_id",  # nemo_fabric_agent
        "runner_name",  # osworld_agent
        "agent_class_path",  # osworld_agent
        "harbor_agent_name",
        "harbor_agent_import_path",
        # Its version; for swe_agents, the repository and commit it is built from.
        "agent_framework_repo",
        "agent_framework_commit",
        "claude_code_version",
        "cline_version",
        "codex_version",
        "copilot_version",
        "droid_version",
        "goose_version",
        "kilo_version",
        "kimi_version",
        "openclaw_version",
        "opencode_version",
        "pi_version",
        "pool_version",
        "prime_agent_version",
        "qwen_version",
    }
)


#: Seconds to wait for one model backend's `/models` answer; a slow or absent backend never blocks the run.
SERVED_MODEL_TIMEOUT_S = 5.0
#: Backends asked per model server; a long `base_url` list is a replica set that normally agrees.
SERVED_MODEL_BACKEND_LIMIT = 8
#: Backends asked at once, so a run's unreachable backends cost about one timeout rather than one each.
SERVED_MODEL_PROBE_WORKERS = 32


class ServedBackend(BaseModel):
    """What one model backend reports serving at `/models`, or why that is unknown."""

    id: str | None = None
    root: str | None = None
    unknown_reason: str | None = None


class AgentServerHarness(BaseModel):
    """The agent harness one agent server runs, as the run's config names and pins it."""

    # The key under `responses_api_agents`, such as `opencode_agent` or `simple_agent`.
    agent_type: str
    # The allowlisted settings that name the harness or pin its version, such as `{"opencode_version": "1.17.11"}`.
    # A version the config does not pin is the agent's default at `gym_commit`.
    harness: dict[str, str] = Field(default_factory=dict)
    # The model server the agent calls (its `model_server.name`), a key of `served_models`.
    model_server: str | None = None


class RunProvenance(BaseModel):
    """Reproducibility metadata; unknown values stay null and credentials are never selected."""

    schema_version: int = 1
    status: Literal["available", "unavailable"] = "available"
    error_type: str | None = None
    input_sampling_rows: int = 0
    input_sampling_rows_skipped: int = 0
    input_sampling_row_limit: int = INPUT_SAMPLING_ROW_LIMIT
    gym_version: str = __version__
    gym_commit: str | None = None
    models: dict[str, dict[str, str]] = Field(default_factory=dict)
    datasets: list[str] = Field(default_factory=list)
    materialized_inputs_sha256: str | None = None
    prompt_config: dict[str, str] | None = None
    prompt_config_paths: dict[str, str] = Field(default_factory=dict)
    template_sha256: dict[str, str] = Field(default_factory=dict)
    judge_prompt_versions: dict[str, str] = Field(default_factory=dict)
    sampling_parameters: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)
    input_sampling_parameters: list[dict[str, JsonValue]] = Field(default_factory=list)
    seed: int | None = None
    # What each model server's backends report serving, keyed by model server name, beside the configured `models`.
    served_models: dict[str, list[ServedBackend]] = Field(default_factory=dict)
    # Why `served_models` is empty: no model server could be found or asked. Absent when it was filled.
    served_models_unknown_reason: str | None = None
    # The harness each agent server runs, keyed by agent server name: the `agent_ref.name` a rollout carries.
    agent_servers: dict[str, AgentServerHarness] = Field(default_factory=dict)
    # A versioned Eval Factory config the caller ran this under, recorded as given.
    efb_config_ref: str | None = None


def _private(key: object) -> bool:
    """A mapping never searched for identifiers: whatever it holds can be a credential under any name."""
    name = str(key).lower()
    return looks_like_secret_key(key) or is_credential_name(key) or name == "env" or name.endswith("env_vars")


def _sampling(config: Mapping) -> dict[str, JsonValue]:
    return {
        key: value
        for key, value in config.items()
        if key in _SAMPLING_KEYS and isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def build_provenance(
    config: Mapping[str, object], *, materialized_fpath: Path | None = None, prompt_config: str | None = None
) -> RunProvenance:
    """Snapshot model, judge, template and sampling settings and each agent server's harness. The masked config itself
    is saved separately."""
    record = RunProvenance(gym_commit=installed_gym_commit())
    efb_config_ref = config.get("efb_config_ref")
    if isinstance(efb_config_ref, str):
        record.efb_config_ref = url_without_credentials(efb_config_ref)
    seed = config.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        record.seed = seed

    def visit(node: Mapping, path: str) -> None:
        model = {
            key: url_without_credentials(value)
            for key, value in node.items()
            if key in _MODEL_KEYS and isinstance(value, str)
        }
        if model:
            record.models[path or TOP_LEVEL_PATH] = model
        sampling = _sampling(node)
        if sampling:
            record.sampling_parameters[path or TOP_LEVEL_PATH] = sampling
        for key, value in node.items():
            location = f"{path}.{key}" if path else str(key)
            if key in {"input_jsonl_fpath", "dataset_name", "dataset_id"} and isinstance(value, str):
                record.datasets.append(url_without_credentials(value))
            if key == "prompt_config" and isinstance(value, str):
                record.prompt_config_paths[location] = url_without_credentials(value)
            if (
                key in {"chat_template", "chat_template_kwargs", "judge_prompt", "judge_prompt_template"}
                and value is not None
            ):
                template = (
                    OmegaConf.to_container(value, resolve=True)
                    if isinstance(value, (DictConfig, ListConfig))
                    else value
                )
                record.template_sha256[location] = sha256(
                    orjson.dumps(template, option=orjson.OPT_SORT_KEYS)
                ).hexdigest()
            elif key == "judge_prompt_version" and isinstance(value, (str, int)):
                record.judge_prompt_versions[location] = str(value)
            elif isinstance(value, Mapping) and key not in {"metadata", "extra_body"} and not _private(key):
                visit(value, location)
            if key == "extra_body" and isinstance(value, Mapping):
                selected = _sampling(value)
                if selected:
                    record.sampling_parameters[location] = selected

    visit(config, "")
    record.agent_servers = agent_servers(config)
    record.datasets = sorted(set(record.datasets))
    if prompt_config:
        prompt = load_prompt_config(prompt_config)
        record.prompt_config = {
            "path": url_without_credentials(prompt_config),
            "sha256": sha256(orjson.dumps(prompt.model_dump(), option=orjson.OPT_SORT_KEYS)).hexdigest(),
        }
    if materialized_fpath is not None:
        digest = sha256()
        datasets: set[str] = set(record.datasets)
        sampling_profiles: dict[bytes, dict[str, JsonValue]] = {}
        with materialized_fpath.open("rb") as inputs:
            for chunk in iter(lambda: inputs.read(1024 * 1024), b""):
                digest.update(chunk)
            inputs.seek(0)
            # Bound JSON decoding: later rows still contribute to the exact byte hash.
            for line in islice(inputs, INPUT_SAMPLING_ROW_LIMIT):
                if not line.strip():
                    continue
                row = orjson.loads(line)
                record.input_sampling_rows += 1
                params = row.get("responses_create_params") or {}
                if not isinstance(params, Mapping):
                    record.input_sampling_rows_skipped += 1
                    continue
                metadata = params.get("metadata")
                if metadata is None:
                    metadata = {}
                if not isinstance(metadata, Mapping):
                    record.input_sampling_rows_skipped += 1
                    continue
                source = row.get("task_source")
                if isinstance(source, str):
                    datasets.add(url_without_credentials(source))
                selected = _sampling(params)
                extra = metadata.get("extra_body") or {}
                if isinstance(extra, str):
                    try:
                        extra = orjson.loads(extra)
                    except orjson.JSONDecodeError:
                        extra = {}
                if isinstance(extra, Mapping):
                    selected.update(_sampling(extra))
                if selected:
                    sampling_profiles[orjson.dumps(selected, option=orjson.OPT_SORT_KEYS)] = selected
        record.materialized_inputs_sha256 = digest.hexdigest()
        record.datasets = sorted(datasets)
        record.input_sampling_parameters = [sampling_profiles[key] for key in sorted(sampling_profiles)]
    return record


def _harness_settings(settings: Mapping) -> Iterator[tuple[str, object]]:
    """The allowlisted harness settings of one agent server, its own before the ones it passes to the harness."""
    wrapped = settings.get("agent_kwargs")
    for block in (settings, wrapped if isinstance(wrapped, Mapping) else {}):
        for key in sorted(_HARNESS_KEYS):
            yield key, block.get(key)
    # A Harbor wrapper runs one Harbor agent and pins its version in that agent's `kwargs`. `harbor_agent_general`
    # names the agent in `job.agents`, or in the `harbor_agent` field that `job` replaces; `harbor_agent` names it with
    # the allowlisted settings above and passes it `harbor_agent_kwargs`.
    job = settings.get("job")
    agents = job.get("agents") if isinstance(job, Mapping) else None
    agent = agents[0] if isinstance(agents, ListConfig | list) and len(agents) == 1 else settings.get("harbor_agent")
    if isinstance(agent, Mapping):
        yield "harbor_agent_name", agent.get("name")
        yield "harbor_agent_import_path", agent.get("import_path")
        harbor_kwargs = agent.get("kwargs")
    else:
        harbor_kwargs = settings.get("harbor_agent_kwargs")
    if isinstance(harbor_kwargs, Mapping):
        yield "harbor_agent_version", harbor_kwargs.get("version")


def agent_servers(config: Mapping[str, object]) -> dict[str, AgentServerHarness]:
    """The agent type, harness and model server of each agent server in `config`, keyed by agent server name.

    Only allowlisted keys are read: an agent server's settings, its `agent_kwargs` included, can hold credentials
    under any name."""
    found: dict[str, AgentServerHarness] = {}
    for name, node in config.items():
        if not (isinstance(node, Mapping) and isinstance(node.get("responses_api_agents"), Mapping)):
            continue
        for agent_type, settings in node["responses_api_agents"].items():
            if not isinstance(settings, Mapping):
                continue
            harness: dict[str, str] = {}
            for key, value in _harness_settings(settings):
                if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    harness.setdefault(key, url_without_credentials(str(value)))
            model_server = settings.get("model_server")
            model_server_name = model_server.get("name") if isinstance(model_server, Mapping) else None
            found[str(name)] = AgentServerHarness(
                agent_type=str(agent_type),
                harness=harness,
                model_server=model_server_name if isinstance(model_server_name, str) else None,
            )
    return found


def _backend_urls(server: Mapping) -> list[str]:
    endpoint_file = server.get("endpoint_file")
    if isinstance(endpoint_file, str) and endpoint_file:
        published = Path(endpoint_file).read_text(encoding="utf-8").strip()
        # An empty file is unpublished, as the model server reads it: it keeps serving from its `base_url`.
        if published:
            return [published]
    # `base_url` (vLLM), `openai_base_url` (OpenAI-compatible), `switchyard_base_url`, ...
    base_url = next((value for key, value in server.items() if str(key).endswith("base_url") and value), None)
    urls = [base_url] if isinstance(base_url, str) else list(base_url or [])
    return [url for url in urls if isinstance(url, str)][:SERVED_MODEL_BACKEND_LIMIT]


def _ask_backend(base_url: str, api_key: object, configured: set[str]) -> list[ServedBackend]:
    """What one backend serves; any failure, from an unresolved `${...}` URL to a malformed answer, is its own."""
    if "${" in base_url:
        return [ServedBackend(unknown_reason="unresolved base_url")]
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/models")
        if isinstance(api_key, str) and api_key and not api_key.startswith("${"):
            request.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(request, timeout=SERVED_MODEL_TIMEOUT_S) as response:
            models = orjson.loads(response.read()).get("data") or []
        if not isinstance(models, list):
            return [ServedBackend(unknown_reason="malformed /models answer")]
        served = [
            ServedBackend(
                id=url_without_credentials(model["id"]) if isinstance(model.get("id"), str) else None,
                root=url_without_credentials(model["root"]) if isinstance(model.get("root"), str) else None,
            )
            for model in models
            if isinstance(model, Mapping)
        ]
    except Exception as error:
        # The message may carry the URL and its credentials; keep only the type.
        return [ServedBackend(unknown_reason=type(error).__name__)]
    if len(served) > 1:
        # A hosted gateway lists its whole catalog; keep the configured model's entry. A single listed model is kept
        # as is, so a name or checkpoint that differs from the claim stays visible.
        matched = [backend for backend in served if backend.id in configured]
        return matched or [ServedBackend(unknown_reason=f"configured model not among {len(served)} listed")]
    return served or [ServedBackend(unknown_reason="no model listed")]


def _is_model_server(node: object) -> bool:
    return isinstance(node, Mapping) and isinstance(node.get("responses_api_models"), Mapping)


def served_models(config: Mapping[str, object]) -> dict[str, list[ServedBackend]]:
    """Ask each model server's backends what they serve (`GET <base_url>/models`), once per run.

    `root` is the checkpoint a vLLM backend loaded; hosted APIs report no `root`, which stays unknown. Nothing is
    taken from the configured names, so a claimed model can be checked against the served one."""
    # Per model server, its entries in order: what is already known, or the index of a backend to ask.
    plan: dict[str, list[ServedBackend | int]] = {}
    probes: list[tuple[str, object, set[str]]] = []
    for name, node in config.items():
        if not _is_model_server(node):
            continue
        entries = plan.setdefault(str(name), [])
        for server in node["responses_api_models"].values():
            if not isinstance(server, Mapping):
                continue
            try:
                urls = _backend_urls(server)
                api_key = next((value for key, value in server.items() if str(key).endswith("api_key")), None)
                configured = {
                    url_without_credentials(value)
                    for key, value in server.items()
                    if key in ("model", "openai_model", "served_model_name") and isinstance(value, str)
                }
            except Exception as error:
                entries.append(ServedBackend(unknown_reason=type(error).__name__))
                continue
            if not urls:
                entries.append(ServedBackend(unknown_reason="no base_url"))
            for url in urls:
                entries.append(len(probes))
                probes.append((url, api_key, configured))
    answers: list[list[ServedBackend]] = []
    if probes:
        with ThreadPoolExecutor(max_workers=min(len(probes), SERVED_MODEL_PROBE_WORKERS)) as pool:
            answers = list(pool.map(lambda probe: _ask_backend(*probe), probes))
    return {
        name: [backend for entry in entries for backend in (answers[entry] if isinstance(entry, int) else [entry])]
        for name, entries in plan.items()
    }


def write_run_provenance(
    output_fpath: Path,
    config: Mapping[str, object],
    *,
    prompt_config: str | None = None,
    input_jsonl_fpath: str | None = None,
    model_server_config: Callable[[], Mapping[str, object]] | None = None,
) -> Path:
    """Write one provenance artifact next to a run's materialized inputs before dispatch.

    ``model_server_config`` returns the head server's config, which names the run's servers: a ``--no-serve``
    collection sees only its own config, so the model servers come from the head server when ``config`` names none,
    and the agent servers likewise, each independently of the other."""
    from nemo_gym.utils.path_utils import materialized_path_for

    try:
        record = build_provenance(
            config, materialized_fpath=materialized_path_for(output_fpath), prompt_config=prompt_config
        )
        if input_jsonl_fpath is not None:
            record.datasets = sorted({*record.datasets, url_without_credentials(input_jsonl_fpath)})
        head_config = cache(model_server_config) if model_server_config is not None else None
        try:
            servers = config
            if not any(_is_model_server(node) for node in config.values()) and head_config is not None:
                servers = head_config()
            record.served_models = served_models(servers)
            if not record.served_models:
                record.served_models_unknown_reason = "no model server in the run's config"
        except (Exception, SystemExit) as error:
            # Reporting never stops the run, not even when finding the head server exits on its arguments.
            # The message may carry a URL or a head-server address; keep only the type.
            record.served_models_unknown_reason = type(error).__name__
        if not record.agent_servers and head_config is not None:
            try:
                record.agent_servers = agent_servers(head_config())
            except (Exception, SystemExit) as error:
                logger.warning("Agent servers of the head server unavailable (%s).", type(error).__name__)
    except Exception as error:
        # Provenance is reporting, not a prerequisite for executing valid input rows.
        # Exception messages may contain prompts or credentials; retain only the type.
        logger.warning("Run provenance unavailable (%s).", type(error).__name__)
        record = RunProvenance(status="unavailable", error_type=type(error).__name__)
    path = provenance_path_for(output_fpath)
    try:
        path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except OSError as error:
        logger.warning("Could not write run provenance (%s).", type(error).__name__)
    return path
