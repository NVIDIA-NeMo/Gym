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
"""Starting, watching, and stopping the servers of a Gym run: the supervisor behind `gym env start`."""

import asyncio
import errno
import os
import re
import shlex
import socket
import sys
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from signal import SIGINT, SIGKILL
from subprocess import PIPE, Popen, TimeoutExpired
from tempfile import mkstemp
from threading import Lock, Thread
from time import monotonic, sleep, time
from typing import IO, Dict, Iterator, List, NamedTuple, Optional, Tuple
from uuid import uuid4

import requests
import uvicorn
from devtools import pprint
from omegaconf import DictConfig, ListConfig

from nemo_gym import PARENT_DIR
from nemo_gym.client.server_client import ServerClient, ServerStatus, _connectable_client_host
from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import (
    DEFAULT_SERVER_SPINUP_TIMEOUT_SECONDS,
    DRY_RUN_KEY_NAME,
    HEAD_SERVER_KEY_NAME,
    MAX_CONFIG_DICT_ENV_BYTES,
    MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME,
    NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME,
    NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME,
    NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME,
    NEMO_GYM_LOG_DIR_KEY_NAME,
    NEMO_GYM_RESERVED_TOP_LEVEL_KEYS,
    PORT_RANGE_HIGH_KEY_NAME,
    PORT_RANGE_LOW_KEY_NAME,
    SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME,
    SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME,
    SERVER_TYPE_KEYS,
    SETUP_VENVS_ON_EVERY_RAY_NODE_KEY_NAME,
    SKIP_VENV_IF_PRESENT_KEY_NAME,
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    _find_open_port_using_range,
    get_global_config_dict,
)
from nemo_gym.config.global_config import resolve_server_dir as _resolve_server_dir
from nemo_gym.core.failure_kinds import SERVER_SPINUP_TIMEOUT, SERVER_START_FAILED
from nemo_gym.core.run_token import (
    RUN_TOKEN_ENV,
    mint_run_token,
    remove_run_token_file,
    run_token,
    write_run_token_file,
)
from nemo_gym.server_runtime.ray_support import entrypoint_ray_enabled, initialize_ray, ray_is_installed
from nemo_gym.server_runtime.registry_server import HeadServer, ServerInstanceDisplayConfig
from nemo_gym.server_runtime.request_handling.run_token import RunTokenConfig
from nemo_gym.server_runtime.supervisor.h2_ping_sidecar.launcher import H2PingSidecarManager, start_h2_ping_sidecar
from nemo_gym.server_runtime.supervisor.harness_version import resolve_harness_version
from nemo_gym.server_runtime.supervisor.server_venv import (
    _is_complete_venv,
    get_venv_path,
    run_command,
    setup_env_command,
)
from nemo_gym.telemetry.config import MemoryProfilingConfig
from nemo_gym.telemetry.memory import MemoryProfiler, ServerMemoryTarget, process_tree_memory_supported
from nemo_gym.telemetry.metrics import record_active_servers
from nemo_gym.telemetry.setup import (
    configure_telemetry_env,
    get_telemetry,
    init_telemetry,
    is_telemetry_metrics_enabled,
    memory_profiling_config_from_env,
    shutdown_telemetry,
    telemetry_config_from_global_config,
)
from nemo_gym.telemetry.startup import STARTUP_SETUP_DONE_NS_ENV, SupervisorStartup
from nemo_gym.utils.venv_setup import SETUP_COMPLETE_MARKER


# Grace period after SIGINT before escalating to SIGKILL. Kept short so Ctrl-C is responsive.
_GRACEFUL_SHUTDOWN_TIMEOUT_SEC: int = 1


# Grace period after SIGKILL for the kernel to reap the child and avoid <defunct> entries.
_FORCE_KILL_REAP_TIMEOUT_SEC: int = 2


# Model servers name their upstream endpoint inconsistently: `openai_base_url` (openai_model,
# azure_openai_model), `base_url` (inference_provider, vllm_model, and the local vLLM servers),
# `anthropic_base_url`. Matching on the shape of the key rather than a fixed list also covers
# configs that carry a provider URL literally instead of interpolating `policy_base_url`, which
# most inference_provider variants do.
_MODEL_SERVER_TYPE = "responses_api_models"


_BASE_URL_KEY_SUFFIX = "base_url"


_ENDPOINT_PROBE_TIMEOUT_SEC: float = 5.0


_ENDPOINT_POLL_INTERVAL_SEC: float = 3.0


# What a probe found. The distinction that matters is whether waiting could change the answer: a
# name that does not resolve will not start resolving, while a refused connection may be a server
# that is still coming up, and so may a gateway status from a proxy or load balancer in front of it.
_ENDPOINT_ANSWERING = "answering"


_ENDPOINT_REFUSED = "refused"


_ENDPOINT_STARTING = "starting"


_ENDPOINT_UNRESOLVABLE = "unresolvable"


# A proxy or load balancer answers these while nothing healthy is behind it yet, for example in
# front of vLLM replicas that are still loading weights, so they mean "not yet" rather than "here".
_ENDPOINT_STARTING_STATUS_CODES = frozenset({502, 503, 504})


def _collect_model_endpoints(global_config_dict: DictConfig) -> List[Tuple[str, str]]:
    """The upstream model endpoints named in the resolved config, as (config key, url) pairs.

    `wait_for_spinup` only polls Gym's own servers, and the Gym-side model server answers as soon
    as it starts whether or not anything is behind it, so these are the URLs nothing checks.

    `base_url` is typed `Union[str, List[str]]` on vllm_model and the local vLLM servers, where the
    list form spreads load across replicas. The local ones default to an empty list and are filled
    in after Gym launches vLLM, so an empty list means "not yet" rather than "misconfigured" and is
    skipped, as is an unset value.

    The key travels with the url because the endpoint that fails may be a judge or user model, and
    a message naming `policy_base_url` would then be wrong.
    """
    endpoints: List[Tuple[str, str]] = []
    seen: set[str] = set()
    for top_level_path, top_level_value in global_config_dict.items():
        if top_level_path in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS or not isinstance(top_level_value, DictConfig):
            continue

        model_servers = top_level_value.get(_MODEL_SERVER_TYPE)
        if not isinstance(model_servers, DictConfig):
            continue

        for server_config_dict in model_servers.values():
            if not isinstance(server_config_dict, DictConfig):
                continue

            for key, value in server_config_dict.items():
                if not str(key).endswith(_BASE_URL_KEY_SUFFIX):
                    continue

                urls = (
                    [value] if isinstance(value, str) else list(value) if isinstance(value, (list, ListConfig)) else []
                )
                for url in urls:
                    if not isinstance(url, str) or not url:
                        continue
                    # `http://x/v1` and `http://x/v1/` probe the same place.
                    trimmed = url.rstrip("/")
                    if trimmed in seen:
                        continue
                    seen.add(trimmed)
                    endpoints.append((str(key), url))

    return endpoints


def _endpoint_probe_url(base_url: str) -> str:
    """What to GET to find out whether `base_url` is being served.

    `GET /v1/models` is part of the OpenAI API, so most endpoints behind a `/v1` base URL answer it,
    but nothing here depends on that: any HTTP response other than a gateway status counts as
    answering, so an endpoint without it replies 404 and still passes. URLs that do not end in `/v1`
    are probed at their root.
    """
    trimmed = base_url.rstrip("/")
    return f"{trimmed}/models" if trimmed.endswith("/v1") else trimmed


def _is_dns_failure(error: BaseException) -> bool:
    """Whether a `requests` connection error was a name that does not resolve.

    `requests` reports this as a `ConnectionError` like any other, with the resolver failure nested
    inside, so the cause chain has to be walked rather than the class inspected.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ in ("NameResolutionError", "gaierror"):
            return True
        nested = next((arg for arg in getattr(error, "args", ()) if isinstance(arg, BaseException)), None)
        error = nested or error.__cause__ or error.__context__
    return False


def _probe_endpoint(base_url: str, timeout_seconds: float = _ENDPOINT_PROBE_TIMEOUT_SEC) -> str:
    """Whether anything answers at `base_url`, and if not, whether waiting could help.

    Answering is the bar, not healthy: a 401 or 404 means something is there, and requiring a 200
    would reject endpoints that need auth. The exception is 502, 503 and 504, which a proxy or load
    balancer returns while the server behind it is still starting; those are waited on like a
    refused connection. A completed TLS handshake counts too, even against a certificate this
    process does not trust, which is why `SSLError` is checked before `ConnectionError` it inherits
    from.

    The probe connects directly, ignoring `HTTP_PROXY` and the like, because model requests go
    through Gym's aiohttp client, which ignores them too. Through a proxy, an endpoint the proxy
    cannot reach would come back as 502 or 504 and be waited on until the timeout.
    """
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(_endpoint_probe_url(base_url), timeout=timeout_seconds)
        if response.status_code in _ENDPOINT_STARTING_STATUS_CODES:
            return _ENDPOINT_STARTING
        return _ENDPOINT_ANSWERING
    except requests.exceptions.SSLError:
        return _ENDPOINT_ANSWERING
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        return _ENDPOINT_UNRESOLVABLE if _is_dns_failure(e) else _ENDPOINT_REFUSED
    except requests.exceptions.RequestException:
        # Not probeable at all, such as a bad scheme or a redirect loop. Not a reason to hold up
        # startup; the request path reports it if it matters.
        return _ENDPOINT_ANSWERING


def _wait_for_model_endpoints(
    endpoints: List[Tuple[str, str]],
    timeout_seconds: float,
    poll_interval_seconds: float = _ENDPOINT_POLL_INTERVAL_SEC,
    monotonic=monotonic,
    sleep_fn=sleep,
) -> List[Tuple[str, str]]:
    """Wait for every endpoint to answer. Returns the ones that never did.

    Unresolvable names are reported once and not waited on. Refused connections and gateway
    statuses are waited on, because an inference server can take minutes to load weights and
    someone who starts thirty seconds early should not have to start over.
    """
    if timeout_seconds <= 0 or not endpoints:
        return []

    # The clock starts before the first round, not after it. That round is not free: an
    # unresolvable name costs a full resolver timeout, so several of them would otherwise push the
    # real wall time well past the bound the caller asked for.
    started_at = monotonic()

    waiting = []
    for key, url in endpoints:
        result = _probe_endpoint(url)
        if result == _ENDPOINT_UNRESOLVABLE:
            print(
                f"Model endpoint {url} ({key}) does not resolve. Waiting cannot fix a hostname, so it is not retried."
            )
        elif result in (_ENDPOINT_REFUSED, _ENDPOINT_STARTING):
            waiting.append((key, url))
    if not waiting:
        return []

    print(
        f"Waiting for {len(waiting)} model endpoint(s) to answer: "
        + ", ".join(f"{url} ({key})" for key, url in waiting)
        + f"\nIf an inference server is still loading weights this is expected. Waiting up to {timeout_seconds:.0f}s..."
    )

    poll_count = 0
    while True:
        if monotonic() - started_at >= timeout_seconds:
            return waiting

        sleep_fn(poll_interval_seconds)
        waiting = [(key, url) for key, url in waiting if _probe_endpoint(url) != _ENDPOINT_ANSWERING]
        if not waiting:
            print(f"All model endpoints are answering after {monotonic() - started_at:.0f}s.")
            return []

        poll_count += 1
        if poll_count % 10 == 0:
            print(f"  still waiting, {monotonic() - started_at:.0f}s elapsed")


# Matches the value `GlobalConfigDictParser` sets, so a caller that builds a config without going
# through the parser gets the same behaviour instead of silently skipping the check.
_DEFAULT_MODEL_ENDPOINT_READINESS_TIMEOUT_SEC: float = 600.0


def _model_endpoint_timeout_seconds(global_config_dict: DictConfig) -> float:
    """How long to wait for model endpoints, from config. 0 or a negative value skips the check.

    An unset key falls back to the same default the config parser applies. A value that is not a
    number is a configuration mistake, so it is reported as one rather than surfacing as a
    `ValueError` traceback from `float()`.
    """
    value = global_config_dict.get(MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME)
    if value is None:
        return _DEFAULT_MODEL_ENDPOINT_READINESS_TIMEOUT_SEC

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"`{MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME}` must be a number of seconds, got {value!r}. "
            "Set it to 0 to skip waiting for model endpoints."
        ) from None


_DEFAULT_SERVER_SPINUP_TIMEOUT_SEC: float = float(DEFAULT_SERVER_SPINUP_TIMEOUT_SECONDS)


# Longest single readiness probe of a Gym server. A probe is capped further by the time left before the deadline.
_SERVER_PROBE_TIMEOUT_SEC: float = 5.0


def _server_spinup_timeout_seconds(global_config_dict: DictConfig) -> float:
    """How long to wait for Gym servers to become ready, from config. 0 or a negative value waits forever.

    An unset or null key falls back to the same default the config parser applies.
    Environment interpolation yields a string, so numeric strings are accepted.
    Anything else is reported as a `ConfigError` rather than a `TypeError` traceback mid-startup.
    """
    value = global_config_dict.get(SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME)
    if value is None:
        return _DEFAULT_SERVER_SPINUP_TIMEOUT_SEC

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"`{SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME}` must be a number of seconds, got {value!r}. "
            "Set it to 0 to wait for Gym servers without a limit."
        ) from None


def _server_shutdown_timeout_seconds(global_config_dict: DictConfig) -> float:
    """The finite shared grace period for managed server process groups."""
    value = global_config_dict.get(SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME)
    if value is None:
        return float(_GRACEFUL_SHUTDOWN_TIMEOUT_SEC)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = float("nan")
    if isinstance(value, bool) or not isfinite(seconds) or seconds < 0:
        raise ConfigError(
            f"`{SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME}` must be finite nonnegative seconds, got {value!r}."
        )
    return seconds


def _signal_server_group(process: Popen, signal_number: int) -> None:
    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        pass


def _server_group_exists(process: Popen) -> bool:
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    return True


class _ConfiguredServer(NamedTuple):
    top_level_path: str
    server_type: str
    name: str
    config: DictConfig
    entrypoint_fpath: Path
    dir_path: Path


def _configured_servers(global_config_dict: DictConfig) -> Iterator[_ConfiguredServer]:
    """Yield each server instance in the config that has an entrypoint to launch."""
    top_level_paths = [k for k in global_config_dict.keys() if k not in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS]

    # TODO there is a better way to resolve this that uses nemo_gym/config/global_config.py::ServerInstanceConfig
    for top_level_path in top_level_paths:
        server_config_dict = global_config_dict[top_level_path]
        if not isinstance(server_config_dict, DictConfig):
            continue

        # Top-level mappings may be interpolation inputs rather than server instances.
        first_key = next((key for key in server_config_dict if key in SERVER_TYPE_KEYS), None)
        if first_key is None:
            continue
        server_config_dict = server_config_dict[first_key]
        if not isinstance(server_config_dict, DictConfig) or not server_config_dict:
            continue
        second_key = list(server_config_dict)[0]
        server_config_dict = server_config_dict[second_key]
        if not isinstance(server_config_dict, DictConfig):
            continue

        if "entrypoint" not in server_config_dict:
            continue

        # Started outside this run (e.g. in a trusted container that mounts data the other servers
        # must not see); clients reach it at its configured host and port.
        if server_config_dict.get("external", False):
            continue

        # TODO: This currently only handles relative entrypoints. Later on we can resolve the absolute path.
        entrypoint_fpath = Path(server_config_dict.entrypoint)
        assert not entrypoint_fpath.is_absolute()

        # Resolve cwd-first (a local server), else the install location for built-ins.
        dir_path = _resolve_server_dir(Path(first_key, second_key))

        yield _ConfiguredServer(top_level_path, first_key, second_key, server_config_dict, entrypoint_fpath, dir_path)


# Ray reads this when it's imported. Set to "0", it makes Ray calls fail instead of starting a private cluster.
RAY_ENABLE_AUTO_CONNECT_ENV_VAR_NAME = "RAY_ENABLE_AUTO_CONNECT"


def _ray_server_names(configured_servers: List[_ConfiguredServer]) -> List[str]:
    """Names of the configured servers that declare `ray_enabled = True`, so this run must start or join Ray.

    A declaration that can't be read from the entrypoint's source, such as one inherited from another module,
    doesn't count. Such a server fails at startup with an error asking it to declare `ray_enabled = True` itself.
    """
    ray_server_names = [
        server.top_level_path
        for server in configured_servers
        if entrypoint_ray_enabled(server.dir_path / server.entrypoint_fpath) is True
    ]
    if ray_server_names and not ray_is_installed():
        raise ConfigError(
            f"These servers use Ray, but Ray isn't installed where `gym` runs: {', '.join(ray_server_names)}. "
            "Install with:\n  pip install nemo-gym[ray]"
        )
    return ray_server_names


# Read by venv setup besides UV_*. Passed as a task argument, not in runtime_env, which Ray writes to its logs.
_FORWARDED_ENV_VAR_NAMES = ("NEMO_GYM_ALLOW_PRERELEASE", "NEMO_GYM_EXTRA_ROOTS", "NEMO_GYM_ALLOWED_COMPONENT_ROOTS")


def _setup_server_venvs_on_this_node(
    servers: List[Tuple[str, Path, Optional[Path]]], global_config_dict: DictConfig, env_vars: Dict[str, str]
) -> None:
    """Set up each server's venv on the node this runs on.

    A venv whose shared-storage marker is visible here is on storage shared with the node `gym` runs on, so it is
    skipped.
    """
    import ray

    os.environ.update(env_vars)
    node_ip = ray.util.get_node_ip_address()
    for server_name, dir_path, marker_path in servers:
        if marker_path is not None and marker_path.exists():
            continue
        # Per-node name, so nodes sharing a log dir write separate logs
        label = f"{server_name}@{node_ip}"
        command = setup_env_command(dir_path, global_config_dict, label)
        process = run_command(command, dir_path, label, global_config_dict=global_config_dict)
        if process.wait():
            raise RuntimeError(f"Setting up the venv of `{label}` failed with exit code {process.returncode}.")


def _setup_server_venvs_on_other_nodes(
    configured_servers: List[_ConfiguredServer],
    ray_server_names: List[str],
    global_config_dict: DictConfig,
    timeout_seconds: float,
) -> None:
    """Set up the venvs of servers that use Ray on every other node of the Ray cluster.

    These servers run Ray tasks on other nodes with their venv's interpreter, so the venv must exist there too.
    Each server's launch command sets it up on the node `gym` runs on.
    """
    import ray
    from ray.exceptions import RayError, TaskUnschedulableError
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    this_node_id = ray.get_runtime_context().get_node_id()
    node_ips = {
        node["NodeID"]: node["NodeManagerAddress"]
        for node in ray.nodes()
        if node["Alive"] and node["NodeID"] != this_node_id
    }
    if not node_ips:
        return

    # A node that sees a marker written here shares the venv's storage with the node `gym` runs on, so it skips that venv.
    servers: Dict[Path, Tuple[str, Path, Optional[Path]]] = {}
    for server in configured_servers:
        if server.top_level_path in ray_server_names and server.dir_path not in servers:
            venv_path = get_venv_path(server.dir_path, global_config_dict)
            marker_path = venv_path.with_name(f"{venv_path.name}.{uuid4().hex}.shared-storage-marker")
            servers[server.dir_path] = (server.top_level_path, server.dir_path, marker_path)
    env_vars = {
        key: value for key, value in os.environ.items() if key.startswith("UV_") or key in _FORWARDED_ENV_VAR_NAMES
    }
    server_names = ", ".join(name for name, _, _ in servers.values())

    print(f"Setting up venvs on {len(node_ips)} other Ray node(s) for: {server_names}")
    refs = {}
    try:
        for name, dir_path, marker_path in list(servers.values()):
            try:
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                marker_path.touch()
            except OSError:
                # Read-only venv storage, such as a prebuilt image: each node's own setup check decides instead
                servers[dir_path] = (name, dir_path, None)
        # num_cpus=0 so a node whose CPUs are all reserved still runs its setup.
        setup_task = ray.remote(num_cpus=0)(_setup_server_venvs_on_this_node)
        for node_id in node_ips:
            ref = setup_task.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False),
                runtime_env={"py_executable": sys.executable},
            ).remote(list(servers.values()), global_config_dict, env_vars)
            refs[ref] = node_id
        done, pending = ray.wait(
            list(refs), num_returns=len(refs), timeout=timeout_seconds if timeout_seconds > 0 else None
        )
        if pending:
            raise ServerSpinupTimeoutError(
                f"Timed out after {timeout_seconds:g}s setting up the venvs of {server_names} on Ray node(s) "
                f"{', '.join(node_ips[refs[ref]] for ref in pending)}.\n"
                f"Raise the limit with `++{SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME}=<seconds>`, "
                "or set it to 0 to wait without a limit."
            )
        for ref in done:
            try:
                ray.get(ref)
            except TaskUnschedulableError:
                # A node being drained or removed will not run the servers' tasks either
                print(f"Skipped venv setup on Ray node {node_ips[refs[ref]]}: it can no longer run tasks")
            except RayError as error:
                raise ServerStartFailedError(
                    f"Setting up the venvs of {server_names} failed on Ray node {node_ips[refs[ref]]}: {error}",
                    server_name=server_names,
                    errno=None,
                ) from error
    except BaseException:
        for ref in refs:
            ray.cancel(ref, force=True)
        raise
    finally:
        for _, _, marker_path in servers.values():
            if marker_path is not None:
                marker_path.unlink(missing_ok=True)


def _server_launch_command(
    dir_path: Path,
    global_config_dict: DictConfig,
    server_name: str,
    entrypoint_fpath: Path,
) -> str:
    """Shell command that sets up a server's venv and starts its entrypoint with that venv's own interpreter.

    The interpreter is named explicitly instead of relying on the bare `python` that `source bin/activate`
    puts on PATH: a venv copied or moved after creation still names its original prefix in `bin/activate`,
    so activating it would silently run a different interpreter than `uv_venv_dir` selected.

    The middle line records when venv setup finished.
    The server uses it to separate venv setup from interpreter start and import time in its startup stages (see `nemo_gym.telemetry.startup`).
    It reads the clock with the venv's own interpreter because `date +%s%N` does not work on macOS.
    """
    venv_python_fpath = get_venv_path(dir_path, global_config_dict) / "bin" / "python"
    return f"""{setup_env_command(dir_path, global_config_dict, server_name)} \\
    && export {STARTUP_SETUP_DONE_NS_ENV}=$({shlex.quote(str(venv_python_fpath))} -c 'import time; print(time.time_ns())') \\
    && {shlex.quote(str(venv_python_fpath))} {shlex.quote(str(entrypoint_fpath))}"""


def _project_root(dir_path: Path) -> Path | None:
    """The component root a server gets on PYTHONPATH next to its own directory, or None in a wheel install.

    Server entrypoints are executed as files (``python app.py``). In a source checkout the component root lets
    package-qualified imports such as ``responses_api_agents.foo.helpers`` resolve from the same checkout instead
    of an older installed Gym distribution. In a wheel install that root is the parent's site-packages; adding it
    would shadow each server venv's own dependencies.
    """
    return dir_path.parent.parent if (PARENT_DIR / "pyproject.toml").is_file() else None


def _reads_config_dict_file(server: _ConfiguredServer, global_config_dict: DictConfig) -> bool:
    """Whether the Gym a server imports reads the config from the file `NEMO_GYM_CONFIG_DICT_FILE` names.

    The name of the file's variable arrived in Gym together with the code that reads the file.
    """
    return _server_gym_imports(
        server, global_config_dict, "from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME"
    )


def _sends_the_run_token(server: _ConfiguredServer, global_config_dict: DictConfig) -> bool:
    """Whether the Gym a server imports sends the run's token with its calls (`nemo_gym.core.run_token`)."""
    return _server_gym_imports(server, global_config_dict, "from nemo_gym.core.run_token import RUN_TOKEN_HEADER")


def _refuse_servers_that_cannot_send_the_run_token(
    configured_servers: list[_ConfiguredServer], global_config_dict: DictConfig
) -> None:
    """With `require_run_token`, refuse a run in which a server's Gym does not send the run's token: the other
    servers would refuse its calls to their orchestration routes."""
    unable = [
        server.top_level_path for server in configured_servers if not _sends_the_run_token(server, global_config_dict)
    ]
    if unable:
        raise ConfigError(
            f"require_run_token is set, but the reused venv of these servers holds a Gym that does not send the run's "
            f"token: {', '.join(unable)}. Upgrade nemo-gym in those venvs, or have them set up again with "
            f"`++{SKIP_VENV_IF_PRESENT_KEY_NAME}=false`."
        )


def _server_gym_imports(server: _ConfiguredServer, global_config_dict: DictConfig, statement: str) -> bool:
    """Whether the Gym a server imports runs ``statement``, an import that only a Gym with a feature can run.

    A venv set up in this run holds this process's Gym, which can. A complete venv that `skip_venv_if_present`
    reuses is not set up again and can hold an older Gym, so its own interpreter is asked, from the directory and
    with the import path the server starts with. Nothing is installed or written in the venv. An interpreter that
    cannot answer counts as one whose Gym cannot.

    A server inside this checkout is not asked: its launch puts the checkout before the venv's packages on the
    import path, so it imports this process's Gym whatever Gym its venv holds.
    """
    venv_path = get_venv_path(server.dir_path, global_config_dict)
    # The marker first: `_is_complete_venv` warns about a venv without it, and the setup command already does.
    reused = (
        global_config_dict[SKIP_VENV_IF_PRESENT_KEY_NAME]
        and (venv_path / SETUP_COMPLETE_MARKER).is_file()
        and _is_complete_venv(venv_path)
    )
    project_root = _project_root(server.dir_path)
    # Resolved on both sides: the server's directory is found under the physical working directory, and
    # `PARENT_DIR` keeps the path Gym was imported from, which can go through a symlink.
    if not reused or (project_root is not None and project_root.resolve() == PARENT_DIR.resolve()):
        return True
    # From the server's directory, like its launch: `python -c` imports from the working directory first.
    # `-B` writes no bytecode beside the modules it imports.
    asked = run_command(
        f"cd {shlex.quote(str(server.dir_path))} && {shlex.quote(str(venv_path / 'bin' / 'python'))} "
        f"-B -c {shlex.quote(statement)} > /dev/null 2>&1",
        server.dir_path,
        server_name=server.top_level_path,
        project_root=project_root,
        global_config_dict=global_config_dict,
    )
    return asked.wait() == 0


def _process_starts_with(env: dict[str, str]) -> bool:
    """Whether the operating system starts a process that has these environment variables besides this one's."""
    try:
        Popen(["/bin/bash", "-c", ":"], env=os.environ | env).wait()
    except OSError as error:
        if error.errno != errno.E2BIG:
            raise
        return False
    return True


class ServerStartupStopped(RuntimeError):
    """A requested startup stop, with the resulting cleanup status."""

    clean: bool = False


class ServerSpinupTimeoutError(RuntimeError):
    """Gym servers did not become ready within `server_spinup_timeout_seconds`."""

    failure_kind = SERVER_SPINUP_TIMEOUT


class ServerStartFailedError(RuntimeError):
    """A Gym server process (or the head server) exited before it was ready, or its venv setup failed on a Ray node.

    ``failure_kind`` is ``server_start_failed``. ``errno`` is the errno of the bind error the server printed, when it
    printed one: ``errno.EADDRINUSE`` means another process took its port between the port check and the bind.
    """

    failure_kind = SERVER_START_FAILED

    def __init__(self, message: str, *, server_name: str, errno: int | None) -> None:
        super().__init__(message)
        self.server_name = server_name
        self.errno = errno


class HeadServerUnresponsiveError(ServerStartFailedError):
    """The head server's thread is running but it never answered within `head_server_spinup_timeout_seconds`.

    Not resumable: the CLI exits with ``stop_exit_code`` (76), which a job chain reads as "another attempt cannot
    help", instead of holding its allocation in the wait.
    """

    stop_exit_code = 76


# How long the supervisor waits for a live head server to answer. 0 or a negative value waits forever.
HEAD_SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME = "head_server_spinup_timeout_seconds"
_DEFAULT_HEAD_SERVER_SPINUP_TIMEOUT_SEC = 900.0


def _head_server_spinup_timeout_seconds(global_config_dict: DictConfig) -> float:
    value = global_config_dict.get(HEAD_SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME)
    if value is None:
        return _DEFAULT_HEAD_SERVER_SPINUP_TIMEOUT_SEC
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"`{HEAD_SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME}` must be a number of seconds, got {value!r}."
        ) from None


def _port_bind_errno(host: str, port: int) -> int | None:
    """The errno of binding ``host:port`` now, as uvicorn binds it, or None when the port is free."""
    probe = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))
    except OSError as error:
        return error.errno
    finally:
        probe.close()
    return None


# uvicorn's report of a failed bind: "[Errno 98] error while attempting to bind on address (...)".
_BIND_ERRNO_PATTERN = re.compile(r"\[Errno (\d+)\] error while attempting to bind")


def _bind_errno(stderr: str | None) -> int | None:
    """The errno of the bind error a server printed on stderr, or None when it printed none."""
    match = _BIND_ERRNO_PATTERN.search(stderr or "")
    return int(match.group(1)) if match else None


# The most of a server's latest output the supervisor keeps, to report why it exited before it was ready.
_SERVER_OUTPUT_TAIL_BYTES = 64 * 1024


class _OutputTail:
    """Forward a server's output pipe to ``sink`` as it arrives, and keep its last ``max_bytes``.

    The operator still sees every line live, and the supervisor can read the error a server printed before it
    exited, such as the bind error that names an occupied port.
    """

    def __init__(self, source: IO[bytes], sink: IO, max_bytes: int = _SERVER_OUTPUT_TAIL_BYTES) -> None:
        self._source = source
        self._sink = sink
        self._max_bytes = max_bytes
        self._tail = bytearray()
        self._lock = Lock()
        self._thread = Thread(target=self._pump, name="gym-server-output", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while chunk := os.read(self._source.fileno(), 65536):
                with self._lock:
                    self._tail += chunk
                    del self._tail[: -self._max_bytes]
                self._forward(chunk)
        finally:
            self._source.close()

    def _forward(self, chunk: bytes) -> None:
        try:
            buffer = getattr(self._sink, "buffer", None)
            if buffer is not None:
                buffer.write(chunk)
                buffer.flush()
            else:
                self._sink.write(chunk.decode("utf-8", errors="replace"))
                self._sink.flush()
        except (OSError, ValueError):
            pass  # A closed sink must not stop the pipe from draining, or the server would block on a full pipe.

    def text(self, timeout_s: float = 5.0) -> str:
        """The kept output, after waiting up to ``timeout_s`` for an exited server's pipe to drain."""
        self._thread.join(timeout_s)
        with self._lock:
            return bytes(self._tail).decode("utf-8", errors="replace")


def _startup_outcome(error: BaseException) -> str:
    """How a startup that raised `error` ended, as the startup telemetry reports it."""
    if isinstance(error, ServerSpinupTimeoutError):
        return "timeout"
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    return "failed"


def _port_was_taken(error: BaseException) -> bool:
    """Whether a start failed because a server's port was in use: the one failure a start on a fresh port fixes."""
    return isinstance(error, ServerStartFailedError) and error.errno == errno.EADDRINUSE


class _RunToken(NamedTuple):
    """The run's token, and, when the run requires it, the file that holds it for the other processes of this user on
    this host."""

    token: str
    # Whether this run made the token, rather than finding one set for it.
    minted: bool
    # Whether the run requires the token (`require_run_token`): only then is its file written.
    required: bool = False
    # The address clients reach the head server at, which names the token's file; None until `publish` wrote it.
    head_server_address: tuple[str, int] | None = None

    @classmethod
    def start(cls, required: bool = False) -> "_RunToken":
        """Give this process the run's token unless it has one (`mint_run_token`), so every server it starts inherits
        it."""
        minted = mint_run_token()
        return cls(run_token(), minted, required)

    def publish(self, head_server_config: DictConfig | None) -> "_RunToken":
        """When the run requires the token, write its file for the address clients reach the head server at, and
        return the token with it.

        A run that does not require the token writes no file: its servers do not check the token unless their class
        requires it, and a client in another process of such a server sets `NEMO_GYM_RUN_TOKEN`. The file is written
        only once this run's head server holds that address: a launcher whose head server cannot bind it, because
        another run holds it, would otherwise replace that run's file, and remove it when its own start fails.
        """
        host, port = (head_server_config or {}).get("host"), (head_server_config or {}).get("port")
        if not self.required or host is None or port is None:
            return self
        address = (_connectable_client_host(str(host)), int(port))
        try:
            write_run_token_file(*address, self.token)
        except OSError as error:
            # The file only spares clients on this host from setting the token; the run's servers do not need it.
            print(
                f"Could not write the run's token file ({error}). A client that this launcher does not start, "
                f"such as `gym eval` in another shell, needs {RUN_TOKEN_ENV} set to the run's token."
            )
            return self
        return self._replace(head_server_address=address)

    def end(self) -> None:
        """Remove the token's file, and the token when this run made it, so that the next run in this process makes
        its own."""
        if self.head_server_address is not None:
            remove_run_token_file(*self.head_server_address, self.token)
        if self.minted and os.environ.get(RUN_TOKEN_ENV) == self.token:
            del os.environ[RUN_TOKEN_ENV]


class ServerSupervisor:  # pragma: no cover
    _head_server: uvicorn.Server
    _head_server_thread: Thread
    _head_server_instance: HeadServer

    _processes: Dict[str, Popen]
    # The output tail of each server in `_processes`, from the stream its errors go to.
    _output_tails: Dict[str, _OutputTail]
    _server_instance_display_configs: List[ServerInstanceDisplayConfig]
    _server_client: ServerClient
    _memory_profiler: MemoryProfiler | None
    _memory_profiling_config: MemoryProfilingConfig
    _telemetry_metrics_enabled: bool
    _h2_ping_sidecar: H2PingSidecarManager | None
    # Created by `_start`, so its clock starts with the startup it measures.
    _startup: Optional[SupervisorStartup] = None
    _server_shutdown_timeout_seconds: float = _GRACEFUL_SHUTDOWN_TIMEOUT_SEC
    # The file that holds a config too long for an environment variable, until shutdown.
    _config_dict_file: Path | None = None
    # The run's token and its file, from the start of the servers until shutdown.
    _run_token: Optional["_RunToken"] = None

    def __init__(
        self, *, use_current_environment: bool = False, stop_requested: Callable[[], bool] | None = None
    ) -> None:
        self._use_current_environment = use_current_environment
        self._stop_requested = stop_requested
        self._head_server = None
        self._processes = {}

    def start(self, global_config_dict_parser_config: GlobalConfigDictParserConfig) -> None:
        """Start the head server and every configured server, and wait until all of them are ready.

        Any failure or interrupt before readiness shuts down everything started so far, then re-raises.
        Callers reach their own `shutdown()` only after this returns.
        Managed servers run in their own sessions, so shutdown owns delivery of their interrupt.
        """
        for attempt in (1, 2):
            self._processes = dict()
            self._output_tails = dict()
            self._head_server = None
            self._h2_ping_sidecar = None
            # Until every server is ready, a server that exits is a failed start (see poll()).
            self._servers_ready = False
            try:
                self._start(global_config_dict_parser_config)
                return
            except BaseException as error:
                # Before shutdown, which flushes telemetry, so the failed startup's spans are exported.
                if self._startup is not None:
                    self._startup.abort(_startup_outcome(error), error)
                # The sidecar rewrote the model URLs in the config; a second start would point them at a stopped one.
                sidecar_started = self._h2_ping_sidecar is not None
                may_retry = (
                    attempt == 1
                    and not sidecar_started
                    and not self._use_current_environment
                    and _port_was_taken(error)
                )
                # A process sets up its telemetry only once, so the second start must find it still running.
                clean = self.shutdown(keep_telemetry=True) if may_retry else self.shutdown()
                if isinstance(error, ServerStartupStopped):
                    error.clean = clean
                    raise
                # A head server that outlived the shutdown still holds its port.
                if not may_retry or self._head_server is not None or not self._move_to_a_fresh_port(error):
                    if may_retry:
                        shutdown_telemetry()
                    raise

    def _check_startup_stop(self) -> None:
        if self._stop_requested is not None and self._stop_requested():
            raise ServerStartupStopped("Gym server startup was stopped")

    def _move_to_a_fresh_port(self, error: BaseException) -> bool:
        """After a server found its port in use, give it a fresh one in the config every server is started from.

        Each server learns every other server's port from that config when it starts, so the caller starts them all
        again. Only a bind that failed with EADDRINUSE qualifies. The head server moves the same way: every server and
        the collection client read its port from that config.
        """
        if not _port_was_taken(error):
            return False
        global_config_dict = get_global_config_dict()
        if error.server_name == HEAD_SERVER_KEY_NAME:
            server_config = global_config_dict.get(HEAD_SERVER_KEY_NAME)
        else:
            server_config = getattr(self, "_server_configs", {}).get(error.server_name)
        if server_config is None:
            return False
        taken = [config.get("port") for config in getattr(self, "_server_configs", {}).values()]
        taken.append(global_config_dict.get(HEAD_SERVER_KEY_NAME, {}).get("port"))
        port = _find_open_port_using_range(
            disallowed_ports=[port for port in taken if isinstance(port, int)],
            port_range_low=global_config_dict[PORT_RANGE_LOW_KEY_NAME],
            port_range_high=global_config_dict[PORT_RANGE_HIGH_KEY_NAME],
        )
        print(
            f"`{error.server_name}` could not bind port {server_config.get('port')}: address already in use. "
            f"Starting every server again once, with `{error.server_name}` on port {port}."
        )
        # The key exists (config resolution set it), so a struct-mode config accepts the new value.
        server_config["port"] = port
        return True

    def _start(self, global_config_dict_parser_config: GlobalConfigDictParserConfig) -> None:
        # Each started server's node in the config it is started from, for a retry on a fresh port.
        self._server_configs: Dict[str, DictConfig] = {}
        self._spinup_seconds_used = 0.0
        self._startup = SupervisorStartup()
        self._check_startup_stop()
        global_config_dict = get_global_config_dict(global_config_dict_parser_config=global_config_dict_parser_config)

        # Fail fast before starting Ray if nothing is configured to run (covers env run and the
        # e2e rollout-collection path, which both start servers via this method).
        GlobalConfigDictParser().raise_on_no_server_instances(global_config_dict)
        self._server_spinup_timeout_seconds = _server_spinup_timeout_seconds(global_config_dict)
        self._head_server_spinup_timeout_seconds = _head_server_spinup_timeout_seconds(global_config_dict)
        self._server_shutdown_timeout_seconds = _server_shutdown_timeout_seconds(global_config_dict)
        self._startup.mark("load_config")

        # Translate the `telemetry:` block into NEMO_GYM_OTEL_* env vars *before* anything is
        # spawned. run_command copies os.environ into every server process, and that copy is
        # the only channel these settings have — the servers share no memory with this one.
        # Also mints the run id they all report, so a backend can group one run's processes.
        telemetry_config = telemetry_config_from_global_config(global_config_dict)
        configure_telemetry_env(telemetry_config)
        init_telemetry(server_name="supervisor", server_type="supervisor")
        self._memory_profiler = None
        self._memory_profiling_config = memory_profiling_config_from_env(telemetry_config.memory_profiling)
        self._telemetry_metrics_enabled = is_telemetry_metrics_enabled()
        self._startup.begin_trace()
        self._startup.mark("init_telemetry")

        configured_servers = list(_configured_servers(global_config_dict))
        harness_sources = {
            server.top_level_path: resolve_harness_version(server.name, server.config)
            for server in configured_servers
            if server.server_type == "responses_api_agents"
        }

        # Start or join Ray only when a configured server may use it. Servers inherit the cluster address through
        # the config dict below, so this has to happen before any of them are spawned.
        # Note: initialize_ray modifies the global config dict - updates `ray_head_node_address`
        ray_server_names = _ray_server_names(configured_servers)
        if ray_server_names:
            print(f"Initializing Ray for servers that use it: {', '.join(ray_server_names)}")
            initialize_ray()
            self._startup.mark("init_ray")
            if global_config_dict.get(SETUP_VENVS_ON_EVERY_RAY_NODE_KEY_NAME, False):
                setup_started_at = monotonic()
                _setup_server_venvs_on_other_nodes(
                    configured_servers, ray_server_names, global_config_dict, self._server_spinup_timeout_seconds
                )
                # Counts against the spin-up budget, so this setup and server readiness share one timeout
                self._spinup_seconds_used = monotonic() - setup_started_at
                self._startup.mark("setup_venvs_on_other_ray_nodes")

        # Start the HTTP/2 PING sidecar (if `sidecar.enabled`) and point model URLs at it. This
        # must come before the config is serialized below, which is how every server learns its URLs.
        # A dry run only builds venvs and talks to no model, so it starts nothing.
        if not global_config_dict[DRY_RUN_KEY_NAME]:
            self._h2_ping_sidecar = start_h2_ping_sidecar(global_config_dict)
            if self._h2_ping_sidecar is not None:
                self._startup.mark("start_h2_ping_sidecar")

        # Assume Nemo Gym Run is for a single agent.
        config_dict_env = self._config_dict_env(
            GlobalConfigDictParser.server_config_yaml(global_config_dict), configured_servers, global_config_dict
        )

        # Before the head server and the servers start, so that each server inherits the run's token. When the run
        # requires the token, its file is written once the head server holds its address (below).
        run_token_required = RunTokenConfig.model_validate(global_config_dict).require_run_token
        self._run_token = _RunToken.start(required=run_token_required)
        if run_token_required:
            _refuse_servers_that_cannot_send_the_run_token(configured_servers, global_config_dict)

        self._check_startup_stop()
        # We always run the head server in this `run` command.
        self._head_server, self._head_server_thread, self._head_server_instance = HeadServer.run_webserver()
        self._startup.mark("start_head_server")

        self._server_instance_display_configs: List[ServerInstanceDisplayConfig] = []

        start_time = time()

        for (
            top_level_path,
            first_key,
            second_key,
            server_config_dict,
            entrypoint_fpath,
            dir_path,
        ) in configured_servers:
            self._server_configs[top_level_path] = server_config_dict
            command: str | list[str]
            if self._use_current_environment:
                print(f"Starting `{top_level_path}` with {sys.executable}")
                command = [sys.executable, str(entrypoint_fpath)]
            else:
                print(f"Starting `{top_level_path}` from venv {get_venv_path(dir_path, global_config_dict)}")
                command = _server_launch_command(dir_path, global_config_dict, top_level_path, entrypoint_fpath)

            extra_env = config_dict_env | {NEMO_GYM_CONFIG_PATH_ENV_VAR_NAME: top_level_path}
            if hermes_source := harness_sources.get(top_level_path):
                extra_env["HERMES_SPEC"] = hermes_source
            if top_level_path not in ray_server_names:
                # A server that uses Ray without declaring it then fails on its first Ray call, rather than
                # starting a private cluster in each of its processes.
                extra_env[RAY_ENABLE_AUTO_CONNECT_ENV_VAR_NAME] = "0"
            extra_env |= self._startup.server_env(top_level_path, first_key)
            process = self._spawn_server(
                top_level_path,
                command,
                dir_path,
                project_root=_project_root(dir_path),
                extra_env=extra_env,
                start_new_session=True,
            )
            self._check_startup_stop()
            # In dry run mode, wait for each setup command to finish before starting the next.
            # This installs uv virtual environments serially, which significantly reduces uv
            # cache size. For Nemotron's set of environments, parallel installation can produce
            # a cache 10-20GB larger than serial installation.
            if global_config_dict[DRY_RUN_KEY_NAME]:
                print("DRY_RUN enabled: setup commands are run serially")
                process.wait()

            host = server_config_dict.get("host")
            port = server_config_dict.get("port")

            self._server_instance_display_configs.append(
                ServerInstanceDisplayConfig(
                    process_name=top_level_path,
                    server_type=first_key,
                    name=second_key,
                    dir_path=str(dir_path),
                    entrypoint=str(entrypoint_fpath),
                    host=host,
                    port=port,
                    url=f"http://{host}:{port}" if host and port else None,
                    pid=process.pid,
                    config_path=top_level_path,
                    start_time=start_time,
                )
            )

        self._head_server_instance.set_server_instances(
            [inst.model_dump(mode="json") for inst in self._server_instance_display_configs]
        )

        # `gym.servers.active` is a gauge, so exactly one process may write it or the
        # exported value is just whoever wrote last. The supervisor is the only process
        # that knows the fleet size, so it is the only writer (see telemetry/metrics.py).
        record_active_servers(len(self._server_instance_display_configs))
        self._startup.mark("spawn_servers")

        self._server_client = ServerClient(
            head_server_config=ServerClient.load_head_server_config(),
            global_config_dict=global_config_dict,
        )

        self._wait_for_head_server()
        self._startup.mark("wait_for_head_server")
        # Only now that this run's head server holds its address (`_RunToken.publish`).
        self._run_token = self._run_token.publish(global_config_dict.get(HEAD_SERVER_KEY_NAME))

        print("Waiting for servers to spin up")
        if global_config_dict[DRY_RUN_KEY_NAME]:
            self.wait_for_dry_run_spinup()
        else:
            self.wait_for_server_readiness(global_config_dict)

    def _config_dict_env(
        self, config_dict_yaml_str: str, configured_servers: list[_ConfiguredServer], global_config_dict: DictConfig
    ) -> dict[str, str]:
        """The environment variables that give every server the config: the config itself, or a file that holds it.

        A config can outgrow what the operating system accepts in one environment variable, for example a
        Harbor taskset's hash for each of tens of thousands of tasks. Both variables are always set, one of them
        empty, so a server never reads a variable inherited from this process's own environment.

        The file needs a Gym that reads it in every server. When a reused venv holds one that does not, the config
        stays in the variable as long as the operating system accepts it there.
        """
        in_variable = {
            NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME: config_dict_yaml_str,
            NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME: "",
        }
        config_bytes = len(config_dict_yaml_str.encode())
        if config_bytes <= MAX_CONFIG_DICT_ENV_BYTES:
            return in_variable
        variable_only = [
            server.top_level_path
            for server in configured_servers
            if not self._use_current_environment and not _reads_config_dict_file(server, global_config_dict)
        ]
        if variable_only:
            if _process_starts_with(in_variable):
                return in_variable
            raise ConfigError(
                f"The config is {config_bytes:,} bytes, more than this host accepts in one environment variable, and "
                f"the reused venv of these servers has no Gym that reads it from a file: {', '.join(variable_only)}. "
                "Their interpreter could not import NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME from "
                "nemo_gym.config.global_config. Upgrade nemo-gym in those venvs, or have them set up again with "
                f"`++{SKIP_VENV_IF_PRESENT_KEY_NAME}=false`."
            )
        # The config holds API keys: mkstemp makes the file readable by this user only.
        descriptor, path = mkstemp(prefix="nemo-gym-config-", suffix=".yaml")
        self._config_dict_file = Path(path)
        with open(descriptor, "w", encoding="utf-8") as file:
            file.write(config_dict_yaml_str)
        return {NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME: "", NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME: path}

    def _spawn_server(
        self,
        server_name: str,
        command: str | list[str],
        dir_path: Path,
        *,
        project_root: Path | None,
        extra_env: Dict[str, str],
        global_config_dict: DictConfig | None = None,
        start_new_session: bool = False,
    ) -> Popen:
        """Start one server, forwarding the stream its errors go to and keeping that stream's tail for poll()."""
        if global_config_dict is None:
            global_config_dict = get_global_config_dict()
        # With a log dir the launch command merges stderr into stdout before `tee`, so the errors are on stdout.
        merged = isinstance(command, str) and bool(global_config_dict.get(NEMO_GYM_LOG_DIR_KEY_NAME))
        process = run_command(
            command,
            dir_path,
            server_name=server_name,
            project_root=project_root,
            global_config_dict=global_config_dict,
            stdout_target=PIPE if merged else None,
            stderr_target=None if merged else PIPE,
            extra_env=extra_env,
            start_new_session=start_new_session,
        )
        self._processes[server_name] = process
        self._output_tails[server_name] = (
            _OutputTail(process.stdout, sys.stdout) if merged else _OutputTail(process.stderr, sys.stderr)
        )
        return process

    def _wait_for_head_server(self) -> None:
        """Wait until the head server answers, for at most `head_server_spinup_timeout_seconds`.

        A head server thread that ended (a failed bind) never will: that is a typed start failure, with EADDRINUSE when
        its port is taken now, so `start` moves it to a fresh port once. A live head server that never answers is a
        `HeadServerUnresponsiveError`, which stops the run instead of holding its allocation.

        An answer on the head server's address counts only once this process's own head server has bound and started:
        when another Gym run holds the port, its head server answers there while ours fails to bind.
        """
        print("Waiting for head server to spin up")
        timeout_seconds = getattr(self, "_head_server_spinup_timeout_seconds", _DEFAULT_HEAD_SERVER_SPINUP_TIMEOUT_SEC)
        deadline = monotonic() + timeout_seconds if timeout_seconds > 0 else None
        poll_count = 0
        while True:
            self._check_startup_stop()
            # Checked before trusting an answer: a dead thread means our head server never bound its port.
            thread_alive = self._head_server_thread.is_alive()
            status = self._server_client.poll_for_status(HEAD_SERVER_KEY_NAME)
            own_started = self._own_head_server_started()
            if status == "success" and thread_alive and own_started:
                return
            if not thread_alive:
                head = getattr(getattr(self, "_head_server_instance", None), "config", None)
                bind_errno = _port_bind_errno(head.host, head.port) if head is not None else None
                raise ServerStartFailedError(
                    "server_start_failed: the head server exited before it was ready; its error is in the log "
                    + (
                        f"above. Its port {head.port} is already in use."
                        if bind_errno == errno.EADDRINUSE
                        else f"above. Set its port with `++{HEAD_SERVER_KEY_NAME}.port=<port>` if it is taken."
                    ),
                    server_name=HEAD_SERVER_KEY_NAME,
                    errno=bind_errno,
                )
            if deadline is not None and monotonic() >= deadline:
                if status == "success" and not own_started:
                    head = getattr(getattr(self, "_head_server_instance", None), "config", None)
                    where = f"port {head.port}" if head is not None else "its port"
                    reason = (
                        f"the head server did not start within {timeout_seconds:g}s, while another server answered on "
                        f"its {where} (another Gym run?)"
                    )
                else:
                    reason = (
                        f"the head server did not answer within {timeout_seconds:g}s although it is running "
                        f"(last status `{status}`)"
                    )
                raise HeadServerUnresponsiveError(
                    f"server_start_failed: {reason}. Stopping instead of waiting on the allocation. Raise the "
                    f"limit with `++{HEAD_SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME}=<seconds>`, or set it to 0 to wait "
                    "without a limit.",
                    server_name=HEAD_SERVER_KEY_NAME,
                    errno=None,
                )

            if poll_count % 10 == 0:  # Print every 30s
                if status == "success":
                    head = getattr(getattr(self, "_head_server_instance", None), "config", None)
                    where = f"port {head.port}" if head is not None else "its port"
                    print(
                        f"Another server already answers on the head server's {where} (another Gym run?); waiting "
                        "for this run's head server to bind it. Sleeping..."
                    )
                else:
                    print(f"Head server is not up yet (status `{status}`). Sleeping...")

            poll_count += 1
            sleep(3)

    def _own_head_server_started(self) -> bool:
        """Whether this process's head server has bound its port and started serving (uvicorn's `started`)."""
        head_server = getattr(self, "_head_server", None)
        return head_server is None or bool(getattr(head_server, "started", True))

    def wait_for_server_readiness(self, global_config_dict: DictConfig) -> None:
        """Mark the head ready only after every managed server and model endpoint is reachable."""
        self.wait_for_spinup()
        if self._startup is not None:
            self._startup.mark("wait_for_servers")
        self._start_memory_profiler()
        self.wait_for_model_endpoints(global_config_dict)
        if self._startup is not None:
            self._startup.mark("wait_for_model_endpoints")
        self._head_server_instance.mark_ready()
        self._servers_ready = True
        if self._startup is not None:
            self._startup.finish()

    def display_server_instance_info(self) -> None:
        if not self._server_instance_display_configs:
            print("No server instances to display.")
            return

        print(f"""
{"#" * 100}
#
# Server Instances
#
{"#" * 100}
""")

        for i, inst in enumerate(self._server_instance_display_configs, 1):
            print(f"[{i}] {inst.process_name} ({inst.server_type}/{inst.name})")
            pprint(inst.model_dump(mode="json", exclude={"start_time", "status", "uptime_seconds"}))
        print(f"{'#' * 100}\n")

    def poll(self) -> None:
        if not self._head_server_thread.is_alive():
            raise RuntimeError("Head server finished unexpectedly!")

        if self._h2_ping_sidecar is not None:
            self._h2_ping_sidecar.check()

        for process_name, process in self._processes.items():
            if process.poll() is not None:
                tail = getattr(self, "_output_tails", {}).get(process_name)
                # The tail already went to the terminal live; it is read here for the error and its errno.
                proc_out, proc_err = (None, tail.text().encode()) if tail is not None else process.communicate()
                print_str = f"Process `{process_name}` finished unexpectedly!"

                if isinstance(proc_out, bytes):
                    proc_out = proc_out.decode("utf-8")
                    print_str = f"""{print_str}
Process `{process_name}` stdout:
{proc_out}
"""
                if isinstance(proc_err, bytes):
                    proc_err = proc_err.decode("utf-8")
                    print_str = f"""{print_str}
Process `{process_name}` stderr:
{proc_err}"""

                if not getattr(self, "_servers_ready", True):
                    raise ServerStartFailedError(
                        f"server_start_failed: {print_str}",
                        server_name=process_name,
                        errno=_bind_errno(proc_err if isinstance(proc_err, str) else None),
                    )
                raise RuntimeError(print_str)

    def wait_for_dry_run_spinup(self) -> None:
        """Wait for every dry-run process to finish, and fail if any of them did.

        A dry run builds each server's venv and exits, so unlike poll() a finished process is the
        expected outcome here and only the exit code separates success from failure.
        The code has to be checked: uv creates the venv before installing into it, so a failed
        install still leaves an interpreter and an activate script behind.
        That venv then satisfies skip_venv_if_present on the next run, and the first symptom is an
        ImportError from a server long after the install that caused it.
        """
        sleep_interval = 3

        failures: List[Tuple[str, int]] = []
        remaining_processes = list(self._processes.items())
        while remaining_processes:
            for i in reversed(range(len(remaining_processes))):
                process_name, process = remaining_processes[i]
                returncode = process.poll()
                if returncode is not None:
                    if returncode != 0:
                        failures.append((process_name, returncode))
                    remaining_processes.pop(i)

            if remaining_processes:
                sleep(sleep_interval)

        if failures:
            raise RuntimeError(
                "Dry run failed to set up "
                + ("1 server" if len(failures) == 1 else f"{len(failures)} servers")
                + ". Each server's output is above, prefixed with its name:\n"
                + "\n".join(f"  `{name}` exited with {code}" for name, code in failures)
            )

    def wait_for_spinup(self) -> None:
        sleep_interval = 3
        poll_count = 0
        successful_servers = []
        total_servers = len(self._server_instance_display_configs)
        timeout_seconds = self._server_spinup_timeout_seconds
        seconds_used = getattr(self, "_spinup_seconds_used", 0.0)
        deadline = monotonic() + timeout_seconds - seconds_used if timeout_seconds > 0 else None

        # Until we spin up or error out.
        while True:
            self._check_startup_stop()
            self.poll()
            statuses = self.check_http_server_statuses(successful_servers, deadline=deadline)
            if self._startup is not None:
                for name, status in statuses:
                    if status == "success":
                        self._startup.server_ready(name)
            successful_servers.extend(s for s, status in statuses if status == "success")

            waiting = []
            for name, status in statuses:
                if status != "success":
                    waiting.append(name)

            if len(successful_servers) != total_servers:
                if deadline is not None and monotonic() >= deadline:
                    setup_note = (
                        f"Venv setup on other Ray nodes used {seconds_used:.1f}s of that limit.\n"
                        if seconds_used >= 0.1
                        else ""
                    )
                    raise ServerSpinupTimeoutError(
                        f"Timed out after {timeout_seconds:g}s waiting for Gym servers to become ready: "
                        f"{', '.join(waiting)}\n"
                        "This wait covers dependency installation and any local model download or loading "
                        "that a server does before it opens its port.\n"
                        f"{setup_note}"
                        f"Raise the limit with `++{SERVER_SPINUP_TIMEOUT_SECONDS_KEY_NAME}=<seconds>`, "
                        "or set it to 0 to wait without a limit."
                    )
                if poll_count % 10 == 0:  # Print every sleep_interval * poll_count = 3 * 10 = 30s
                    print(
                        f"""Checking for HTTP server statuses.
{len(successful_servers)} / {total_servers} servers ready. Waiting for servers to spin up: {waiting}"""
                    )
                poll_count += 1
            else:
                print(f"All {len(successful_servers)} / {total_servers} servers ready! Polling every 60s")
                self.display_server_instance_info()
                return

            if deadline is None:
                sleep(sleep_interval)
            else:
                sleep(max(0.0, min(sleep_interval, deadline - monotonic())))

    def shutdown(self, *, keep_telemetry: bool = False) -> bool:
        """Stop every server, end this process's telemetry unless `keep_telemetry` keeps it for a second start, and
        report whether all servers exited cleanly."""
        # First, so that a shutdown cut short while it waits for the servers leaves no file. The config holds API
        # keys, and nothing that reads the file starts from here on.
        if self._config_dict_file is not None:
            self._config_dict_file.unlink(missing_ok=True)
            self._config_dict_file = None

        memory_profiler = getattr(self, "_memory_profiler", None)
        if memory_profiler is not None:
            memory_profiler.stop()
            self._memory_profiler = None

        # Before the servers go, the gauge should read zero once the fleet is torn down.
        # The metric provider also needs an explicit flush or the last interval is lost.
        record_active_servers(0)
        if not keep_telemetry:
            shutdown_telemetry()

        deadline = monotonic() + self._server_shutdown_timeout_seconds
        already_exited = any(process.poll() is not None for process in self._processes.values())
        print("Sending interrupt signals to servers...")
        for process in self._processes.values():
            _signal_server_group(process, SIGINT)

        print("Waiting for processes to finish...")
        remaining = {}
        for name, process in self._processes.items():
            try:
                process.wait(timeout=max(0, deadline - monotonic()))
            except TimeoutExpired:
                remaining[name] = process
            else:
                # A shell can exit before a child that still owns its process group.
                if _server_group_exists(process):
                    remaining[name] = process
        while remaining and monotonic() < deadline:
            remaining = {name: process for name, process in remaining.items() if _server_group_exists(process)}
            if remaining:
                sleep(min(0.01, max(0, deadline - monotonic())))

        killed_process_names = list(remaining)
        # Escalate every group before waiting for any one child to be reaped.
        for process in remaining.values():
            _signal_server_group(process, SIGKILL)
        reap_deadline = monotonic() + _FORCE_KILL_REAP_TIMEOUT_SEC
        unreaped_process_names = []
        for name, process in remaining.items():
            try:
                process.wait(timeout=max(0, reap_deadline - monotonic()))
            except TimeoutExpired:
                unreaped_process_names.append(name)

        if killed_process_names:
            print(
                f"""Some processes ({", ".join(killed_process_names)}) didn't shutdown within the {self._server_shutdown_timeout_seconds:g}s timeout, killing instead. You may see messages like:
```bash
rpc_client.h:203: Failed to connect to GCS within 60 seconds. GCS may have been killed. It's either GCS is terminated by `ray stop` or is killed unexpectedly. If it is killed unexpectedly, see the log file gcs_server.out. https://docs.ray.io/en/master/ray-observability/user-guides/configure-logging.html#logging-directory-structure. The program will terminate.
```
"""
            )
        if unreaped_process_names:
            print(
                f"WARNING: processes ({', '.join(unreaped_process_names)}) did not exit "
                f"within {_FORCE_KILL_REAP_TIMEOUT_SEC}s after SIGKILL; "
                "they may remain as zombies until this process exits."
            )
        clean = (
            not already_exited
            and not killed_process_names
            and all(process.returncode in (0, -SIGINT) for process in self._processes.values())
        )
        self._processes = dict()

        # After the servers, so requests they were still finishing can drain through it. It gets its
        # own, longer grace period (`sidecar.shutdown_grace`).
        h2_ping_sidecar = getattr(self, "_h2_ping_sidecar", None)
        if h2_ping_sidecar is not None:
            print("Stopping h2-ping-sidecar...")
            h2_ping_sidecar.stop()
            self._h2_ping_sidecar = None

        # None before the head server starts and after an earlier shutdown.
        if self._head_server is not None:
            self._head_server.should_exit = True
            if self._use_current_environment:
                self._head_server_thread.join(timeout=self._server_shutdown_timeout_seconds)
                if self._head_server_thread.is_alive():
                    print("WARNING: the head server did not exit within its shutdown timeout.")
                    return False
            else:
                self._head_server_thread.join()

        self._head_server = None
        self._head_server_thread = None

        # Last, once no server is left to call: a call this process still makes until then carries the token.
        if self._run_token is not None:
            self._run_token.end()
            self._run_token = None

        print("NeMo Gym finished!")
        return clean

    def run_forever(self) -> None:
        if self._server_client.global_config_dict[DRY_RUN_KEY_NAME]:
            self.shutdown()
            return

        async def sleep():
            # Indefinitely
            while True:
                self.poll()
                await asyncio.sleep(60)

        try:
            asyncio.run(sleep())
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def wait_for_model_endpoints(self, global_config_dict: DictConfig) -> None:
        """Block until every model endpoint named in the config answers, then return.

        Reads the bound from `model_endpoint_readiness_timeout_seconds`, where 0 skips the check
        entirely. Raises `ConfigError` naming the endpoints that never answered and the config key
        each came from. It raises rather than exits because `ServerSupervisor` is imported and driven as a
        library, so the caller decides what an unreachable endpoint means; the CLI entrypoints turn
        it into an exit.
        `start()` shuts down the servers it already spawned before the error reaches the caller.
        """
        timeout_seconds = _model_endpoint_timeout_seconds(global_config_dict)
        unreachable = _wait_for_model_endpoints(_collect_model_endpoints(global_config_dict), timeout_seconds)
        if not unreachable:
            return

        listed = "\n".join(f"  - {url} (from `{key}`)" for key, url in unreachable)
        raise ConfigError(
            f"""{len(unreachable)} model endpoint(s) never answered within {timeout_seconds:.0f}s:
{listed}

Nothing accepted a connection there, or only a proxy or load balancer answered with 502, 503 or 504.
The server was never started, is still starting up, or the URL in your config does not match where
it is listening.
  - Check the config key named beside each URL. Verify with `curl -i <base_url>/models` for a
    `/v1` endpoint, or `curl -i <base_url>` otherwise.
  - Any other response, including 401 or 404, means something is listening.
  - Raise `{MODEL_ENDPOINT_READINESS_TIMEOUT_KEY_NAME}` to wait longer, or set it to 0 to skip this check."""
        )

    def check_http_server_statuses(
        self, successful_servers: List[str], *, deadline: Optional[float] = None
    ) -> List[Tuple[str, ServerStatus]]:
        """Probe every server not yet ready.

        With a `deadline` from `monotonic()`, each probe is capped at the time left before it.
        Servers still unprobed once it passes are reported as `timeout` without a request.
        """
        statuses = []
        for server_instance_display_config in self._server_instance_display_configs:
            name = server_instance_display_config.config_path

            # No need to re-poll successfully spun up servers.
            if name in successful_servers:
                continue

            probe_timeout_seconds = _SERVER_PROBE_TIMEOUT_SEC
            if deadline is not None:
                remaining_seconds = deadline - monotonic()
                if remaining_seconds <= 0:
                    statuses.append((name, "timeout"))
                    continue
                probe_timeout_seconds = min(probe_timeout_seconds, remaining_seconds)

            status = self._server_client.poll_for_status(name, timeout_seconds=probe_timeout_seconds)
            statuses.append((name, status))

        return statuses

    def _start_memory_profiler(self) -> None:
        memory_config = getattr(self, "_memory_profiling_config", None)
        if memory_config is None or not memory_config.enabled:
            return
        if not process_tree_memory_supported():
            print("Memory profiling requires Linux procfs and is disabled on this host.")
            return
        if not getattr(self, "_telemetry_metrics_enabled", False):
            print("Memory profiling is enabled but telemetry metrics are disabled.")
            return
        telemetry = get_telemetry()
        if telemetry is None or not telemetry.is_exporting:
            print(
                "Memory profiling is enabled but telemetry is not exporting. "
                "Install nemo-gym[telemetry] and enable telemetry metrics."
            )
            return
        targets = [
            ServerMemoryTarget(
                name=instance.process_name,
                server_type=instance.server_type,
                pid=instance.pid,
            )
            for instance in self._server_instance_display_configs
        ]
        self._memory_profiler = MemoryProfiler(
            targets,
            interval_seconds=memory_config.interval_seconds,
        )
        self._memory_profiler.start()
