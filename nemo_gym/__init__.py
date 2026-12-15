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
import logging
import os
import sys
from os import environ
from pathlib import Path
from typing import Callable, List, Optional, Union


logger = logging.getLogger(__name__)

# Old import paths of code moved by the package reorganization keep working; see nemo_gym/_moved_paths.py.
from nemo_gym._moved_paths import install_moved_module_finder, moved_names_getattr  # noqa: E402


install_moved_module_finder()

# /path/to/dir/Gym (PARENT_DIR)
# |- cache (CACHE_DIR)
# |- results (RESULTS_DIR)
# |- nemo_gym (ROOT_DIR)
# |- responses_api_models
# |- responses_api_agents
# ...
ROOT_DIR = Path(__file__).absolute().parent
PARENT_DIR = ROOT_DIR.parent

# Editable install: PARENT_DIR is the repo root (has pyproject.toml)
# Wheel install: PARENT_DIR is site-packages/ so use cwd instead
_is_editable_install = (PARENT_DIR / "pyproject.toml").exists()
WORKING_DIR = PARENT_DIR if _is_editable_install else Path.cwd()

CACHE_DIR = WORKING_DIR / "cache"
RESULTS_DIR = WORKING_DIR / "results"


# Extra component/artifact search roots, `os.pathsep`-separated. The single source of extra roots — the
# CLI's `--search-dir` is folded into this var (see nemo_gym.cli.main), so flag and env var are one channel.
# Read at call time so it reflects the current environment (incl. spawned server subprocesses).
NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME = "NEMO_GYM_EXTRA_ROOTS"


def _extra_roots() -> List[Path]:
    return [Path(d) for d in os.environ.get(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, "").split(os.pathsep) if d]


def component_search_roots(*, sys_path: List[Path] | None = None) -> List[Path]:
    """Ordered, de-duplicated roots to look for a Gym component/artifact under: the ``NEMO_GYM_EXTRA_ROOTS``
    roots first, then cwd and the install root (``PARENT_DIR``, the built-ins) last.

    Earlier roots win on a name collision, so user components shadow built-ins. De-duplicated by resolved
    path, since cwd/install root coincide in an editable checkout. The single source of truth for where Gym
    looks for components — used by path resolution (:func:`_resolve_under_cwd_or_install`), module imports
    (:func:`_augment_sys_path`) and the ``gym list``/``gym search`` discovery functions.

    ``sys_path`` weaves existing import paths in after the extra roots. Editable installs move cwd and the
    install root to the end. Non-editable installs preserve existing entry order and append cwd and the
    install root only when missing: moving a shared install root behind cwd would shadow dependencies,
    while demoting an explicit server path could break sibling imports. File lookup (no ``sys_path``)
    remains extra roots, cwd, then the install root in either mode. An editable checkout already
    on ``sys_path`` keeps its position when another Gym installation is present, so initializing
    the checkout does not switch its component imports to that installation. Explicit extra roots do
    not count as another installation. Neither does cwd, which initialization itself adds as a fallback.
    """
    extra_roots = _extra_roots()
    if _is_editable_install:
        # Keep cwd overrides for a single checkout without demoting it behind another Gym copy.
        existing = list(sys_path or [])
        trailing_resolved = {Path.cwd().resolve(), PARENT_DIR.resolve()}
        # Explicit roots and cwd may have been added by a previous augmentation. They must not
        # turn that fallback ordering into a second-installation override on the next call.
        explicit_resolved = {root.resolve() for root in extra_roots}
        # An earlier checkout must stay ahead of a second Gym installation on sys.path.
        # Otherwise importing this checkout's nemo_gym switches its components to that install.
        if any(
            entry.resolve() not in explicit_resolved | trailing_resolved
            and (entry / "nemo_gym" / "__init__.py").is_file()
            for entry in existing
        ):
            trailing_resolved.discard(PARENT_DIR.resolve())
        middle = [entry for entry in existing if entry.resolve() not in trailing_resolved]
    else:
        # Wheels and --target installs share their root with dependencies. Preserve their position,
        # including server directories explicitly placed ahead of them via PYTHONPATH.
        middle = list(sys_path or [])
    candidates = [*extra_roots, *middle, Path.cwd(), PARENT_DIR]
    roots: List[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(root)
    return roots


def _resolve_under_cwd_or_install(
    rel_path: Union[str, Path], *, validator: Optional[Callable[[Path], bool]] = None
) -> Path:
    """Resolve a possibly-relative path for *reading* a built-in or user-supplied file against the ordered
    :func:`component_search_roots`.

    Existing absolute paths are returned unchanged. Deprecated catalog paths fall back to their replacement only
    when the requested path is absent. A relative path is returned rooted at the first root where it
    exists (earliest-wins: extra roots > cwd > install root), so a repo-relative path like
    ``benchmarks/<name>/config.yaml`` or ``resources_servers/<env>/data/example.jsonl`` resolves by name
    from any cwd or plugin root. ``validator`` overrides the default ``Path.exists`` check — pass it when a
    candidate is valid only if specific markers are present (e.g. a server dir must ship
    ``pyproject.toml`` and ``uv.lock``). If nothing matches, the path under the highest-priority
    root is returned so error messages point at the user's own location.

    Use this for read paths only — never for write targets (e.g. metrics written next to a dataset), which
    must stay relative to the user's writable cwd rather than the install root.
    """
    p = Path(rel_path)
    is_valid = validator if validator is not None else Path.exists
    roots = [Path()] if p.is_absolute() else component_search_roots()
    for root in roots:
        candidate = root / p
        if is_valid(candidate):
            return candidate
    # A rename must not override an explicit file in any component search root.
    from nemo_gym.config.catalog_aliases import catalog_path_alias, warn_catalog_path_alias

    if (replacement := catalog_path_alias(p)) is not None:
        for root in roots:
            candidate = root / replacement
            if is_valid(candidate):
                warn_catalog_path_alias(p, replacement)
                return candidate
    return roots[0] / p


def _augment_sys_path() -> None:
    """Put the artifact roots on ``sys.path`` so plugin modules (e.g. a benchmark's ``prepare.py``) import.

    Extra roots go to the front. Editable installs move cwd/``PARENT_DIR`` (the built-ins) to the end;
    non-editable installs preserve existing import order and append those roots only when missing.
    A checkout already on the path stays in place when another Gym installation is present.
    Use explicit extra roots (or ``--search-dir``) to override both files and modules of an installed
    built-in, since cwd-first file lookup does not necessarily match non-editable import precedence.
    Idempotent; reads ``NEMO_GYM_EXTRA_ROOTS`` at call time, so it can be re-run after ``--search-dir`` folds
    roots into the env (see nemo_gym.cli.main).
    """
    new_path = [str(root) for root in component_search_roots(sys_path=(Path(path) for path in sys.path))]
    logger.debug(f"Replacing sys.path {sys.path} with {new_path}")
    sys.path[:] = new_path


_augment_sys_path()


# TODO: Maybe eventually we want an override for OMP_NUM_THREADS ?

# Turn off HF tokenizers paralellism
environ["TOKENIZERS_PARALLELISM"] = "false"

# Huggingface related caching directory overrides to local folders.
# Only override if not already set by the user.
if "HF_DATASETS_CACHE" not in environ:
    environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "huggingface")
if "HF_HOME" not in environ:
    environ["HF_HOME"] = str(CACHE_DIR / "huggingface")


OLD_PRINT = print


def print_always_flushes(*args, **kwargs) -> None:
    kwargs["flush"] = True
    OLD_PRINT(*args, **kwargs)


__builtins__["print"] = print_always_flushes


from nemo_gym.package_info import (
    __contact_emails__,
    __contact_names__,
    __description__,
    __download_url__,
    __homepage__,
    __keywords__,
    __license__,
    __package_name__,
    __repository_url__,
    __shortversion__,
    __version__,
)


# Public API surface for downstream environment, agent, and model authors.
#
# Symbols are resolved lazily via PEP 562.
# Importing ``nemo_gym`` does not eagerly pull in FastAPI, pydantic, OpenAI, or the server stack.
# Keep this surface focused on common extension points and boundary types.
# Specialized implementation types remain available from their defining modules.
#
# Maps each public name to its defining submodule. Existing deep import paths continue to work.
_LAZY_EXPORTS: dict[str, str] = {
    # Resources server extension points and contracts
    "BaseResourcesServerConfig": "server_runtime.base_resources_server",
    "SimpleResourcesServer": "server_runtime.base_resources_server",
    "BaseRunRequest": "server_runtime.base_resources_server",
    "BaseVerifyRequest": "server_runtime.base_resources_server",
    "BaseVerifyResponse": "server_runtime.base_resources_server",
    "BaseMultiRewardVerifyResponse": "server_runtime.base_resources_server",
    "BaseSeedSessionRequest": "server_runtime.base_resources_server",
    "BaseSeedSessionResponse": "server_runtime.base_resources_server",
    "ReverifyMode": "server_runtime.base_resources_server",
    # Agent and model extension points
    "BaseResponsesAPIAgentConfig": "agents.base_responses_api_agent",
    "SimpleResponsesAPIAgent": "agents.base_responses_api_agent",
    "BaseResponsesAPIModelConfig": "models.base_responses_api_model",
    "SimpleResponsesAPIModel": "models.base_responses_api_model",
    # Common server-client utilities
    "ServerClient": "client.server_client",
    "raise_for_status": "client.http_client",
    "get_response_json": "client.http_client",
    "SESSION_ID_KEY": "client.server_client",
    # Author-facing config and metrics types
    "BaseServerConfig": "config.config_types",
    "BaseRunServerInstanceConfig": "config.config_types",
    "Domain": "config.config_types",
    "AggregateMetrics": "config.config_types",
    "AggregateMetricsRequest": "config.config_types",
    "ModelServerRef": "config.config_types",
    # High-level OpenAI-compatible client and API boundary types
    "NeMoGymAsyncOpenAI": "client.openai_client",
    "NeMoGymResponse": "core.responses_api_types",
    "NeMoGymResponseCreateParamsNonStreaming": "core.responses_api_types",
    "NeMoGymChatCompletion": "core.responses_api_types",
    "NeMoGymChatCompletionCreateParamsNonStreaming": "core.responses_api_types",
}

# Eagerly-defined names (path constants + package metadata) that live directly in this module.
_EAGER_PUBLIC: tuple[str, ...] = (
    "ROOT_DIR",
    "PARENT_DIR",
    "WORKING_DIR",
    "CACHE_DIR",
    "RESULTS_DIR",
    "__version__",
    "__package_name__",
)

__all__ = sorted({*_EAGER_PUBLIC, *_LAZY_EXPORTS})


_moved_names = moved_names_getattr(__name__)


def __getattr__(name: str):
    # PEP 562 calls module-level __getattr__ only for names that are absent from the module globals.
    # Eager symbols and resolved lazy symbols never reach this function.
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        # A module that moved out of the package, such as `nemo_gym.config.global_config`, resolves with a warning.
        return _moved_names(name)

    import importlib

    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    # Cache on the package so subsequent lookups skip __getattr__ entirely.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})
