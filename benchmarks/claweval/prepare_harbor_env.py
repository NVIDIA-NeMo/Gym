# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write ClawEval task packages as Harbor task folders for Gym's ``harbor`` environment server.

Each task package folder holds ``task.yaml`` (prompt, ``sandbox_files``, ``sandbox_grader_files``,
``local_grader_files``, per-task agent budget, and snapshot commands), ``grader.py``, fixtures, and
verifier references. This script writes selected packages into ``environments/harbor/claweval_train/``
with:

- a single ``solve`` step declaring ``/workspace`` (excluding ``./.claw_tools`` and ``./fixtures``) as
  its step artifact so ``separate_verifier_for_artifacts: true`` runs every verifier in a fresh sandbox
  (and judged tasks additionally pin ``environment_mode = "separate"`` in ``task.toml`` so credentials
  never enter an agent sandbox even without the overlay);
- the task-local ``claweval-media`` Streamable HTTP MCP server staged under ``workdir/.claw_tools/``
  and launched by ``workdir/setup.sh`` with the 1 GiB media byte budget;
- per-family or default prebuilt image assignment (``--image-map`` or ``--docker-image``);
- trusted verifier fixture staging (``--verifier-fixtures judged|all|none``) for verifiers that inspect
  original fixtures in a separate verifier sandbox;
- per-task ``judge_mode`` (``zero`` / ``none``) from optional JSONL row manifests (``--rows-jsonl``),
  withholding judge credentials from judge-free tasks and preserving the exact manifest order in
  ``task_order.json`` (applied to materialized Harbor JSONL via ``--reorder-rows``); and
- content-based SHA-256 package digests (mtime-independent) and independent file copies (no hard links).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml


GYM_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
ENTRY_NAME = "claweval_train"
ENTRIES_DIR = GYM_ROOT / "environments" / "harbor"
ENTRY_DIR = ENTRIES_DIR / ENTRY_NAME
TASK_DATA_FILE = "task_data.json"
PREPARED_RECORD = ".prepared.json"
TASK_ORDER_FILE = "task_order.json"
ENTRY_FILES = ("README.md", "dataset.toml", "task_data.py")
ENTRY_SUFFIXES = (".yaml",)

TASKS_ROOT_ENV_VAR = "CLAWEVAL_TASKS_ROOT"
SOURCE_ENV_VAR = "CLAWEVAL_SOURCE"

CLAW_EVAL_PACKAGE = Path("src") / "claw_eval"
MEDIA_SERVER_FILES = ("mcp_server.py", "mcp_http.py", "start_media_http.py")
VERIFIER_FILES = ("judge_claweval.py", "judge_transport.py")
DEFAULT_AGENT_BUDGET = {"timeout_seconds": 600, "max_turns": 30}
CLAW_MEDIA_OUTPUT_BYTES = 1024 * 1024 * 1024  # 1 GiB
MIN_VERIFIER_TIMEOUT_SEC = 1800
TASK_JUDGE_MODES = ("none", "zero")
VERIFIER_FIXTURE_MODES = ("judged", "all", "none")
NETWORK_MODES = ("public", "no-network")
TRUSTED_FIXTURES_DIRNAME = "_trusted_fixtures"

RUN_JUDGE_ENV = (
    'CLAW_EVAL_JUDGE_API_KEY = "${CLAW_EVAL_JUDGE_API_KEY}"',
    'CLAW_EVAL_JUDGE_BASE_URL = "${CLAW_EVAL_JUDGE_BASE_URL}"',
    'CLAW_EVAL_JUDGE_MODEL = "${CLAW_EVAL_JUDGE_MODEL}"',
    'CLAW_EVAL_JUDGE_MODE = "${CLAW_EVAL_JUDGE_MODE:-}"',
)

DOCKERFILE = """\
FROM mcr.microsoft.com/playwright/python:v1.55.0-noble

RUN apt-get update \\
    && apt-get install -y --no-install-recommends \\
        ffmpeg fonts-noto-cjk git poppler-utils ripgrep unzip \\
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \\
        "cairosvg>=2.7,<3" "httpx>=0.27,<1" "matplotlib>=3.9,<4" "numpy<3" \\
        "openai>=1.60,<3" "opencv-python-headless==4.13.*" \\
        "pandas>=2.2,<3" "pdfplumber>=0.11,<1" "pillow>=10,<13" \\
        "playwright==1.55.0" "pydantic>=2.10,<3" \\
        "pymupdf>=1.25,<2" "pypdf>=4,<7" "pyyaml>=6,<7" "scipy>=1.13,<2"

WORKDIR /workspace
RUN mkdir -p /workspace/fixtures /workspace/output /workspace/work
"""

TEST_SCRIPT = """\
#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier /logs/artifacts
python3 /tests/judge_claweval.py
"""

AGENTS_MD = """\
# ClawEval media tools

The task fixtures are under `/workspace/fixtures`. Use `claw_ReadMedia` to inspect images, PDF documents, or bounded
video clips; it returns chronological image frames or rendered PDF pages to the model. One call returns at most 64
media frames. Use `claw_BrowserScreenshot` to inspect generated webpages or animations. You may also use ffmpeg,
Python PDF/plotting libraries, and the harness's file tools.
"""

SOLVE_SH = (
    "#!/bin/bash\n# ClawEval packages carry a reference answer or verifier contract, not a replayable solution.\n"
)

_LOCAL_IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
_REGISTRY_LABEL = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?"
_REGISTRY_HOST = (
    rf"(?:(?:{_REGISTRY_LABEL}(?:\.{_REGISTRY_LABEL})+)"
    rf"|localhost"
    rf"|{_REGISTRY_LABEL}(?=:))"
    r"(?::(?P<port>[1-9][0-9]{0,4}))?"
)
_REPO_SEGMENT = r"[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*"
_REGISTRY_IMAGE_REF_RE = re.compile(
    rf"{_REGISTRY_HOST}/{_REPO_SEGMENT}(?:/{_REPO_SEGMENT})*(?::[a-zA-Z0-9_][a-zA-Z0-9._-]{{0,127}})?(?:@sha256:[0-9a-f]{{64}})?"
)


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_relative_path(relative: str, *, field_name: str, task_dir: Path) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or "\\" in relative:
        raise ValueError(f"{task_dir}: {field_name} path must stay inside the package: {relative!r}")
    return path


def _copy_file(source: Path, destination: Path) -> None:
    """Copy one file independently (never hard-link, so staging cannot share inodes with frozen packages)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _is_valid_image_ref(image: str) -> bool:
    if _LOCAL_IMAGE_ID_RE.fullmatch(image):
        return True
    match = _REGISTRY_IMAGE_REF_RE.fullmatch(image)
    if match is None:
        return False
    port = match.group("port")
    return port is None or int(port) <= 65535


def package_digest(task_dir: Path, definition: Mapping[str, Any]) -> str:
    """Content-only SHA-256 over ``task.yaml``, ``grader.py``, ``sandbox_grader_files``, and ``local_grader_files``.

    Hashes file bytes rather than mtimes so digests are reproducible across cluster caches and filesystems.
    """
    resolved_root = task_dir.resolve(strict=True)
    relatives: list[str] = ["task.yaml", "grader.py"]
    for key in ("sandbox_grader_files", "local_grader_files"):
        for relative in definition.get(key) or []:
            _validate_relative_path(relative, field_name=key, task_dir=task_dir)
            relatives.append(relative)
    digest = hashlib.sha256()
    seen: set[str] = set()
    for relative in sorted(relatives):
        if relative in seen:
            continue
        seen.add(relative)
        path = (resolved_root / relative).resolve(strict=True)
        if not path.is_relative_to(resolved_root) or not path.is_file():
            raise ValueError(f"{task_dir}: grader file escapes package or is missing: {relative!r}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_digest_file(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def stat_package_digest(task_dir: Path, definition: Mapping[str, Any]) -> str:
    """Compatibility digest (content for grader scripts, stat size+mtime for ``local_grader_files``),
    used only to verify pre-existing row manifests."""
    resolved_root = task_dir.resolve(strict=True)
    paths: list[Path] = [resolved_root / "task.yaml", resolved_root / "grader.py"]
    for relative in definition.get("sandbox_grader_files") or []:
        _validate_relative_path(relative, field_name="sandbox_grader_files", task_dir=task_dir)
        paths.append(resolved_root / relative)
    digest = hashlib.sha256()
    for path in sorted({p.resolve(strict=True) for p in paths}):
        if not path.is_relative_to(resolved_root) or not stat.S_ISREG(path.stat().st_mode):
            raise ValueError(f"{task_dir}: grader file escapes package or is not a regular file: {path}")
        digest.update(str(path.relative_to(resolved_root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(_digest_file(path).encode("ascii"))
        digest.update(b"\0")
    for relative in sorted(definition.get("local_grader_files") or []):
        _validate_relative_path(relative, field_name="local_grader_files", task_dir=task_dir)
        resolved = (resolved_root / relative).resolve(strict=True)
        if not resolved.is_relative_to(resolved_root) or not stat.S_ISREG(resolved.stat().st_mode):
            raise ValueError(f"{task_dir}: local grader file escapes package or is not a regular file: {relative!r}")
        stat_info = resolved.stat()
        digest.update(f"{relative}\0{stat_info.st_size}\0{stat_info.st_mtime_ns}\0".encode("utf-8"))
    return digest.hexdigest()


def verifier_judge_env(judge_mode: str | None) -> tuple[str, ...]:
    """The ``[steps.verifier.env]`` lines of a task: the run's judge settings, or the task's own mode alone.

    A task's own mode (``none`` or ``zero``) is written literally and withholds judge credentials from the task.
    """
    if judge_mode is None:
        return RUN_JUDGE_ENV
    if judge_mode not in TASK_JUDGE_MODES:
        raise ValueError(f"A task's judge mode must be one of {TASK_JUDGE_MODES}, not {judge_mode!r}")
    return (f"CLAW_EVAL_JUDGE_MODE = {json.dumps(judge_mode)}",)


def load_image_map(path: Path) -> dict[str, str]:
    """Load a family-to-image JSON mapping (plain ``{family: image}`` or ``{"images": {...}}``)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: image map must be a JSON object")
    raw = data.get("images") if isinstance(data.get("images"), dict) else data
    mapping: dict[str, str] = {}
    for family, image in raw.items():
        if not isinstance(family, str) or not isinstance(image, str) or not _is_valid_image_ref(image):
            raise ValueError(f"{path}: invalid image mapping entry {family!r}: {image!r}")
        mapping[family] = image
    return mapping


def discover_packages(
    *,
    tasks_root: Path | None = None,
    variant_roots: Mapping[str, Path] | None = None,
) -> dict[tuple[str, str], Path]:
    """Discover ClawEval task packages indexed by ``(task_variant, task_id)``.

    Under ``tasks_root``, accepts either a flat layout (``<root>/<task_id>/task.yaml``, assigned variant
    ``tasks_root.name``) or a two-level variant layout (``<root>/<variant>/<task_id>/task.yaml``).
    ``variant_roots`` maps explicit variant names to directories holding ``<task_id>/task.yaml``.
    """
    found: dict[tuple[str, str], Path] = {}

    def _register(variant: str, task_dir: Path) -> None:
        task_id = task_dir.name
        key = (variant, task_id)
        if key in found and found[key].resolve() != task_dir.resolve():
            raise ValueError(f"Duplicate package for {variant}/{task_id}: {found[key]} vs {task_dir}")
        found[key] = task_dir.resolve(strict=True)

    if tasks_root is not None:
        root = tasks_root.resolve(strict=True)
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if (child / "task.yaml").is_file():
                _register(root.name, child)
            else:
                for grandchild in sorted(child.iterdir()):
                    if grandchild.is_dir() and (grandchild / "task.yaml").is_file():
                        _register(child.name, grandchild)

    for variant, root in (variant_roots or {}).items():
        resolved = root.resolve(strict=True)
        for child in sorted(resolved.iterdir()):
            if child.is_dir() and (child / "task.yaml").is_file():
                _register(variant, child)

    if not found:
        raise ValueError("No ClawEval task packages (task.yaml) found under the configured task roots")
    return found


def read_package(task_dir: Path, *, task_variant: str) -> dict[str, Any]:
    """Validate and parse one ClawEval task package folder."""
    task_yaml = task_dir / "task.yaml"
    if not task_yaml.is_file():
        raise ValueError(f"{task_dir}: missing task.yaml")
    definition = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    if not isinstance(definition, dict):
        raise ValueError(f"{task_yaml}: must be a YAML mapping")
    task_id = definition.get("task_id")
    if not isinstance(task_id, str) or not task_id or task_id != task_dir.name:
        raise ValueError(f"{task_yaml}: task_id must match folder name {task_dir.name!r}, got {task_id!r}")
    prompt = (definition.get("prompt") or {}).get("text")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{task_yaml}: prompt.text is missing")
    resolved_root = task_dir.resolve(strict=True)
    grader_path = (resolved_root / "grader.py").resolve(strict=True)
    if not grader_path.is_relative_to(resolved_root) or not stat.S_ISREG(grader_path.stat().st_mode):
        raise ValueError(f"{task_dir}: grader.py escapes package or is not a regular file")
    for key in ("sandbox_files", "sandbox_grader_files", "local_grader_files"):
        for relative in definition.get(key) or []:
            _validate_relative_path(relative, field_name=key, task_dir=task_dir)
            resolved = (resolved_root / relative).resolve(strict=True)
            if not resolved.is_relative_to(resolved_root) or not stat.S_ISREG(resolved.stat().st_mode):
                raise ValueError(f"{task_dir}: {key} entry escapes package or is not a regular file: {relative!r}")
    environment = definition.setdefault("environment", {})
    for key, default in DEFAULT_AGENT_BUDGET.items():
        value = environment.setdefault(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{task_yaml}: environment.{key} must be a positive integer, got {value!r}")
    family = str(definition.get("category") or "unknown")
    return {
        "task_id": task_id,
        "task_variant": task_variant,
        "family": family,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "task_package_sha256": package_digest(task_dir, definition),
        "stat_task_package_sha256": stat_package_digest(task_dir, definition),
        "task_dir": task_dir,
        "definition": definition,
    }


def _extract_row_prompt(row: Mapping[str, Any]) -> str | None:
    params = row.get("responses_create_params")
    if not isinstance(params, Mapping):
        return None
    inputs = params.get("input")
    if isinstance(inputs, str):
        return inputs
    if isinstance(inputs, list) and inputs:
        first = inputs[0]
        if isinstance(first, Mapping) and isinstance(first.get("content"), str):
            return first["content"]
    return None


def _select_from_rows(
    packages: Mapping[tuple[str, str], Path],
    rows_paths: Sequence[Path],
    *,
    verify_package_digest: bool = True,
    allow_duplicate_rows: bool = False,
) -> list[dict[str, Any]]:
    """Select and strictly validate task packages listed by one or more JSONL row manifests.

    Preserves the exact row ordering across ``rows_paths``. Requires an exact ``(task_variant, task_id)`` match
    whenever ``task_variant`` is present, requires ``family`` to match the package's ``category``, verifies
    ``prompt_sha256``, and verifies ``task_package_sha256`` (accepting either the content-only digest or
    the stat-based digest when ``verify_package_digest=True``). When ``allow_duplicate_rows=True``, repeated
    rows for the same ``task_id`` are permitted provided their validated metadata matches the first occurrence.
    """
    by_task_id: dict[str, list[tuple[str, Path]]] = {}
    for (variant, task_id), path in packages.items():
        by_task_id.setdefault(task_id, []).append((variant, path))

    selected: list[dict[str, Any]] = []
    seen_signatures: dict[str, tuple[Any, ...]] = {}
    package_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for rows_path in rows_paths:
        for line_no, raw in enumerate(rows_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            metadata = row.get("verifier_metadata")
            if not isinstance(metadata, Mapping):
                raise ValueError(f"{rows_path}:{line_no}: missing verifier_metadata")
            task_id = metadata.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"{rows_path}:{line_no}: missing verifier_metadata.task_id")
            if task_id in seen_signatures and not allow_duplicate_rows:
                raise ValueError(f"Duplicate task_id {task_id!r} across row manifests")

            variant = metadata.get("task_variant")
            if isinstance(variant, str) and variant:
                if (variant, task_id) not in packages:
                    raise KeyError(
                        f"{rows_path}:{line_no}: requested package {variant}/{task_id} not found in configured roots"
                    )
                resolved_variant = variant
                task_dir = packages[(variant, task_id)]
            else:
                matches = by_task_id.get(task_id) or []
                if len(matches) != 1:
                    raise KeyError(
                        f"{rows_path}:{line_no}: cannot uniquely resolve package for {task_id!r} "
                        f"(found {len(matches)} candidates); specify verifier_metadata.task_variant"
                    )
                resolved_variant, task_dir = matches[0]

            cache_key = (resolved_variant, task_id)
            cached = package_cache.get(cache_key)
            if cached is None:
                cached = read_package(task_dir, task_variant=resolved_variant)
                package_cache[cache_key] = cached
            pkg = dict(cached)
            row_family = metadata.get("family")
            if isinstance(row_family, str) and row_family and row_family != pkg["family"]:
                raise ValueError(
                    f"{rows_path}:{line_no} ({task_id}): row family {row_family!r} disagrees with package category "
                    f"{pkg['family']!r}"
                )

            row_prompt = _extract_row_prompt(row)
            if row_prompt is not None:
                expected_sha = metadata.get("prompt_sha256")
                actual_sha = hashlib.sha256(row_prompt.encode("utf-8")).hexdigest()
                if expected_sha is not None and actual_sha != expected_sha:
                    raise ValueError(f"{rows_path}:{line_no} ({task_id}): row prompt_sha256 mismatch")
                pkg["prompt"] = row_prompt
                pkg["prompt_sha256"] = actual_sha
            elif metadata.get("prompt_sha256") and metadata["prompt_sha256"] != pkg["prompt_sha256"]:
                raise ValueError(f"{rows_path}:{line_no} ({task_id}): package prompt_sha256 differs from row")

            row_pkg_sha = metadata.get("task_package_sha256")
            if verify_package_digest and isinstance(row_pkg_sha, str) and row_pkg_sha:
                if row_pkg_sha not in {pkg["task_package_sha256"], pkg["stat_task_package_sha256"]}:
                    raise ValueError(
                        f"{rows_path}:{line_no} ({task_id}): task_package_sha256 {row_pkg_sha!r} matches neither "
                        f"content digest {pkg['task_package_sha256']!r} nor stat digest "
                        f"{pkg['stat_task_package_sha256']!r}; pass --skip-package-digest-check only when "
                        "re-staging packages whose local_grader_files mtimes changed across filesystems"
                    )

            judge_mode = metadata.get("judge_mode")
            if judge_mode is not None and judge_mode not in TASK_JUDGE_MODES:
                raise ValueError(f"{rows_path}:{line_no} ({task_id}): invalid judge_mode {judge_mode!r}")
            pkg["judge_mode"] = judge_mode
            signature = (resolved_variant, pkg["family"], pkg["prompt_sha256"], judge_mode, pkg["task_package_sha256"])
            if task_id in seen_signatures and seen_signatures[task_id] != signature:
                raise ValueError(
                    f"{rows_path}:{line_no} ({task_id}): duplicate row conflicts with earlier metadata for the same task_id"
                )
            seen_signatures[task_id] = signature
            selected.append(pkg)
    return selected


def _resolve_image(family: str, *, default_image: str | None, image_map: Mapping[str, str] | None) -> str | None:
    if image_map and family in image_map:
        return image_map[family]
    if default_image is not None:
        if not _is_valid_image_ref(default_image):
            raise ValueError(f"Invalid --docker-image reference: {default_image!r}")
        return default_image
    if image_map:
        raise KeyError(
            f"Family {family!r} is not in --image-map (available: {sorted(image_map)}) and no --docker-image fallback was set"
        )
    return None


def stage_harbor_task(
    pkg: Mapping[str, Any],
    destination: Path,
    *,
    claw_eval_source: Path,
    environment_image: str | None = None,
    verifier_fixtures: Literal["judged", "all", "none"] = "judged",
    network_mode: Literal["public", "no-network"] = "public",
) -> Path:
    """Write one validated ClawEval package as a Harbor task folder at ``destination``."""
    if destination.exists():
        raise FileExistsError(destination)
    if verifier_fixtures not in VERIFIER_FIXTURE_MODES:
        raise ValueError(f"verifier_fixtures must be one of {VERIFIER_FIXTURE_MODES}, got {verifier_fixtures!r}")
    if network_mode not in NETWORK_MODES:
        raise ValueError(f"network_mode must be one of {NETWORK_MODES}, got {network_mode!r}")
    if environment_image is not None and not _is_valid_image_ref(environment_image):
        raise ValueError(f"Invalid environment image reference: {environment_image!r}")

    claw_eval_pkg = claw_eval_source.resolve(strict=True) / CLAW_EVAL_PACKAGE
    if not claw_eval_pkg.is_dir():
        raise FileNotFoundError(f"ClawEval source checkout must contain {CLAW_EVAL_PACKAGE}: {claw_eval_source}")

    source_dir: Path = pkg["task_dir"]
    definition = yaml.safe_load(yaml.safe_dump(pkg["definition"], sort_keys=False))
    definition["prompt"]["text"] = pkg["prompt"]
    environment = definition.setdefault("environment", {})
    timeout_sec = int(environment["timeout_seconds"])
    verifier_timeout = max(
        MIN_VERIFIER_TIMEOUT_SEC,
        int(environment.get("env_snapshot_timeout", 600)) + 600,
    )
    judge_mode: str | None = pkg.get("judge_mode")
    judge_env = verifier_judge_env(judge_mode)

    environment_dir = destination / "environment"
    step_dir = destination / "steps" / "solve"
    workdir = step_dir / "workdir"
    tests = step_dir / "tests"
    solution = step_dir / "solution"
    for directory in (environment_dir, workdir, tests, solution):
        directory.mkdir(parents=True, exist_ok=False)

    env_lines = [
        "[environment]",
        "cpus = 4",
        "memory_mb = 16384",
        "storage_mb = 32768",
        'workdir = "/workspace"',
        f'network_mode = "{network_mode}"',
    ]
    if environment_image is not None:
        env_lines.append(f"docker_image = {json.dumps(environment_image)}")
    elif judge_mode is None:
        raise ValueError(
            f"{pkg['task_id']}: judged ClawEval tasks require a prebuilt image (--docker-image or --image-map) "
            "because Harbor separate-verifier steps do not build step-local Dockerfiles"
        )
    else:
        (environment_dir / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")

    # Forward web_real tool declarations (converted from input_schema to MCP inputSchema, intersected with
    # tool_endpoints) when the task uses live web search.
    needs_web_real = any(
        isinstance(svc, Mapping) and svc.get("name") == "web_real" for svc in definition.get("services") or []
    )
    env_env_lines = [
        f'CLAW_MEDIA_MAX_OUTPUT_BYTES = "{CLAW_MEDIA_OUTPUT_BYTES}"',
    ]
    if needs_web_real:
        allowed_web = {"web_search", "web_fetch"}
        declared_endpoints = {
            entry["tool_name"]
            for entry in definition.get("tool_endpoints") or []
            if isinstance(entry, Mapping) and isinstance(entry.get("tool_name"), str)
        }
        web_real_tools = [
            {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "inputSchema": spec.get("input_schema", spec.get("inputSchema", {})),
            }
            for spec in definition.get("tools") or []
            if isinstance(spec, Mapping)
            and spec.get("name") in (allowed_web & declared_endpoints if declared_endpoints else allowed_web)
        ]
        if not web_real_tools:
            raise ValueError(f"{pkg['task_id']}: web_real task declares no matching web_search/web_fetch tools")
        env_env_lines.append('CLAW_WEB_REAL_BASE_URL = "${CLAW_WEB_REAL_BASE_URL:-}"')
        env_env_lines.append(f"CLAW_WEB_REAL_TOOLS = {json.dumps(json.dumps(web_real_tools))}")

    verifier_lines = [
        "[steps.verifier]",
        f"timeout_sec = {float(verifier_timeout):.1f}",
    ]
    if judge_mode is None:
        # Credential-bearing judged tasks require a separate verifier sandbox even if the caller omits the overlay.
        verifier_lines.append('environment_mode = "separate"')

    (destination / "task.toml").write_text(
        "\n".join(
            [
                'schema_version = "1.4"',
                "",
                "[metadata]",
                f"task_id = {json.dumps(pkg['task_id'])}",
                f"family = {json.dumps(pkg['family'])}",
                f"task_variant = {json.dumps(pkg['task_variant'])}",
                "",
                "[agent]",
                f"timeout_sec = {float(timeout_sec):.1f}",
                "",
                *env_lines,
                "",
                "[environment.env]",
                *env_env_lines,
                "",
                "[[environment.mcp_servers]]",
                'name = "claw"',
                'transport = "streamable-http"',
                'url = "http://127.0.0.1:17654/mcp"',
                "",
                "[[steps]]",
                'name = "solve"',
                'artifacts = [{ source = "/workspace", destination = "workspace", exclude = ["./.claw_tools", "./fixtures"] }]',
                "",
                "[steps.agent]",
                f"timeout_sec = {float(timeout_sec):.1f}",
                "",
                *verifier_lines,
                "",
                "[steps.verifier.env]",
                *judge_env,
                "",
            ]
        ),
        encoding="utf-8",
    )

    (step_dir / "instruction.md").write_text(pkg["prompt"], encoding="utf-8")
    (workdir / "AGENTS.md").write_text(AGENTS_MD, encoding="utf-8")

    tools_dir = workdir / ".claw_tools"
    tools_dir.mkdir()
    for name in MEDIA_SERVER_FILES:
        _copy_file(BENCHMARK_DIR / name, tools_dir / name)

    setup_sh = workdir / "setup.sh"
    setup_sh.write_text(
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        f'CLAW_MEDIA_MAX_OUTPUT_BYTES="${{CLAW_MEDIA_MAX_OUTPUT_BYTES:-{CLAW_MEDIA_OUTPUT_BYTES}}}" '
        "python3 /workspace/.claw_tools/start_media_http.py\n",
        encoding="utf-8",
    )
    setup_sh.chmod(0o755)

    stage_trusted = verifier_fixtures == "all" or (verifier_fixtures == "judged" and judge_mode is None)
    for relative in definition.get("sandbox_files") or []:
        _copy_file(source_dir / relative, workdir / relative)
        if stage_trusted:
            _copy_file(source_dir / relative, tests / TRUSTED_FIXTURES_DIRNAME / relative)

    (tests / "task.yaml").write_text(yaml.safe_dump(definition, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _copy_file(source_dir / "grader.py", tests / "grader.py")
    for key in ("sandbox_grader_files", "local_grader_files"):
        for relative in definition.get(key) or []:
            _copy_file(source_dir / relative, tests / relative)
    for name in VERIFIER_FILES:
        _copy_file(BENCHMARK_DIR / name, tests / name)
    shutil.copytree(
        claw_eval_pkg,
        tests / "claw_eval",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    test_sh = tests / "test.sh"
    test_sh.write_text(TEST_SCRIPT, encoding="utf-8")
    test_sh.chmod(0o755)

    solve_sh = solution / "solve.sh"
    solve_sh.write_text(SOLVE_SH, encoding="utf-8")
    solve_sh.chmod(0o755)

    task_data: dict[str, Any] = {
        "task_variant": pkg["task_variant"],
        "family": pkg["family"],
        "prompt_sha256": pkg["prompt_sha256"],
        "task_package_sha256": pkg["task_package_sha256"],
    }
    if judge_mode is not None:
        task_data["judge_mode"] = judge_mode
    (destination / TASK_DATA_FILE).write_text(json.dumps(task_data, indent=2) + "\n", encoding="utf-8")
    return destination


def _is_entry_file(path: Path) -> bool:
    return path.is_file() and (path.name in ENTRY_FILES or path.suffix in ENTRY_SUFFIXES)


def _check_replaceable_entry(entry: Path) -> None:
    """Refuse to overwrite an existing directory that is neither empty nor a prepared ClawEval Harbor entry."""
    if not entry.exists():
        return
    if not entry.is_dir():
        raise ValueError(f"--entry path exists and is not a directory: {entry}")
    contents = list(entry.iterdir())
    if not contents:
        return
    is_default_entry = entry.resolve() == ENTRY_DIR.resolve() and (entry / "dataset.toml").is_file()
    if not ((entry / PREPARED_RECORD).is_file() or is_default_entry):
        raise ValueError(
            f"Refusing to replace non-empty directory {entry} without {PREPARED_RECORD}; "
            "pass an empty path, the default claweval_train entry, or a previously prepared entry"
        )


def reorder_materialized_rows(
    tasks_jsonl: Path,
    order_json: Path,
    output_jsonl: Path,
) -> int:
    """Rewrite a Harbor materialized ``tasks_*.jsonl`` file in the exact task order recorded in ``task_order.json``.

    Harbor discovers task folders alphabetically; training runs with ``data.shuffle: false`` use this to restore
    the input row manifest's exact sequence. Accepts either a JSON list of task_id strings or a JSON object with a
    ``final_order`` list (such as an upsampling spec with repeated task IDs). Raises if any task ID is missing or
    unexpected relative to the materialized JSONL.
    """
    raw_order = json.loads(order_json.read_text(encoding="utf-8"))
    if isinstance(raw_order, Mapping) and "final_order" in raw_order:
        expected_order = raw_order["final_order"]
    else:
        expected_order = raw_order
    if (
        not isinstance(expected_order, list)
        or not expected_order
        or not all(isinstance(tid, str) and tid for tid in expected_order)
    ):
        raise ValueError(
            f"{order_json}: expected a non-empty JSON list of task_id strings or an object with 'final_order'"
        )

    by_id: dict[str, str] = {}
    for line_no, raw in enumerate(tasks_jsonl.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        task_id_obj = row.get("task_id")
        tid = task_id_obj.get("task_id") if isinstance(task_id_obj, Mapping) else task_id_obj
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"{tasks_jsonl}:{line_no}: row is missing task_id")
        if tid in by_id:
            raise ValueError(f"{tasks_jsonl}:{line_no}: duplicate task_id {tid!r}")
        by_id[tid] = raw

    missing = [tid for tid in dict.fromkeys(expected_order) if tid not in by_id]
    extra = sorted(set(by_id) - set(expected_order))
    if missing or extra:
        raise ValueError(
            f"Materialized rows do not match {order_json}: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("\n".join(by_id[tid] for tid in expected_order) + "\n", encoding="utf-8")
    return len(expected_order)


def write_entry(
    packages: Sequence[Mapping[str, Any]],
    entry: Path = ENTRY_DIR,
    *,
    claw_eval_source: Path,
    default_image: str | None = None,
    image_map: Mapping[str, str] | None = None,
    verifier_fixtures: Literal["judged", "all", "none"] = "judged",
    network_mode: Literal["public", "no-network"] = "public",
    default_max_turns: int = DEFAULT_AGENT_BUDGET["max_turns"],
    turn_limits_overlay: Path | None = None,
    allow_duplicate_rows: bool = False,
) -> Path:
    """Write ``packages`` into ``entry`` atomically beside ``entry.parent``, preserving committed entry files."""
    if not packages:
        raise ValueError("No ClawEval packages selected to write")
    names = [pkg["task_id"] for pkg in packages]
    if len(set(names)) != len(names) and not allow_duplicate_rows:
        raise ValueError("Selected ClawEval task_ids must be unique")
    unique_packages: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for pkg in packages:
        tid = pkg["task_id"]
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        unique_packages.append(pkg)

    entry = entry.resolve()
    _check_replaceable_entry(entry)
    entry.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(tempfile.mkdtemp(prefix=f".{entry.name}.staging-", dir=entry.parent))
    previous = entry.parent / f".{entry.name}.previous-{os.getpid()}"
    try:
        task_max_turns: dict[str, int] = {}
        families: Counter[str] = Counter()
        judge_modes: Counter[str] = Counter()
        images_used: Counter[str] = Counter()
        for pkg in unique_packages:
            image = _resolve_image(pkg["family"], default_image=default_image, image_map=image_map)
            stage_harbor_task(
                pkg,
                staging / pkg["task_id"],
                claw_eval_source=claw_eval_source,
                environment_image=image,
                verifier_fixtures=verifier_fixtures,
                network_mode=network_mode,
            )
            turns = int(pkg["definition"]["environment"]["max_turns"])
            if turns != default_max_turns:
                task_max_turns[pkg["task_id"]] = turns
            families[pkg["family"]] += 1
            judge_modes[pkg.get("judge_mode") or "configured"] += 1
            images_used[image or "dockerfile"] += 1

        if task_max_turns and turn_limits_overlay is None:
            raise ValueError(
                f"{len(task_max_turns)} task(s) declare environment.max_turns != {default_max_turns} "
                f"(e.g. {sorted(task_max_turns.items())[:3]}); pass --turn-limits-overlay PATH so those "
                "per-task turn limits are not silently dropped"
            )

        (staging / TASK_ORDER_FILE).write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")
        (staging / PREPARED_RECORD).write_text(
            json.dumps(
                {
                    "tasks": len(unique_packages),
                    "rows": len(names),
                    "families": dict(sorted(families.items())),
                    "judge_modes": dict(sorted(judge_modes.items())),
                    "images": dict(sorted(images_used.items())),
                    "verifier_fixtures": verifier_fixtures,
                    "network_mode": network_mode,
                    "custom_max_turns": task_max_turns,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        existing_entry_files = False
        if entry.exists():
            for path in entry.iterdir():
                if _is_entry_file(path):
                    shutil.copy2(path, staging / path.name)
                    existing_entry_files = True
            if previous.exists():
                shutil.rmtree(previous)
            entry.rename(previous)
        if not existing_entry_files and ENTRY_DIR.is_dir():
            # Seed a brand-new or empty custom entry directory with the committed metadata and TaskData schema.
            for name in ENTRY_FILES:
                src_meta = ENTRY_DIR / name
                if src_meta.is_file():
                    shutil.copy2(src_meta, staging / name)

        staging.rename(entry)
        if previous.exists():
            shutil.rmtree(previous)
    except BaseException:
        if previous.exists() and not entry.exists():
            previous.rename(entry)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    if turn_limits_overlay is not None:
        turn_limits_overlay.parent.mkdir(parents=True, exist_ok=True)
        overlay = {
            "opencode_agent": {
                "responses_api_agents": {
                    "opencode_agent": {
                        "max_policy_turns": default_max_turns,
                        "task_max_policy_turns": dict(sorted(task_max_turns.items())),
                    }
                }
            }
        }
        turn_limits_overlay.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")

    return entry


def _parse_variant_roots(items: Iterable[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for item in items:
        variant, sep, raw_path = item.partition("=")
        if not sep or not variant or not raw_path:
            raise ValueError(f"--variant-root expects VARIANT=DIR, got {item!r}")
        if variant in roots:
            raise ValueError(f"Variant {variant!r} passed more than once")
        roots[variant] = Path(raw_path)
    return roots


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path(os.environ[TASKS_ROOT_ENV_VAR]) if TASKS_ROOT_ENV_VAR in os.environ else None,
        help="Root directory holding <task_id>/task.yaml or <variant>/<task_id>/task.yaml.",
    )
    parser.add_argument(
        "--variant-root",
        action="append",
        default=[],
        help="Repeatable VARIANT=DIR mapping for multi-variant task roots.",
    )
    parser.add_argument(
        "--rows-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Repeatable JSONL row manifest selecting tasks and supplying per-row family/judge_mode/prompt_sha256.",
    )
    parser.add_argument(
        "--skip-package-digest-check",
        action="store_true",
        help="Skip verifying verifier_metadata.task_package_sha256 (only needed when local_grader_files mtimes changed across caches).",
    )
    parser.add_argument(
        "--task-ids",
        type=Path,
        help="Optional newline-delimited task_id allowlist (used when --rows-jsonl is not given).",
    )
    parser.add_argument(
        "--claw-eval-source",
        type=Path,
        default=Path(os.environ[SOURCE_ENV_VAR]) if SOURCE_ENV_VAR in os.environ else None,
        help="Checkout containing src/claw_eval, copied into each task's verifier.",
    )
    parser.add_argument("--docker-image", help="Default prebuilt task image reference.")
    parser.add_argument(
        "--image-map",
        type=Path,
        help="JSON mapping family -> prebuilt image reference (accepts plain object or {'images': {...}}).",
    )
    parser.add_argument(
        "--verifier-fixtures",
        choices=VERIFIER_FIXTURE_MODES,
        default="judged",
        help="Which tasks stage trusted copies of sandbox_files into tests/_trusted_fixtures/ (default: judged).",
    )
    parser.add_argument(
        "--network-mode",
        choices=NETWORK_MODES,
        default="public",
        help="Harbor [environment].network_mode written into each task.toml (default: public).",
    )
    parser.add_argument(
        "--entry",
        type=Path,
        default=ENTRY_DIR,
        help=f"Target Harbor dataset entry directory (default: {ENTRY_DIR}).",
    )
    parser.add_argument(
        "--turn-limits-overlay",
        type=Path,
        help="YAML file written with opencode_agent.task_max_policy_turns (required if any task sets max_turns != 30).",
    )
    parser.add_argument(
        "--allow-duplicate-rows",
        action="store_true",
        help=(
            "Permit repeated task_id rows in --rows-jsonl (stages each unique Harbor task once while recording "
            "the full upsampled row sequence in task_order.json)."
        ),
    )
    parser.add_argument(
        "--reorder-rows",
        nargs=2,
        metavar=("MATERIALIZED_JSONL", "OUTPUT_JSONL"),
        type=Path,
        help="Reorder (and optionally upsample) a Harbor materialized tasks_*.jsonl file using --order-json or <entry>/task_order.json and exit.",
    )
    parser.add_argument(
        "--order-json",
        type=Path,
        help="Optional JSON order file (list of task_ids or {'final_order': [...]}) for --reorder-rows.",
    )
    args = parser.parse_args(argv)

    if args.reorder_rows is not None:
        src_jsonl, out_jsonl = args.reorder_rows
        order_json = args.order_json if args.order_json is not None else args.entry / TASK_ORDER_FILE
        count = reorder_materialized_rows(src_jsonl, order_json, out_jsonl)
        print(f"Wrote {count} ordered rows to {out_jsonl}")
        return
    if args.order_json is not None:
        parser.error("--order-json requires --reorder-rows")

    if args.claw_eval_source is None:
        parser.error("--claw-eval-source (or CLAWEVAL_SOURCE) is required")
    variant_roots = _parse_variant_roots(args.variant_root)
    if args.tasks_root is None and not variant_roots:
        parser.error("Supply --tasks-root and/or at least one --variant-root VARIANT=DIR")

    discovered = discover_packages(tasks_root=args.tasks_root, variant_roots=variant_roots)
    if args.rows_jsonl:
        selected = _select_from_rows(
            discovered,
            args.rows_jsonl,
            verify_package_digest=not args.skip_package_digest_check,
            allow_duplicate_rows=args.allow_duplicate_rows,
        )
    else:
        allowed_ids: list[str] | None = None
        if args.task_ids is not None:
            allowed_ids = [
                line.strip() for line in args.task_ids.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        by_id: dict[str, dict[str, Any]] = {}
        for (variant, task_id), task_dir in sorted(discovered.items()):
            if allowed_ids is not None and task_id not in allowed_ids:
                continue
            if task_id in by_id:
                raise ValueError(f"Duplicate task_id {task_id!r} across variants; pass --rows-jsonl to disambiguate")
            by_id[task_id] = read_package(task_dir, task_variant=variant)
        if allowed_ids is not None:
            missing = [tid for tid in allowed_ids if tid not in by_id]
            if missing:
                raise KeyError(f"Tasks in --task-ids not found: {missing}")
            selected = [by_id[tid] for tid in allowed_ids]
        else:
            selected = [by_id[tid] for tid in sorted(by_id)]

    image_map = load_image_map(args.image_map) if args.image_map is not None else None
    output = write_entry(
        selected,
        args.entry,
        claw_eval_source=args.claw_eval_source,
        default_image=args.docker_image,
        image_map=image_map,
        verifier_fixtures=args.verifier_fixtures,
        network_mode=args.network_mode,
        turn_limits_overlay=args.turn_limits_overlay,
        allow_duplicate_rows=args.allow_duplicate_rows,
    )
    print(output)


if __name__ == "__main__":
    main()
