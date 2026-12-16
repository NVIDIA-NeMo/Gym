# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/sdg/app_metadata.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/sdg/app_metadata.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Build non-leaky Stage-0 SaaS application metadata.

The metadata is intentionally a planning aid, not a task specification or
verifier.  It reads only safe operational fields from ``apps.yaml`` and merges
them with reviewed, product-level capability profiles.  It never reads
benchmark tasks, evaluator configuration, verifier code/reports, or completed
trajectory artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


APP_PROFILES_SCHEMA = "saas_sdg_app_profiles_v1"
APP_METADATA_SCHEMA = "saas_sdg_app_metadata_v1"
_REQUIRED_PROFILE_KEYS = {"app", "domain", "resources", "mutation_classes"}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object: %s" % path)
    return value


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nonempty_strings(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError("%s must be a non-empty list of strings" % label)
    if len(value) != len(set(value)):
        raise ValueError("%s must not contain duplicates" % label)
    return list(value)


def load_app_registry(path: Path) -> dict[str, dict[str, Any]]:
    """Load the registry while deliberately retaining no container command text."""
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    apps = value.get("apps") if isinstance(value, dict) else None
    if not isinstance(apps, dict) or not apps:
        raise ValueError("apps.yaml must contain a non-empty apps mapping")
    result: dict[str, dict[str, Any]] = {}
    for app, config in apps.items():
        if not isinstance(app, str) or not isinstance(config, dict):
            raise ValueError("apps.yaml app entries must be mappings")
        required = ("app_index", "container_port", "health_path", "startup_wait")
        missing = [key for key in required if key not in config]
        if missing:
            raise ValueError("%s is missing safe registry fields: %s" % (app, ",".join(missing)))
        result[app] = {
            "app_index": config["app_index"],
            "container_port": config["container_port"],
            "health_path": config["health_path"],
            "startup_wait": config["startup_wait"],
            "launch_mode": "compose" if config.get("start_type") == "compose" else "container",
        }
    indexes = [item["app_index"] for item in result.values()]
    if not all(isinstance(index, int) for index in indexes) or len(indexes) != len(set(indexes)):
        raise ValueError("apps.yaml app_index values must be unique integers")
    return result


def load_profiles(path: Path) -> dict[str, dict[str, Any]]:
    raw = _read_json(path)
    if raw.get("schema_version") != APP_PROFILES_SCHEMA:
        raise ValueError("unsupported app profile schema")
    profiles = raw.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("profiles must be a non-empty list")
    result: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        if not isinstance(profile, dict) or not _REQUIRED_PROFILE_KEYS.issubset(profile):
            raise ValueError("each profile must contain: %s" % ", ".join(sorted(_REQUIRED_PROFILE_KEYS)))
        app = profile["app"]
        domain = profile["domain"]
        if not isinstance(app, str) or not app or not isinstance(domain, str) or not domain:
            raise ValueError("profile app and domain must be non-empty strings")
        if app in result:
            raise ValueError("duplicate profile: %s" % app)
        result[app] = {
            "domain": domain,
            "resources": _nonempty_strings(profile["resources"], "%s.resources" % app),
            "mutation_classes": _nonempty_strings(profile["mutation_classes"], "%s.mutation_classes" % app),
        }
    return result


def build_app_metadata(*, apps_yaml: Path, profiles_json: Path) -> dict[str, Any]:
    """Return metadata for exactly the configured apps, with no task leakage."""
    registry = load_app_registry(apps_yaml)
    profiles = load_profiles(profiles_json)
    missing = sorted(set(registry) - set(profiles))
    extra = sorted(set(profiles) - set(registry))
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append("missing profiles=" + ",".join(missing))
        if extra:
            details.append("unknown profiles=" + ",".join(extra))
        raise ValueError("app profile coverage mismatch: " + "; ".join(details))
    apps: list[dict[str, Any]] = []
    for app, registry_item in sorted(registry.items(), key=lambda item: item[1]["app_index"]):
        apps.append(
            {
                "app": app,
                "app_index": registry_item["app_index"],
                "container_port": registry_item["container_port"],
                "default_browser_entrypoint": "/",
                "healthcheck_path": registry_item["health_path"],
                "startup_wait_seconds": registry_item["startup_wait"],
                "launch_mode": registry_item["launch_mode"],
                **profiles[app],
            }
        )
    return {
        "schema_version": APP_METADATA_SCHEMA,
        "source_policy": {
            "allowed_sources": [
                "safe SaaS registry fields: app_index, container_port, health_path, startup_wait, start_type",
                "reviewed product-level capability profiles",
            ],
            "prohibited_sources": [
                "benchmark task definitions and task metadata",
                "evaluator configuration and verifier scripts",
                "verifier reports, benchmark results, and completed trajectories",
            ],
            "guarantee": "No expected task outcome, task-specific assertion, evaluator selector, or container launch command is present.",
        },
        "provenance": {
            "apps_yaml": str(apps_yaml.resolve()),
            "apps_yaml_sha256": _sha256_file(apps_yaml),
            "profiles_json": str(profiles_json.resolve()),
            "profiles_json_sha256": _sha256_file(profiles_json),
        },
        "app_count": len(apps),
        "apps": apps,
    }


def write_app_metadata(*, apps_yaml: Path, profiles_json: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError("refusing to overwrite Stage-0 metadata: %s" % output)
    result = build_app_metadata(apps_yaml=apps_yaml, profiles_json=profiles_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a non-leaky Stage-0 SaaS application metadata catalog.")
    parser.add_argument("--apps-yaml", type=Path, default=Path("saas_bench/apps.yaml"))
    parser.add_argument(
        "--profiles", type=Path, default=Path("saas_bench/sdg/catalogs/saas_bench_app_profiles_v1.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = write_app_metadata(apps_yaml=args.apps_yaml, profiles_json=args.profiles, output=args.output)
    print(json.dumps({"app_count": result["app_count"], "output": str(args.output.resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
