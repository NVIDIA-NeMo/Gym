"""Content identities for judge code and settings, separate from prompt identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


IMPLEMENTATION_FILES = (
    "worker.py",
    "contract.py",
    "evidence.py",
    "prompts.py",
    "turn-prompts.json",
    "identity.py",
)
RUNTIME_FIELDS = (
    "mode",
    "thinking",
    "api",
    "api_key_env",
    "base_url",
    "max_nudges",
    "pi_version",
    "model",
    "model_metadata",
    "timeout_seconds",
    "stop_file",
    "pi_settings",
    "evidence_checks",
)


def content_hash(value: Any) -> str:
    """Hash a JSON value without depending on mapping insertion order."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def file_hashes(files: dict[str, Path]) -> dict[str, str]:
    return {name: "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())}


def implementation_identity(directory: Path | None = None) -> dict[str, Any]:
    directory = Path(__file__).parent if directory is None else directory
    files = file_hashes({name: directory / name for name in IMPLEMENTATION_FILES})
    return {"implementation_sha256": content_hash(files), "implementation_files": files}


def runtime_identity(config: dict[str, Any], directory: Path | None = None) -> dict[str, Any]:
    """Record requested runtime settings without incorporating credentials or labels.

    The implementation identity reads the deployed files, so relocated live
    scorers identify their actual worker and prompt bytes. Prompt/reference
    compatibility remains governed by prompts.protocol_hash().
    """
    implementation = implementation_identity(directory)
    settings = {key: config[key] for key in RUNTIME_FIELDS if key in config}
    identity = {
        "schema_version": 1,
        **implementation,
        "configuration_sha256": content_hash(settings),
    }
    return {**identity, "runtime_sha256": content_hash(identity)}
