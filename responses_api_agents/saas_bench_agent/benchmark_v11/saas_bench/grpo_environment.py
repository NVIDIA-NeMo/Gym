# Source: https://gitlab-master.nvidia.com/pritamb/saas-bench/blob/9b8b72b0c8950a9eb5ca50a7d75f26e072c56130/saas_bench/grpo_environment.py; license Apache-2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Explicit v1.1 app environment binding for GRPO; no evaluation model settings."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bind_environment(config: dict, *, verify_image_hashes: bool = False) -> dict:
    """Check source/map identities before importing SlotManager or creating apps.

    Full image hashes are checked in CPU admission, not per training episode.
    Images, registry and environment source cannot silently fall back to legacy.
    """
    if config.get("benchmark_version") != "v1.1":
        raise ValueError("GRPO rollouts require an explicit SaaS v1.1 environment")
    root = Path(config["source_root"]).resolve(strict=True)
    manifest_path = Path(config["environment_manifest_path"]).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("benchmark_version") != "v1.1":
        raise ValueError("Wrong GRPO environment manifest version")
    if config.get("environment_backend") == "opensandbox":
        from responses_api_agents.saas_bench_agent.sandbox_plan import read_images

        if manifest.get("environment_backend") != "opensandbox":
            raise ValueError("OpenSandbox requires a separately prepared OCI bundle")
        for relative, expected in manifest["environment_sha256"].items():
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or sha256(path) != expected:
                raise ValueError("OpenSandbox environment source changed: " + relative)
        image_manifest = root / manifest["image_manifest"]
        images = read_images(image_manifest, registry=root / "saas_bench/apps.yaml")
        os.environ["SAAS_NRT_ENROOT"] = "0"
        return {
            "benchmark_version": "v1.1",
            "environment_backend": "opensandbox",
            "source_root": str(root),
            "image_map_sha256": sha256(image_manifest),
            "platform": images["platform"],
            "full_image_hashes_verified": False,
        }
    if manifest.get("environment_backend") == "opensandbox":
        raise ValueError("An OCI bundle cannot be used by the Enroot backend")
    images = Path(config["app_images_dir"]).resolve(strict=True)
    if not images.samefile(Path(manifest["image_dir"])):
        raise ValueError("GRPO app image directory differs from its pinned environment")
    image_map = images / "image-map.json"
    if sha256(image_map) != manifest["image_map_sha256"]:
        raise ValueError("Pinned v1.1 image map changed")
    mapping = json.loads(image_map.read_text())
    if mapping.get("benchmark_version") != "v1.1":
        raise ValueError("App image map is not v1.1")
    for rel, expected in manifest["environment_sha256"].items():
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError("GRPO environment source changed: " + rel)
    entries = mapping["images"] + mapping.get("auxiliary_images", [])
    for entry in entries:
        if Path(entry["sqsh"]).name != entry["sqsh"]:
            raise ValueError("Unsafe image-map filename")
        path = (images / entry["sqsh"]).resolve(strict=True)
        if not path.is_relative_to(images) or path.stat().st_size != entry["bytes"]:
            raise ValueError("Pinned v1.1 image is missing or has the wrong size")
        if path.stat().st_mtime_ns != manifest["image_mtime_ns"][entry["sqsh"]]:
            raise ValueError("Pinned v1.1 image changed after environment preparation")
        if verify_image_hashes and sha256(path) != entry["sha256"]:
            raise ValueError("Pinned v1.1 image checksum failed: " + entry["sqsh"])
    raw = Path(manifest["raw_images_dir"]).resolve(strict=True)
    # Environment only: do not import the evaluation wrapper profile, sampling,
    # compaction, verifier rewards, or endpoint/credential selection.
    os.environ.update(SAAS_NRT_ENROOT="1", SAAS_ENROOT_IMAGE_DIR=str(images), SAAS_IMAGE_TAR_DIR=str(raw))
    return {
        "benchmark_version": "v1.1",
        "source_root": str(root),
        "environment_manifest": str(manifest_path),
        "image_dir": str(images),
        "image_map_sha256": manifest["image_map_sha256"],
        "image_entries": len(entries),
        "full_image_hashes_verified": verify_image_hashes,
    }
