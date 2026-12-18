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
"""Prepare immutable v1.1 runtime bundles and admit the matching Enroot images.

Task data and images are separate inputs. Runtime code is shipped with Gym;
neither preparation nor rollout imports a private benchmark checkout.
"""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


RELEASE = Path(__file__).with_name("benchmark_v11")
DEFAULT_RUNTIME = Path(__file__).with_name("data") / "runtime_v11"
PUBLIC_HARNESS = "opencode_browser_use_mcp"
PUBLIC_VERSION = "opencode-browser-use-mcp-2.0.0"


def sha256(path: Path) -> str:
    """Hash assets in bounded blocks, including multi-gigabyte application images."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if Path(relative).is_absolute() or not target.is_relative_to(root.resolve()):
        raise ValueError("Release path leaves its declared root")
    return target


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_bundle(root: Path, *, release: Path = RELEASE) -> dict:
    """Reject changed code, changed evaluation inputs, or a stale release before rollout."""
    root = root.resolve(strict=True)
    manifest = json.loads((release / "runtime-manifest.json").read_text())
    data = json.loads((release / "task-data-manifest.json").read_text())
    admission = json.loads((root / "environment-manifest.json").read_text())
    if admission.get("benchmark_version") != "v1.1" or admission.get("release_sha256") != sha256(
        release / "runtime-manifest.json"
    ):
        raise ValueError("Prepared v1.1 bundle targets another runtime release; prepare a fresh bundle")
    for relative, item in manifest["files"].items():
        if sha256(_path(root, relative)) != item["sha256"]:
            raise ValueError("Prepared v1.1 runtime code changed: " + relative)
    for relative, expected in data["files"].items():
        if sha256(_path(root, relative)) != expected:
            raise ValueError("Prepared v1.1 task data changed: " + relative)
    for relative, expected in admission["environment_sha256"].items():
        if sha256(_path(root, relative)) != expected:
            raise ValueError("Prepared v1.1 input changed: " + relative)
    return admission


def prepare_bundle(
    *,
    data_dir: Path,
    image_dir: Path,
    raw_images_dir: Path,
    destination: Path,
    training_tasks: Path | None = None,
    release: Path = RELEASE,
) -> Path:
    """Join pinned code/data and fully verify images into a NEW destination.

    Full image hashing happens once in preparation. Workers check source hashes,
    image-map identity, size and mtime via the explicit environment binding.
    Existing bundles are never edited or silently reused across data releases.
    """
    if destination.exists() or destination.is_symlink():
        raise ValueError("v1.1 preparation requires a new destination")
    data_dir = data_dir.resolve(strict=True)
    image_dir = image_dir.resolve(strict=True)
    raw_images_dir = raw_images_dir.resolve(strict=True)
    release = release.resolve(strict=True)
    manifest = json.loads((release / "runtime-manifest.json").read_text())
    if manifest.get("benchmark_version") != "v1.1":
        raise ValueError("Expected a v1.1 runtime release")
    for name, key in [
        ("task-data-manifest.json", "task_data_manifest_sha256"),
        ("image-map.json", "image_map_sha256"),
    ]:
        if sha256(release / name) != manifest[key]:
            raise ValueError("Shipped v1.1 release manifest changed: " + name)
    data = json.loads((release / "task-data-manifest.json").read_text())
    images = json.loads((release / "image-map.json").read_text())
    actual = json.loads((image_dir / "image-map.json").read_text())
    if actual.get("benchmark_version") != "v1.1":
        raise ValueError("Application images must be the v1.1 release")
    references = set()
    for item in actual["images"] + actual.get("auxiliary_images", []):
        tags = item.get("tags")
        identity = item.get("image_id")
        if (
            not isinstance(tags, list)
            or not tags
            or any(not isinstance(tag, str) or not tag or any(char.isspace() for char in tag) for tag in tags)
            or not isinstance(identity, str)
            or re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", identity) is None
        ):
            raise ValueError("Application image map requires nonempty tags and a SHA256 image_id")
        keys = [*tags, identity]
        if len(tags) != len(set(tags)) or references.intersection(keys):
            raise ValueError("Application image references must be unique")
        references.update(keys)
        image = _path(image_dir, item["sqsh"])
        stat = image.stat()
        if (
            type(item.get("mtime_ns")) is not int
            or item["mtime_ns"] != stat.st_mtime_ns
            or item.get("allow_pristine_verification") is not True
            or stat.st_mode & 0o222
        ):
            raise ValueError(
                "Application images require matching mtime_ns, read-only bytes and pristine verification permission"
            )
    projected = [
        {key: item[key] for key in ("sqsh", "bytes", "sha256")}
        for item in actual["images"] + actual.get("auxiliary_images", [])
    ]
    if sorted(projected, key=lambda item: item["sqsh"]) != sorted(images["images"], key=lambda item: item["sqsh"]):
        raise ValueError("Application image map differs from the pinned v1.1 release")
    epochs = {}
    for item in images["images"]:
        image = _path(image_dir, item["sqsh"])
        if image.stat().st_size != item["bytes"] or sha256(image) != item["sha256"]:
            raise ValueError("Application image checksum failed: " + item["sqsh"])
        epochs[item["sqsh"]] = image.stat().st_mtime_ns
    destination = destination.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".saas-v11-", dir=destination.parent))
    try:
        pinned = {}
        for entries, source, code in [(manifest["files"], release, True), (data["files"], data_dir, False)]:
            for relative, entry in entries.items():
                expected = entry["sha256"] if code else entry
                original = _path(source, relative)
                if sha256(original) != expected:
                    raise ValueError("v1.1 preparation source differs: " + relative)
                target = _path(temporary, relative)
                if target.exists():
                    raise ValueError("Code and data release paths overlap: " + relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, target)
                pinned[relative] = expected
        # Official public descriptions provide authentication hints, never policy
        # goals or judge rubrics. Keep this separate from custom training tasks.
        for relative in data["files"]:
            if Path(relative).name not in {"description.md", "meta.json"}:
                continue
            access = "access_tasks/" + relative.removeprefix("tasks/")
            target = _path(temporary, access)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_path(temporary, relative), target)
            pinned[access] = sha256(target)
        if training_tasks is not None:
            training_tasks = training_tasks.absolute()
            training_name = training_tasks.name
            if (
                training_name in {"", ".", "..", "tasks", "access_tasks", "saas_bench", "docker"}
                or (temporary / training_name).exists()
            ):
                raise ValueError("Training task folder overlaps the pinned runtime")
            # Dereference source views; a later worker may never write through
            # a copied parent symlink into a historical task tree.
            shutil.copytree(
                training_tasks.resolve(strict=True),
                temporary / training_name,
                symlinks=False,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".env", ".secrets"),
            )
            for path in (temporary / training_name).rglob("*"):
                if path.is_file():
                    pinned[str(path.relative_to(temporary))] = sha256(path)
        admission = {
            "benchmark_version": "v1.1",
            "release_sha256": sha256(release / "runtime-manifest.json"),
            "image_dir": str(image_dir),
            "raw_images_dir": str(raw_images_dir),
            "image_map_sha256": sha256(image_dir / "image-map.json"),
            "image_mtime_ns": epochs,
            "environment_sha256": pinned,
            "full_image_hashes_verified": True,
            "training_tasks_dir": training_tasks.name if training_tasks is not None else None,
        }
        _write(temporary / "environment-manifest.json", admission)
        _write(
            temporary / "environment-config.json",
            {
                "benchmark_version": "v1.1",
                "source_root": str(destination),
                "app_images_dir": str(image_dir),
                "environment_manifest_path": str(destination / "environment-manifest.json"),
            },
        )
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination
