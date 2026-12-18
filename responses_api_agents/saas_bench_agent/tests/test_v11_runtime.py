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
"""Asset admission must reject changed code, data, images and escaping source views."""

import ast
import json
from pathlib import Path

import pytest

from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE, check_bundle, prepare_bundle, sha256


def test_shipped_release_hashes_match_final_source_and_task_license():
    manifest = json.loads((RELEASE / "runtime-manifest.json").read_text())
    assert manifest["task_data_manifest_sha256"] == sha256(RELEASE / "task-data-manifest.json")
    assert manifest["image_map_sha256"] == sha256(RELEASE / "image-map.json")
    assert manifest["files"]["tasks/LICENSE"]["license"] == "CC-BY-4.0"
    for relative, item in manifest["files"].items():
        assert sha256(RELEASE / relative) == item["sha256"], relative


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def assets(tmp_path):
    release, data, images = [tmp_path / name for name in ["release", "data", "images"]]
    code = release / "saas_bench/example.py"
    code.parent.mkdir(parents=True)
    code.write_text("QUALIFIED_CODE = True\n")
    task = data / "tasks/task-1/description.md"
    task.parent.mkdir(parents=True)
    task.write_text("Create the requested record")
    image = images / "app.sqsh"
    image.parent.mkdir()
    image.write_bytes(b"qualified image")
    image.chmod(0o444)
    image_map = {
        "benchmark_version": "v1.1",
        "images": [{"sqsh": image.name, "bytes": image.stat().st_size, "sha256": sha256(image)}],
    }
    put(images / "image-map.json", image_map)
    put(release / "image-map.json", image_map)
    image_map["images"][0].update(
        tags=["mw-fixture:latest"],
        image_id="1" * 64,
        mtime_ns=image.stat().st_mtime_ns,
        allow_pristine_verification=True,
    )
    put(images / "image-map.json", image_map)
    put(release / "task-data-manifest.json", {"files": {"tasks/task-1/description.md": sha256(task)}})
    put(
        release / "runtime-manifest.json",
        {
            "benchmark_version": "v1.1",
            "files": {"saas_bench/example.py": {"sha256": sha256(code)}},
            "task_data_manifest_sha256": sha256(release / "task-data-manifest.json"),
            "image_map_sha256": sha256(release / "image-map.json"),
        },
    )
    return dict(
        release=release, data_dir=data, image_dir=images, raw_images_dir=images, destination=tmp_path / "runtime"
    )


def test_admitted_bundle_and_access_hints_are_immutable(assets):
    root = prepare_bundle(**assets)
    admission = check_bundle(root, release=assets["release"])
    assert admission["full_image_hashes_verified"]
    assert (root / "access_tasks/task-1/description.md").read_text() == "Create the requested record"
    with pytest.raises(ValueError, match="new destination"):
        prepare_bundle(**assets)
    for relative in ["saas_bench/example.py", "tasks/task-1/description.md"]:
        target = root / relative
        saved = target.read_bytes()
        target.write_bytes(saved + b"tampered")
        with pytest.raises(ValueError, match="changed"):
            check_bundle(root, release=assets["release"])
        target.write_bytes(saved)


@pytest.mark.parametrize("kind", ["code", "data", "image", "map", "version"])
def test_changes_rejected_before_runtime_publication(assets, kind):
    if kind == "code":
        (assets["release"] / "saas_bench/example.py").write_text("unqualified code")
    elif kind == "data":
        (assets["data_dir"] / "tasks/task-1/description.md").write_text("another task")
    elif kind == "image":
        (assets["image_dir"] / "app.sqsh").chmod(0o644)
        (assets["image_dir"] / "app.sqsh").write_bytes(b"different image")
    else:
        path = assets["image_dir"] / "image-map.json"
        value = json.loads(path.read_text())
        if kind == "map":
            value["images"][0]["sha256"] = "0" * 64
        else:
            value["benchmark_version"] = "v1.0"
        put(path, value)
    with pytest.raises(ValueError):
        prepare_bundle(**assets)
    assert not assets["destination"].exists()


def test_untrusted_data_symlink_cannot_leave_declared_root(assets, tmp_path):
    task = assets["data_dir"] / "tasks/task-1/description.md"
    saved = task.read_bytes()
    outside = tmp_path / "outside.md"
    outside.write_bytes(saved)
    task.unlink()
    task.symlink_to(outside)
    with pytest.raises(ValueError, match="leaves"):
        prepare_bundle(**assets)
    assert not assets["destination"].exists()


def test_training_task_basename_and_contents_preserved_and_pinned(assets, tmp_path):
    source = tmp_path / "pilot_tasks"
    task = source / "task-1/meta.json"
    put(task, {"multimodal_input": [{"file": "pilot_tasks/task-1/input.txt"}]})
    (task.parent / "input.txt").write_text("custom input")
    (task.parent / ".env").write_text("EXCLUDED_PRIVATE_SETTING=1")
    root = prepare_bundle(**assets, training_tasks=source)
    admission = check_bundle(root, release=assets["release"])
    assert admission["training_tasks_dir"] == "pilot_tasks"
    assert (root / "pilot_tasks/task-1/meta.json").read_bytes() == task.read_bytes()
    assert not (root / "pilot_tasks/task-1/.env").exists()
    (root / "pilot_tasks/task-1/input.txt").write_text("changed input")
    with pytest.raises(ValueError, match="input changed"):
        check_bundle(root, release=assets["release"])


@pytest.mark.parametrize("field", ["tags", "image_id"])
def test_incomplete_runtime_image_metadata_rejected_before_publication(assets, field):
    mapping = assets["image_dir"] / "image-map.json"
    value = json.loads(mapping.read_text())
    del value["images"][0][field]
    put(mapping, value)
    with pytest.raises(ValueError, match="tags.*image_id"):
        prepare_bundle(**assets)
    assert not assets["destination"].exists()


def test_prepared_image_map_supports_the_runtime_lookup(assets):
    prepare_bundle(**assets)
    path = RELEASE / "saas_bench/enroot_slot.py"
    function = next(
        node for node in ast.parse(path.read_text()).body if getattr(node, "name", "") == "_sqsh_for_image"
    )
    namespace = {"Path": Path, "json": json, "_IMAGE_DIR": assets["image_dir"]}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["_sqsh_for_image"]("mw-fixture:latest") == assets["image_dir"] / "app.sqsh"


@pytest.mark.parametrize("fault", ["mtime", "pristine", "writable"])
def test_pristine_verifier_image_requirements_are_admitted_up_front(assets, fault):
    mapping = assets["image_dir"] / "image-map.json"
    value = json.loads(mapping.read_text())
    if fault == "mtime":
        value["images"][0]["mtime_ns"] += 1
    elif fault == "pristine":
        value["images"][0].pop("allow_pristine_verification")
    else:
        (assets["image_dir"] / "app.sqsh").chmod(0o644)
    put(mapping, value)
    with pytest.raises(ValueError, match="pristine verification"):
        prepare_bundle(**assets)
    assert not assets["destination"].exists()
