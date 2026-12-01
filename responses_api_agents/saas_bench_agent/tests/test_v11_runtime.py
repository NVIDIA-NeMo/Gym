# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Asset admission must reject changed code, data, images and escaping source views."""

import json

import pytest

from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE, check_bundle, prepare_bundle, sha256


def test_shipped_release_satisfies_its_admission_hashes():
    manifest = json.loads((RELEASE / "runtime-manifest.json").read_text())
    for relative, item in manifest["files"].items():
        assert sha256(RELEASE / relative) == item["sha256"], relative
    assert sha256(RELEASE / "task-data-manifest.json") == manifest["task_data_manifest_sha256"]
    assert sha256(RELEASE / "image-map.json") == manifest["image_map_sha256"]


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
    image_map = {
        "benchmark_version": "v1.1",
        "images": [{"sqsh": image.name, "bytes": image.stat().st_size, "sha256": sha256(image)}],
    }
    put(images / "image-map.json", image_map)
    put(release / "image-map.json", image_map)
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


def test_oci_admission_needs_no_sqsh_and_seals_the_copied_manifest(assets, tmp_path):
    import hashlib

    from responses_api_agents.saas_bench_agent.sandbox_plan import IMAGE_REVISION

    registry = assets["release"] / "saas_bench/apps.yaml"
    registry.write_text("apps: {}\n")
    manifest_path = assets["release"] / "runtime-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["saas_bench/apps.yaml"] = {"sha256": sha256(registry)}
    put(manifest_path, manifest)
    for path in assets["image_dir"].iterdir():
        path.unlink()
    oci = tmp_path / "oci.json"
    put(
        oci,
        {
            "benchmark_version": "v1.1",
            "registry_verified": True,
            "image_revision": IMAGE_REVISION,
            "platform": "linux/amd64",
            "registry_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
            "images": {
                "app:latest": {
                    "uri": "registry.example/app@sha256:" + "1" * 64,
                    "entrypoint": ["/entrypoint"],
                    "cmd": [],
                }
            },
        },
    )
    root = prepare_bundle(**assets, opensandbox_images=oci)
    admitted = check_bundle(root, release=assets["release"])
    assert admitted["environment_backend"] == "opensandbox"
    assert admitted["full_image_hashes_verified"] is False
    assert not admitted["image_mtime_ns"]
    oci.write_text("source changed after copy")
    check_bundle(root, release=assets["release"])
    (root / "oci-images.json").write_text("changed admitted deployment")
    with pytest.raises(ValueError, match="input changed"):
        check_bundle(root, release=assets["release"])
