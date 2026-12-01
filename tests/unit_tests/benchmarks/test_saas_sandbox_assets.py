# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admit original image metadata without extracting untrusted archive paths."""

import hashlib
import io
import json
import tarfile

import pytest

from benchmarks.saas_bench_v11.publish_sandbox_images import archive_metadata


def test_multi_image_archive_selects_the_admitted_config_and_keeps_argv(tmp_path):
    path = tmp_path / "bundle.tar"
    configs = [
        json.dumps(
            {
                "os": "linux",
                "architecture": "amd64",
                "config": {
                    "Entrypoint": ["/entrypoint.sh"],
                    "Cmd": [value, "argument with spaces"],
                    "Env": ["KEY=value=with=equals"],
                    "WorkingDir": "/app",
                    "User": "1000",
                },
            }
        ).encode()
        for value in ["wrong-image", "desired-image"]
    ]
    manifest = [
        {"Config": f"config-{index}.json", "RepoTags": [f"image-{index}:latest"], "Layers": []} for index in range(2)
    ]
    with tarfile.open(path, "w") as archive:
        for name, data in [
            ("manifest.json", json.dumps(manifest).encode()),
            *[(f"config-{index}.json", value) for index, value in enumerate(configs)],
        ]:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    expected = {
        "source_archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "image_id": "sha256:" + hashlib.sha256(configs[1]).hexdigest(),
        "tags": ["image-1:latest"],
    }
    tags, metadata = archive_metadata(path, expected)
    assert tags == ["image-1:latest"]
    assert metadata["archive_index"] == 1
    assert metadata["cmd"] == ["desired-image", "argument with spaces"]
    assert metadata["environment"] == {"KEY": "value=with=equals"}
    assert metadata["platform"] == "linux/amd64"
    with pytest.raises(ValueError, match="checksum"):
        archive_metadata(path, {**expected, "source_archive_sha256": "0" * 64})
    with pytest.raises(ValueError, match="absent"):
        archive_metadata(path, {**expected, "image_id": "sha256:" + "0" * 64})
