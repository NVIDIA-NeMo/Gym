# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish verified v1.1 Docker archives and record their immutable OCI identities.

The source image map records archive checksums and image config IDs from asset
admission. Credentials are read by skopeo from a separate auth file. Inventory
mode never produces a launchable manifest or claims registry verification.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

from responses_api_agents.saas_bench_agent.sandbox_plan import IMAGE_REVISION, read_images
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE, sha256


def archive_metadata(path: Path, expected: dict) -> tuple[list[str], dict]:
    """Read metadata without extracting archive paths into the host filesystem."""
    if sha256(path) != expected["source_archive_sha256"]:
        raise ValueError("Source archive checksum mismatch: " + path.name)
    with tarfile.open(path, "r:*") as archive:

        def read(name):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 16 * 1024 * 1024:
                raise ValueError("Invalid Docker archive metadata member")
            return archive.extractfile(member).read()

        manifest = json.loads(read("manifest.json"))
        matching = [(entry, read(entry["Config"])) for entry in manifest]
        matching = [
            (entry, raw)
            for entry, raw in matching
            if "sha256:" + hashlib.sha256(raw).hexdigest() == expected["image_id"]
        ]
        if not matching:
            raise ValueError("Admitted image is absent from its source archive")
        selected, raw = matching[0]
        identity = "sha256:" + hashlib.sha256(raw).hexdigest()
        if identity != expected["image_id"]:
            raise ValueError("Archive image config differs from its admitted source image")
        image = json.loads(raw)
        config = image.get("config") or {}
        environment = dict(value.split("=", 1) for value in config.get("Env") or [])
        return sorted(set(selected.get("RepoTags") or []) | set(expected["tags"])), {
            "archive_index": manifest.index(selected),
            "entrypoint": config.get("Entrypoint") or [],
            "cmd": config.get("Cmd") or [],
            "environment": environment,
            "working_dir": config.get("WorkingDir") or None,
            "user": config.get("User") or None,
            "platform": image["os"] + "/" + image["architecture"],
            "config_digest": identity,
            "source_archive_sha256": expected["source_archive_sha256"],
        }


def publish(
    *,
    image_map: Path,
    archives: Path,
    registry_prefix: str,
    output: Path,
    authfile: Path | None = None,
    aliases: list[str] | None = None,
    inventory_only: bool = False,
    skopeo: str = "skopeo",
    auxiliary_manifest: Path | None = None,
) -> dict:
    """Copy original images without rebuilding app state, then verify registry config IDs."""
    if output.exists():
        raise FileExistsError("Publish to a fresh manifest path")
    source = json.loads(image_map.read_text())
    if source.get("benchmark_version") != "v1.1" or source.get("image_revision") != IMAGE_REVISION:
        raise ValueError("Expected an admitted SaaS v1.1 source image map")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./:_-]*", registry_prefix):
        raise ValueError("Registry prefix must not contain credentials, a scheme or shell syntax")
    if not inventory_only and authfile is None:
        raise ValueError("Specify a separate registry auth file (use /dev/null for anonymous registries)")
    extra = read_images(auxiliary_manifest, registry=RELEASE / "saas_bench/apps.yaml") if auxiliary_manifest else None
    selected = [
        item
        for item in source["images"] + source.get("auxiliary_images", [])
        if not aliases or set(item.get("tags", [])).intersection(aliases)
    ]
    for item in selected:
        if not item.get("source_archive") or not item.get("source_archive_sha256"):
            if extra is None or any(tag not in extra["images"] for tag in item.get("tags", [])):
                raise ValueError(
                    "SQSH-only auxiliary images need a separately qualified OCI --auxiliary-manifest; "
                    "do not substitute mutable tags: " + repr(item.get("tags", []))
                )
    images, platforms, found = {}, set(), set()
    for item in selected:
        tags = item.get("tags", [])
        if not item.get("source_archive"):
            platforms.add(extra["platform"])
            for tag in tags:
                images[tag] = dict(extra["images"][tag])
                found.add(tag)
            continue
        relative = Path(item["source_archive"])
        path = archives / relative.name
        if not path.resolve(strict=True).is_relative_to(archives.resolve()):
            raise ValueError("Source archive leaves declared input directory")
        tags, metadata = archive_metadata(path, item)
        platforms.add(metadata.pop("platform"))
        stem = re.sub(r"[^a-z0-9._-]", "-", path.stem.lower())
        target = (
            registry_prefix.rstrip("/")
            + "/"
            + stem
            + ":v11-"
            + item["source_archive_sha256"][:12]
            + "-"
            + metadata["config_digest"].split(":", 1)[1][:12]
        )
        if inventory_only:
            metadata["candidate_uri"] = target
        else:
            subprocess.run(
                [
                    skopeo,
                    "copy",
                    "--authfile",
                    str(authfile),
                    "docker-archive:" + str(path) + ":@" + str(metadata["archive_index"]),
                    "docker://" + target,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            inspect = subprocess.run(
                [skopeo, "inspect", "--authfile", str(authfile), "docker://" + target], check=True, capture_output=True
            )
            raw = subprocess.run(
                [skopeo, "inspect", "--raw", "--authfile", str(authfile), "docker://" + target],
                check=True,
                capture_output=True,
            )
            remote = json.loads(inspect.stdout)
            if json.loads(raw.stdout)["config"]["digest"] != metadata["config_digest"]:
                raise ValueError("Published image config differs from the source archive")
            digest = remote["Digest"]
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                raise ValueError("Registry did not return a valid immutable image digest")
            metadata["uri"] = target.rsplit(":", 1)[0] + "@" + digest
        for tag in tags:
            if tag in images and images[tag] != metadata:
                raise ValueError("Conflicting source images for alias: " + tag)
            images[tag] = dict(metadata)
            found.add(tag)
    if aliases and set(aliases) - found:
        raise ValueError("Requested image aliases are absent from source admission")
    if len(platforms) != 1:
        raise ValueError("Publish one homogeneous sandbox architecture at a time")
    value = {
        "benchmark_version": "v1.1",
        "image_revision": IMAGE_REVISION,
        "registry_sha256": sha256(RELEASE / "saas_bench/apps.yaml"),
        "platform": platforms.pop(),
        "registry_verified": not inventory_only,
        "images": images,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["image-map", "archives", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--registry-prefix", required=True)
    parser.add_argument("--authfile", type=Path)
    parser.add_argument("--aliases", nargs="+")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--skopeo", default="skopeo")
    parser.add_argument(
        "--auxiliary-manifest", type=Path, help="Separately qualified OCI metadata for SQSH-only database inputs"
    )
    value = publish(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "images": len(value["images"]),
                "platform": value["platform"],
                "registry_verified": value["registry_verified"],
            }
        )
    )


if __name__ == "__main__":
    main()
