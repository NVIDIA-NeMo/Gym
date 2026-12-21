# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify Mercor's public release and prepare task folders and Gym rows without building images."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import tomlkit
import yaml

from nemo_gym.data.tasks.harbor import HarborTask, HarborTaskConfig, content_hash, materialize_task


BENCHMARK = Path(__file__).resolve().parent
DATA = BENCHMARK / "data"
TASKSET = "apex_agents_pro"
REPO = "mercor/apex-agents-pro"
REVISION = "bf0de4575ba21dd0e51eeac45e23d194b9fc9012"
MANIFEST_SHA256 = "aada5070a81b2d406b81a3347a705a0e5963c8cad8e78abd1beb7c104e0b1bbe"
TASK_COUNT = 100


def _fetch() -> Path:
    # The Hub's file listing can be truncated for this release (>100,000 files).
    # Fetch one exact tree and its LFS objects, retaining the checkout for both presets.
    cache = DATA / REVISION
    if not cache.exists():
        if not shutil.which("git-lfs"):
            raise RuntimeError("Install Git LFS or pass --source with a complete, hydrated checkout")
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            repo = Path(tmp) / "source"
            repo.mkdir()
            for args in (
                ["init", "--quiet"],
                ["remote", "add", "origin", f"https://huggingface.co/datasets/{REPO}"],
                ["lfs", "install", "--local", "--skip-repo", "--skip-smudge"],
                ["fetch", "--depth=1", "origin", REVISION],
                ["checkout", "--detach", REVISION],
                ["lfs", "pull"],
            ):
                subprocess.run(["git", *args], cwd=repo, check=True)
            repo.rename(cache)
    return cache


def _manifest(source: Path) -> dict[str, str]:
    raw = (source / "dataset.toml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"dataset.toml does not match {REPO}@{REVISION}")
    manifest = tomllib.loads(raw.decode())
    tasks = {entry["name"].removeprefix("mercor/"): entry["digest"] for entry in manifest["tasks"]}
    if len(tasks) != TASK_COUNT or set(tasks) != {p.name for p in source.glob("task-*") if p.is_dir()}:
        raise ValueError(f"Expected exactly the {TASK_COUNT} published task folders")
    return tasks


def _docker(environment: Path) -> None:
    # Gym's Docker provider runs one container. Keep the upstream app installation,
    # seeds and service users, and bring in the workspace and the agent's Python env.
    main = environment / "Dockerfile"
    base, rest = main.read_text().split("\n", 1)
    apps = (environment / "apps/Dockerfile").read_text()
    # The agent reads the clock file. The app launcher must start with the real
    # clock so it can calculate an independent offset for each service.
    clock = next(line for line in rest.splitlines() if line.startswith("ENV FAKETIME_TIMESTAMP_FILE="))
    main.write_text(
        f"{base} AS workspace\n{rest}\n{apps}\n"
        "COPY --from=workspace /filesystem/ /filesystem/\n"
        "COPY --from=workspace /app/.venv/ /app/.venv/\n"
        "RUN mkdir -p /run/apps\n"
        f"{clock}\n"
        "WORKDIR /filesystem\n"
        'ENTRYPOINT ["/usr/bin/env", "-u", "FAKETIME_TIMESTAMP_FILE", "/app/start.sh"]\n'
    )
    (environment / "docker-compose.yaml").unlink()


def _opensandbox(environment: Path, config: HarborTaskConfig) -> None:
    # Gym forwards only the named service's ports to its peer. The apps own the
    # listeners, so main needs to join apps for localhost MCP URLs to work.
    path = environment / "docker-compose.yaml"
    compose = yaml.safe_load(path.read_text())
    main, apps = (compose["services"][name] for name in ("main", "apps"))
    del apps["network_mode"]
    main["network_mode"] = "service:apps"
    apps["expose"] = sorted(str(urlsplit(server.url or "").port) for server in config.environment.mcp_servers)
    apps["cpus"] = config.environment.cpus
    apps["mem_limit"] = f"{config.environment.memory_mb}m"
    path.write_text(yaml.safe_dump(compose, sort_keys=False))


def _adapt(folder: Path, backend: str) -> HarborTask:
    path = folder / "task.toml"
    spec = tomlkit.parse(path.read_text())
    if spec["task"]["name"] != f"mercor/{folder.name}" or spec["verifier"]["environment_mode"] != "separate":
        raise ValueError(f"Unexpected task identity or verifier mode in {path}")
    # Mercor applies --agent-timeout-multiplier 2 for the six-hour run.
    spec["agent"]["timeout_sec"] *= 2
    env = spec["verifier"]["env"]
    del env["ANTHROPIC_API_KEY"], env["OPENROUTER_API_KEY"]
    env["APEX_JUDGE_API_KEY"] = "${APEX_JUDGE_API_KEY}"
    env["APEX_JUDGE_BASE_URL"] = "${APEX_JUDGE_BASE_URL:-https://openrouter.ai/api/v1}"
    if backend == "docker":
        for entry in [*spec["artifacts"], *spec["verifier"].get("collect", [])]:
            if isinstance(entry, dict) and entry.get("service") == "apps":
                entry["service"] = "main"
        _docker(folder / "environment")
    path.write_text(tomlkit.dumps(spec))
    config = HarborTaskConfig.model_validate(tomllib.loads(path.read_text()))
    if backend == "opensandbox":
        _opensandbox(folder / "environment", config)

    tests = folder / "tests"
    (tests / "test.sh").rename(tests / "mercor.sh")
    shutil.copyfile(BENCHMARK / "test.sh", tests / "test.sh")
    shutil.copyfile(BENCHMARK / "score.py", tests / "bin/apex_score.py")

    # load_task requires already built images. Materialization only needs the
    # instruction, time budget, ID and digest. Gym resolves images at eval prepare.
    digest = content_hash(folder)
    return HarborTask(
        path=folder,
        task_id=folder.name,
        config=config,
        instruction=(folder / "instruction.md").read_text(),
        digest=digest,
        folder_digest=digest,
        image=None,
        workdir=None,
        env={},
        user=None,
    )


def _prepare_task(source: Path, folder: Path, expected: str, backend: str) -> str:
    shutil.copytree(source, folder, symlinks=True, copy_function=shutil.copy)
    if f"sha256:{content_hash(folder)}" != expected:
        raise ValueError(f"{folder.name} does not match {expected}. Check the revision and run git lfs pull")
    task = _adapt(folder, backend)
    row = materialize_task(task, TASKSET).model_dump(mode="json", exclude_unset=True)
    return json.dumps(row | {"task_source": TASKSET}) + "\n"


def prepare(source: Path, *, backend: str, output: Path = DATA) -> Path:
    """Publish a complete verified taskset and JSONL together, leaving the source untouched."""
    if backend not in ("docker", "opensandbox"):
        raise ValueError(f"Unsupported backend {backend!r}")
    tasks = _manifest(source)
    output.mkdir(parents=True, exist_ok=True)
    target = output / backend
    rows_name = f"{TASKSET}.jsonl"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp) / "prepared"
        root = staging / TASKSET
        root.mkdir(parents=True)
        (root / "dataset.toml").write_text(
            f'[gym]\nname = "{TASKSET}"\ntype = "benchmark"\nlicense = "Creative Commons Attribution 4.0 International"\n'
            "verified = false\n\n[gym.defaults]\nnum_repeats = 4\n"
        )
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(_prepare_task, source / name, root / name, expected, backend)
                for name, expected in sorted(tasks.items())
            ]
            (staging / rows_name).write_text("".join(future.result() for future in futures))
        (staging / "source.json").write_text(
            json.dumps(
                {"repo": REPO, "revision": REVISION, "dataset_sha256": MANIFEST_SHA256, "tasks": tasks}, indent=2
            )
            + "\n"
        )
        if target.exists():
            target.rename(Path(tmp) / "previous")
        staging.rename(target)
    return target / rows_name


def main() -> None:
    """Prepare all tasks for one sandbox provider."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Hydrated, pinned dataset checkout (offline)")
    parser.add_argument("--backend", choices=("docker", "opensandbox"), default="docker")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    rows = prepare(args.source or _fetch(), backend=args.backend)
    print(f"Verified and prepared {TASK_COUNT} tasks in {rows.parent / TASKSET} and {rows}")


if __name__ == "__main__":
    main()
