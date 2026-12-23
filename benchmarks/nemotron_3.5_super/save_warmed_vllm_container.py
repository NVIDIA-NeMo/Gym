# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Internal startup/cache-transfer helper for sbatch_external_vllm.sh.

The launcher passes this source to Python on each node. Archives are written to
a shared temporary export directory; runtime caches remain container-local.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import BinaryIO


CACHE_ROOT = Path("/opt/flashinfer-autotune-cache")
JIT_WORKSPACE = Path("/opt/flashinfer-warmup-workspace")
VLLM_CACHE_ROOT = Path("/opt/vllm-cache")
CUTE_CACHE_ROOT = Path("/opt/prims-cute-cache")


def wait_for_engines(urls: list[str], timeout: int) -> None:
    """Wait for every API endpoint, including replicas on the same node."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        pending = []
        for url in urls:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"vLLM startup timed out after {timeout}s")
            try:
                with opener.open(f"{url}/health", timeout=min(3, remaining)) as response:
                    if response.status != 200:
                        pending.append(url)
            except (urllib.error.URLError, TimeoutError, OSError):
                pending.append(url)
        if not pending:
            print(f"All {len(urls)} vLLM endpoints are ready", flush=True)
            return
        time.sleep(min(5, max(0, deadline - time.monotonic())))


def autotune_cache_path(root: Path, key: str) -> Path:
    """Resolve legacy configuration keys and per-rank cache filenames safely."""
    if re.fullmatch(r"[0-9a-f]{64}", key):
        return root / key / "autotune_configs.json"
    if re.fullmatch(r"[0-9a-f]{64}/autotune_configs_dp[0-9]+_rank[0-9]+\.json", key):
        return root / key
    raise ValueError(f"Invalid vLLM cache configuration hash or filename: {key!r}")


def autotune_cache_files(root: Path) -> dict[str, Path]:
    """Preserve rank-specific tactics instead of merging different ranks."""
    files = {}
    for path in sorted(root.glob("*/autotune_configs*.json")):
        key = path.parent.name if path.name == "autotune_configs.json" else f"{path.parent.name}/{path.name}"
        files[key] = autotune_cache_path(root, key)
    return files


def validate_cache(config_hash: str, contents: str) -> None:
    """Check the vLLM directory key and reject empty or corrupt cache files."""
    autotune_cache_path(Path(), config_hash)
    data = json.loads(contents)
    if not isinstance(data, dict) or not any(not key.startswith("_") for key in data):
        raise ValueError(f"No autotuning entries in cache {config_hash}")
    if "_metadata" in data and not isinstance(data["_metadata"], dict):
        raise ValueError(f"Invalid autotuning metadata in cache {config_hash}")
    records = data.get("_records", {})
    if not isinstance(records, dict) or any(not isinstance(entries, dict) for entries in records.values()):
        raise ValueError(f"Invalid namespaced autotuning records in cache {config_hash}")


def merge_cache(config_hash: str, existing: str, incoming: str) -> str:
    """Combine validated same-rank caches, retaining the first tactic for shared keys."""
    merged = json.loads(existing)
    incoming_data = json.loads(incoming)
    # P/D roles can share a vLLM config hash while warming different shapes.
    # Only combine tactics from the same environment. Unknown reserved fields
    # must also agree so a future format cannot silently lose its invariants.
    for key in merged.keys() | incoming_data.keys():
        if key.startswith("_") and key not in ("_generation", "_records"):
            if (key in merged) != (key in incoming_data) or merged.get(key) != incoming_data.get(key):
                raise ValueError(f"Replicas produced incompatible cache metadata {key!r} for {config_hash}")

    entries_added = records_added = 0
    for key, value in incoming_data.items():
        if not key.startswith("_") and key not in merged:
            merged[key] = value
            entries_added += 1
    for namespace, records in incoming_data.get("_records", {}).items():
        target = merged.setdefault("_records", {}).setdefault(namespace, {})
        for key, value in records.items():
            if key not in target:
                target[key] = value
                records_added += 1
    if not entries_added and not records_added:
        return existing

    # FlashInfer fingerprints the full JSON document, excluding _generation,
    # using sorted keys and compact separators. Preserve older hash-free files.
    if "_generation" in merged or "_generation" in incoming_data:
        merged.pop("_generation", None)
        merged["_generation"] = hashlib.sha256(
            json.dumps(merged, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    print(
        f"Merged autotuning cache {config_hash}: added {entries_added} tactics and {records_added} namespaced records; "
        "kept first replica's selections for shared keys",
        flush=True,
    )
    return json.dumps(merged, indent=2)


def collect_caches(root: Path, *, allow_empty: bool, allow_empty_autotune: bool = False) -> dict[str, str]:
    """Collect complete cache files after startup, preserving FlashInfer metadata."""
    started_at = (root / ".warmup-start").stat().st_mtime_ns
    caches = {}
    updated = False
    for key, path in autotune_cache_files(root).items():
        contents = path.read_text()
        validate_cache(key, contents)
        caches[key] = contents
        updated |= path.stat().st_mtime_ns >= started_at
    # Re-warming an exported image may reuse every tactic without rewriting
    # its JSON while still compiling missing kernels or creating startup plans.
    if (
        not allow_empty
        and not (allow_empty_autotune and not caches)
        and not updated
        and not (caches and (root / ".baked").is_file())
    ):
        raise ValueError(
            "No autotuning caches were written during startup; check that FlashInfer autotuning is enabled"
        )
    return caches


def install_caches(root: Path, payloads: list[str], *, allow_empty: bool = False) -> None:
    """Install the union of configuration directories from all warmed nodes."""
    caches: dict[str, str] = {}
    for payload in payloads:
        node_caches = json.loads(payload)
        if not isinstance(node_caches, dict):
            raise ValueError("Expected a cache mapping from each node")
        for config_hash, contents in node_caches.items():
            if not isinstance(contents, str):
                raise ValueError(f"Invalid cache contents for {config_hash!r}")
            validate_cache(config_hash, contents)
            if config_hash in caches:
                caches[config_hash] = merge_cache(config_hash, caches[config_hash], contents)
            else:
                caches[config_hash] = contents
    if not caches and not allow_empty:
        raise ValueError("No autotuning caches collected; refusing to export an unwarmed image")
    root.mkdir(parents=True, exist_ok=True)
    for config_hash, contents in caches.items():
        path = autotune_cache_path(root, config_hash)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    (root / ".warmup-start").unlink(missing_ok=True)
    (root / ".baked").write_text("Loaded automatically by sbatch_external_vllm.sh\n")
    print(f"Installed {len(caches)} autotuning configuration caches in {root}", flush=True)


def cute_cache_path(root: Path, name: str) -> Path:
    """Resolve a relative CuTe cache file without escaping the cache directory."""
    if not name or name.startswith("/") or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Invalid CuTe cache path: {name}")
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Invalid CuTe cache path: {name}")
    return path


def cute_cache_files(root: Path) -> list[Path]:
    """Collect persistent CuTe files, excluding locks and atomic-write temporaries."""
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in CuTe cache: {path}")
        parts = path.relative_to(root).parts
        if any(part.startswith("tmp.") or part.endswith((".lock", ".tmp")) or part == ".warmed" for part in parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def flashinfer_cute_path(root: Path, name: str) -> Path:
    """Validate a version/architecture-scoped FlashInfer CuTe cache entry."""
    path = cute_cache_path(root, name)
    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_]+/cached_ops/[A-Za-z0-9_]+_cute_dsl/(meta\.json|[A-Za-z0-9_]+\.o)",
        name,
    ):
        raise ValueError(f"Invalid FlashInfer CuTe cache path: {name}")
    return path


def restore_flashinfer_cute(cache_root: Path, workspace: Path) -> None:
    """Restore baked object/metadata groups before any workers compile kernels."""
    source = cache_root / "flashinfer_cute"
    destination = workspace / ".cache" / "flashinfer"
    for meta in sorted(source.glob("*/*/cached_ops/*/meta.json")):
        relative = str(meta.relative_to(source))
        target = flashinfer_cute_path(destination, relative).parent
        # Replacing metadata while retaining old objects could authorize stale
        # kernels. Replace the whole module as one source/compiler group.
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(meta.parent, target)
    print(f"Restored FlashInfer CuTe modules into {destination}", flush=True)


def dump_warmup(
    cache_root: Path,
    jit_workspace: Path,
    startup_root: Path,
    output: BinaryIO,
    *,
    allow_empty: bool,
    allow_empty_autotune: bool = False,
    cute_root: Path | None = None,
) -> None:
    """Stream tuning results, compiled kernels, and startup plans from one node."""
    caches = json.dumps(
        collect_caches(cache_root, allow_empty=allow_empty, allow_empty_autotune=allow_empty_autotune)
    ).encode()
    with tarfile.open(fileobj=output, mode="w|") as archive:
        entry = tarfile.TarInfo("autotune.json")
        entry.size = len(caches)
        archive.addfile(entry, io.BytesIO(caches))
        # Each worker's workspace includes the FlashInfer version and CUDA arch;
        # custom images also namespace it by the installed source-build hash.
        # Keep loadable libraries, not generated sources, objects, or Ninja state.
        for library in sorted(jit_workspace.glob("**/cached_ops/*/*.so")):
            if library.name != f"{library.parent.name}.so" or library.is_symlink():
                raise ValueError(f"Unexpected FlashInfer library: {library}")
            archive.add(library, arcname=f"jit/{library.name}", recursive=False)
        # FlashInfer's CuTe loader uses .o + meta.json in cached_ops, separately
        # from native .so modules and NVIDIA CuTe's general compiler cache.
        for meta in sorted(jit_workspace.glob("**/cached_ops/*_cute_dsl/meta.json")):
            module = meta.parent
            objects = sorted(module.glob("*.o"))
            if not objects:
                continue
            for path in [meta, *objects]:
                if path.is_symlink():
                    raise ValueError(f"Unexpected symlink in FlashInfer CuTe cache: {path}")
                relative = f"{module.parents[2].name}/{module.parents[1].name}/cached_ops/{module.name}/{path.name}"
                flashinfer_cute_path(Path("/"), relative)
                archive.add(path, arcname=f"flashinfer_cute/{relative}", recursive=False)
        for plan in sorted(startup_root.glob("startup_plan_*.json")):
            archive.add(plan, arcname=f"startup/{plan.name}", recursive=False)
        compile_root = startup_root.parent / "torch_compile_cache"
        for path in sorted(compile_root.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Unexpected symlink in Torch compilation cache: {path}")
            if path.is_file():
                archive.add(path, arcname=f"compile/{path.relative_to(compile_root)}", recursive=False)
        # CuTe's cache contains compiler IR/objects, not FlashInfer cached_ops
        # libraries. Keep its original filenames and layout for CuTe to resolve.
        if cute_root is not None:
            for path in cute_cache_files(cute_root):
                archive.add(path, arcname=f"cute/{path.relative_to(cute_root)}", recursive=False)


def compile_cache_group(name: str) -> str:
    """Identify a complete per-rank cache or a shared Inductor cache file."""
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError(f"Invalid Torch compilation cache path: {name}")
    # AOT mode also writes a hash-level Inductor cache shared by all ranks.
    # Merge its files across nodes so ranks on other nodes retain their kernels;
    # duplicate keys keep the first replica's entry.
    if re.fullmatch(r"torch_aot_compile/[0-9a-f]{64}/inductor_cache/.+", name):
        return name
    match = re.fullmatch(r"((?:[0-9a-f]{10}|torch_aot_compile/[0-9a-f]{64})/rank_[0-9]+_[0-9]+)/.+", name)
    if match is None:
        raise ValueError(f"Invalid Torch compilation cache path: {name}")
    return match[1]


def install_warmup(
    cache_root: Path,
    aot_root: Path,
    startup_root: Path,
    source: BinaryIO,
    *,
    cute_root: Path | None = None,
    allow_empty_autotune: bool = False,
) -> list[Path]:
    """Merge concatenated node archives into one image, including both PD roles."""
    caches = []
    libraries: dict[str, Path] = {}
    plans: dict[str, dict] = {}
    compile_groups: dict[str, int] = {}
    cute_files: set[str] = set()
    flashinfer_cute_metadata: dict[str, bytes] = {}
    flashinfer_cute_objects: set[str] = set()
    compile_root = startup_root.parent / "torch_compile_cache"
    # Each dump is a standalone tar stream. ignore_zeros reads past its end
    # markers into the next node's stream without buffering large libraries.
    with tarfile.open(fileobj=source, mode="r|", ignore_zeros=True) as archive:
        for entry in archive:
            if not entry.isfile():
                raise ValueError(f"Unexpected warmup archive entry: {entry.name}")
            contents = archive.extractfile(entry)
            assert contents is not None
            with contents:
                if entry.name == "autotune.json":
                    caches.append(contents.read().decode())
                elif entry.name.startswith("flashinfer_cute/"):
                    relative = entry.name.removeprefix("flashinfer_cute/")
                    destination = flashinfer_cute_path(cache_root / "flashinfer_cute", relative)
                    group = str(Path(relative).parent)
                    if destination.name == "meta.json":
                        metadata = contents.read()
                        parsed = json.loads(metadata)
                        if not isinstance(parsed, dict) or any(
                            not isinstance(parsed.get(key), str) or not parsed[key]
                            for key in ("arch", "cute_dsl_version", "source_sha256")
                        ):
                            raise ValueError(f"Invalid FlashInfer CuTe metadata: {relative}")
                        if group in flashinfer_cute_metadata:
                            if json.loads(flashinfer_cute_metadata[group]) != parsed:
                                raise ValueError(f"Incompatible FlashInfer CuTe metadata: {group}")
                            continue
                        flashinfer_cute_metadata[group] = metadata
                        shutil.rmtree(destination.parent, ignore_errors=True)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(metadata)
                    else:
                        if group not in flashinfer_cute_metadata:
                            raise ValueError(f"FlashInfer CuTe object has no metadata: {relative}")
                        if relative in flashinfer_cute_objects:
                            continue
                        if entry.size == 0:
                            raise ValueError(f"Empty FlashInfer CuTe object: {relative}")
                        flashinfer_cute_objects.add(relative)
                        with destination.open("wb") as output:
                            shutil.copyfileobj(contents, output)
                elif entry.name.startswith("cute/"):
                    if cute_root is None:
                        raise ValueError("CuTe archive entries require a destination cache directory")
                    relative = entry.name.removeprefix("cute/")
                    destination = cute_cache_path(cute_root, relative)
                    # Compiler cache filenames identify entries. Preserve a
                    # complete file from the first replica for duplicate keys.
                    if relative in cute_files:
                        continue
                    cute_files.add(relative)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("wb") as output:
                        shutil.copyfileobj(contents, output)
                elif entry.name.startswith("compile/"):
                    relative = entry.name.removeprefix("compile/")
                    group = compile_cache_group(relative)
                    # Keep a whole rank's cache from one replica. Mixing its
                    # metadata with another replica's binaries is unsafe.
                    if group not in compile_groups:
                        compile_groups[group] = len(caches)
                        if group != relative:
                            shutil.rmtree(compile_root / group, ignore_errors=True)
                    if compile_groups[group] != len(caches):
                        continue
                    destination = compile_root / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("wb") as output:
                        shutil.copyfileobj(contents, output)
                elif match := re.fullmatch(r"jit/([A-Za-z0-9_][A-Za-z0-9_.-]*)\.so", entry.name):
                    name = match[1]
                    if entry.size == 0:
                        raise ValueError(f"Empty FlashInfer library: {name}")
                    if name in libraries:
                        continue
                    # Package-local AOT modules are resolved before the runtime
                    # JIT workspace, even when HOME or workspace paths change.
                    destination = aot_root / name / f"{name}.so"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("wb") as output:
                        shutil.copyfileobj(contents, output)
                    libraries[name] = destination
                elif match := re.fullmatch(r"startup/startup_plan_([0-9a-f]{16})\.json", entry.name):
                    plan = json.load(contents)
                    if (
                        not isinstance(plan, dict)
                        or plan.get("fingerprint") != match[1]
                        or plan.get("schema") != 1
                        or any(
                            type(plan.get(key)) is not int or plan[key] <= 0
                            for key in ("kv_cache_memory_bytes", "free_memory_baseline")
                        )
                    ):
                        raise ValueError(f"Invalid startup plan: {entry.name}")
                    # Keep one complete plan per fingerprint. Prefer the smaller
                    # allocation if replicas measured different memory usage;
                    # vLLM still checks its recorded free-memory baseline.
                    previous = plans.get(match[1])
                    if previous is None or plan["kv_cache_memory_bytes"] < previous["kv_cache_memory_bytes"]:
                        plans[match[1]] = plan
                else:
                    raise ValueError(f"Unexpected warmup archive entry: {entry.name}")
    for fingerprint, plan in plans.items():
        startup_root.mkdir(parents=True, exist_ok=True)
        (startup_root / f"startup_plan_{fingerprint}.json").write_text(json.dumps(plan))
    # Some kernels select their own tactics and produce no FlashInfer tuning
    # JSON. Opting out of that requirement must still export warmed artifacts.
    install_caches(
        cache_root,
        caches,
        allow_empty=allow_empty_autotune
        and bool(libraries or plans or compile_groups or cute_files or flashinfer_cute_objects),
    )
    if cute_root is not None and cute_cache_files(cute_root):
        (cache_root / ".cute-cache-baked").write_text("Loaded automatically by sbatch_external_vllm.sh\n")
    if plans:
        (cache_root / ".startup-plans-baked").write_text("Loaded automatically by sbatch_external_vllm.sh\n")
    print(f"Installed {len(libraries)} FlashInfer JIT modules and {len(plans)} startup plans", flush=True)
    print(f"Installed {len(compile_groups)} Torch cache groups (rank caches and shared Inductor files)", flush=True)
    print(f"Installed {len(cute_files)} CuTe-DSL cache files", flush=True)
    return list(libraries.values())


def verify_libraries(libraries: list[Path]) -> None:
    """Require baked libraries to resolve through AOT and load without compiling."""
    os.environ["FLASHINFER_DISABLE_JIT"] = "1"
    import tvm_ffi
    from flashinfer.jit import env as jit_env

    for library in libraries:
        if jit_env.get_aot_path(library.stem) != library:
            raise ValueError(f"FlashInfer does not resolve baked module: {library}")
        tvm_ffi.load_module(str(library))
        print(f"Verified baked FlashInfer module: {library.stem}", flush=True)


def write_manifest(
    cache_root: Path,
    aot_root: Path,
    startup_root: Path,
    libraries: list[Path],
    *,
    cute_root: Path | None = None,
    allow_empty_autotune: bool = False,
) -> None:
    """Record what was baked so later jobs can identify and check the actual image."""
    path = cache_root / "warmed-manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    names = set(previous.get("jit_modules", {})) | {library.stem for library in libraries}
    manifest = {
        "schema": 1,
        "build_id": uuid.uuid4().hex,
        "allow_empty_autotune": allow_empty_autotune,
        "autotune": {
            key: hashlib.sha256(cache.read_bytes()).hexdigest()
            for key, cache in autotune_cache_files(cache_root).items()
        },
        "startup_plans": {
            plan.name: hashlib.sha256(plan.read_bytes()).hexdigest()
            for plan in sorted(startup_root.glob("startup_plan_*.json"))
        },
        "jit_modules": {name: (aot_root / name / f"{name}.so").stat().st_size for name in sorted(names)},
        "torch_compile_files": {
            str(path.relative_to(startup_root.parent / "torch_compile_cache")): path.stat().st_size
            for path in sorted((startup_root.parent / "torch_compile_cache").rglob("*"))
            if path.is_file()
        },
        "flashinfer_cute_files": {
            str(path.relative_to(cache_root / "flashinfer_cute")): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in cute_cache_files(cache_root / "flashinfer_cute")
        },
        "cute_files": {
            str(path.relative_to(cute_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in cute_cache_files(cute_root)
        }
        if cute_root is not None
        else {},
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def inspect_manifest(
    cache_root: Path, aot_root: Path, startup_root: Path, *, cute_root: Path | None = None
) -> list[Path]:
    """Check baked artifacts before startup, without loading CUDA or compiling."""
    manifest = json.loads((cache_root / "warmed-manifest.json").read_text())
    has_artifacts = any(
        manifest.get(key)
        for key in ("startup_plans", "jit_modules", "torch_compile_files", "flashinfer_cute_files", "cute_files")
    )
    if (
        manifest.get("schema") != 1
        or not isinstance(manifest.get("autotune"), dict)
        or (not manifest["autotune"] and not (manifest.get("allow_empty_autotune") is True and has_artifacts))
    ):
        raise ValueError("Invalid warmed-container manifest; rebuild with SAVE_WARMED_CONTAINER")
    for name, digest in manifest["autotune"].items():
        path = autotune_cache_path(cache_root, name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baked autotune cache missing or changed: {path}")
    for name, digest in manifest["startup_plans"].items():
        if not re.fullmatch(r"startup_plan_[0-9a-f]{16}\.json", name):
            raise ValueError(f"Invalid baked startup-plan name: {name}")
        path = startup_root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baked startup plan missing or changed: {path}")
    libraries = []
    for name, size in manifest["jit_modules"].items():
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid baked module name: {name}")
        path = aot_root / name / f"{name}.so"
        if size <= 0 or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Baked FlashInfer module missing or changed: {path}")
        libraries.append(path)
    compile_files = manifest.get("torch_compile_files", {})
    for name, size in compile_files.items():
        compile_cache_group(name)
        path = startup_root.parent / "torch_compile_cache" / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Baked Torch compilation cache missing or changed: {path}")
    for name, digest in manifest.get("flashinfer_cute_files", {}).items():
        path = flashinfer_cute_path(cache_root / "flashinfer_cute", name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baked FlashInfer CuTe cache missing or changed: {path}")
    cute_files = manifest.get("cute_files", {})
    if cute_files and cute_root is None:
        raise ValueError("Manifest contains CuTe cache files but no cache directory was provided")
    for name, digest in cute_files.items():
        path = cute_cache_path(cute_root, name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Baked CuTe cache missing or changed: {path}")
    print(
        f"Warmed image build={manifest['build_id']}: {len(manifest['autotune'])} autotune caches, "
        f"{len(manifest['startup_plans'])} startup plans, {len(libraries)} baked JIT modules, "
        f"{len(compile_files)} Torch compilation files, {len(cute_files)} CuTe-DSL files",
        flush=True,
    )
    print(f"Baked autotune hashes: {', '.join(sorted(manifest['autotune']))}", flush=True)
    print(f"Baked startup plans: {', '.join(sorted(manifest['startup_plans']))}", flush=True)
    print(f"Baked JIT modules: {', '.join(sorted(manifest['jit_modules']))}", flush=True)
    return libraries


def main() -> None:
    """Run the requested readiness or cache-transfer operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    wait = commands.add_parser("wait")
    wait.add_argument("--timeout", type=int, required=True)
    wait.add_argument("urls", nargs="+")
    dump = commands.add_parser("dump")
    dump.add_argument("--allow-empty", action="store_true")
    dump.add_argument("--output", type=Path, required=True, help="Archive to append to; writers must run sequentially")
    install = commands.add_parser("install")
    install.add_argument("--input", type=Path, required=True, help="Archive containing all nodes' warmup artifacts")
    for command in (dump, install):
        command.add_argument(
            "--allow-empty-autotune",
            action="store_true",
            help="Allow kernels without FlashInfer tuning JSON; installation still requires warmed artifacts",
        )
    commands.add_parser("restore")
    commands.add_parser("inspect")
    commands.add_parser("verify")
    args = parser.parse_args()
    if args.command == "wait":
        wait_for_engines(args.urls, args.timeout)
    elif args.command == "restore":
        restore_flashinfer_cute(CACHE_ROOT, Path(os.environ.get("FLASHINFER_WORKSPACE_BASE", str(Path.home()))))
    elif args.command == "dump":
        with args.output.open("ab") as output:
            dump_warmup(
                CACHE_ROOT,
                JIT_WORKSPACE,
                VLLM_CACHE_ROOT / "startup_plan",
                output,
                allow_empty=args.allow_empty,
                allow_empty_autotune=args.allow_empty_autotune,
                cute_root=CUTE_CACHE_ROOT,
            )
        print(f"Appended warmup artifacts to {args.output}", flush=True)
    elif args.command == "install":
        from flashinfer.jit import env as jit_env

        with args.input.open("rb") as source:
            libraries = install_warmup(
                CACHE_ROOT,
                jit_env.FLASHINFER_AOT_DIR,
                VLLM_CACHE_ROOT / "startup_plan",
                source,
                cute_root=CUTE_CACHE_ROOT,
                allow_empty_autotune=args.allow_empty_autotune,
            )
        verify_libraries(libraries)
        write_manifest(
            CACHE_ROOT,
            jit_env.FLASHINFER_AOT_DIR,
            VLLM_CACHE_ROOT / "startup_plan",
            libraries,
            cute_root=CUTE_CACHE_ROOT,
            allow_empty_autotune=args.allow_empty_autotune,
        )
        # All collected libraries now live in the package. Leave no disposable
        # compilation workspace (or object files) in the exported image.
        shutil.rmtree(JIT_WORKSPACE, ignore_errors=True)
    else:
        # Locating the package does not import FlashInfer/PyTorch or initialize
        # CUDA. Normal serving jobs only perform cheap file checks here.
        spec = importlib.util.find_spec("flashinfer")
        if spec is None or spec.origin is None:
            raise RuntimeError("Warmed image is missing the FlashInfer Python package")
        aot_root = Path(spec.origin).parent / "data" / "aot"
        libraries = inspect_manifest(CACHE_ROOT, aot_root, VLLM_CACHE_ROOT / "startup_plan", cute_root=CUTE_CACHE_ROOT)
        if args.command == "verify":
            verify_libraries(libraries)


if __name__ == "__main__":
    main()
