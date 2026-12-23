# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock
from urllib.error import URLError

import pytest


@pytest.fixture
def helper() -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "benchmarks/nemotron_3.5_super/save_warmed_vllm_container.py"
    spec = importlib.util.spec_from_file_location("save_warmed_vllm_container", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_waits_for_all_replicas(helper: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    response = MagicMock()
    response.__enter__.return_value.status = 200
    opener = MagicMock()
    opener.open.side_effect = [response, URLError("still loading"), response, response]
    monkeypatch.setattr(helper.urllib.request, "build_opener", lambda *args: opener)
    monkeypatch.setattr(helper.time, "sleep", lambda seconds: None)
    helper.wait_for_engines(["http://node:8001", "http://node:8002"], 10)
    assert [call.args[0] for call in opener.open.call_args_list] == [
        "http://node:8001/health",
        "http://node:8002/health",
        "http://node:8001/health",
        "http://node:8002/health",
    ]


def test_readiness_timeout(helper: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(helper.time, "monotonic", iter([0, 11]).__next__)
    with pytest.raises(TimeoutError, match="startup timed out"):
        helper.wait_for_engines(["http://node:8001"], 10)


def test_collect_requires_current_warmup(helper: ModuleType, tmp_path: Path) -> None:
    marker = tmp_path / ".warmup-start"
    marker.touch()
    os.utime(marker, (100, 100))
    directory = tmp_path / ("a" * 64)
    directory.mkdir()
    path = directory / "autotune_configs.json"
    contents = json.dumps({"_metadata": {"gpu": "GB200"}, "ssu|shape": ["runner", 1]})
    path.write_text(contents)
    os.utime(path, (90, 90))
    with pytest.raises(ValueError, match="No autotuning caches were written"):
        helper.collect_caches(tmp_path, allow_empty=False)
    os.utime(path, (110, 110))
    assert helper.collect_caches(tmp_path, allow_empty=False) == {"a" * 64: contents}


def test_rewarming_baked_image_accepts_reused_autotuning(helper: ModuleType, tmp_path: Path) -> None:
    (tmp_path / ".warmup-start").touch()
    (tmp_path / ".baked").touch()
    directory = tmp_path / ("a" * 64)
    directory.mkdir()
    path = directory / "autotune_configs.json"
    path.write_text('{"cached-tactic": 1}')
    os.utime(path, (1, 1))
    assert helper.collect_caches(tmp_path, allow_empty=False) == {"a" * 64: '{"cached-tactic": 1}'}
    path.unlink()
    with pytest.raises(ValueError, match="No autotuning caches"):
        helper.collect_caches(tmp_path, allow_empty=False)


def test_headless_node_may_have_no_cache(helper: ModuleType, tmp_path: Path) -> None:
    (tmp_path / ".warmup-start").touch()
    assert helper.collect_caches(tmp_path, allow_empty=True) == {}
    with pytest.raises(ValueError, match="No autotuning caches"):
        helper.collect_caches(tmp_path, allow_empty=False)


def test_allow_empty_autotune_does_not_accept_stale_or_invalid_caches(helper: ModuleType, tmp_path: Path) -> None:
    (tmp_path / ".warmup-start").touch()
    directory = tmp_path / ("a" * 64)
    directory.mkdir()
    path = directory / "autotune_configs.json"
    path.write_text('{"tactic": 1}')
    os.utime(path, (1, 1))
    with pytest.raises(ValueError, match="No autotuning caches were written"):
        helper.collect_caches(tmp_path, allow_empty=False, allow_empty_autotune=True)
    path.write_text("{}")
    with pytest.raises(ValueError, match="No autotuning entries"):
        helper.collect_caches(tmp_path, allow_empty=False, allow_empty_autotune=True)
    with pytest.raises(ValueError, match="No autotuning entries"):
        helper.install_caches(tmp_path, [json.dumps({"a" * 64: "{}"})], allow_empty=True)


def test_empty_autotune_cli_roundtrip_requires_opt_in_and_verifies_artifacts(
    helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache, jit, vllm, aot = (tmp_path / name for name in ("cache", "jit", "vllm", "aot"))
    cache.mkdir()
    (cache / ".warmup-start").touch()
    library = jit / "version/90/cached_ops/fused_moe_90/fused_moe_90.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"compiled library")
    for name, path in (("CACHE_ROOT", cache), ("JIT_WORKSPACE", jit), ("VLLM_CACHE_ROOT", vllm)):
        monkeypatch.setattr(helper, name, path)
    monkeypatch.setattr(helper, "CUTE_CACHE_ROOT", tmp_path / "cute")
    archive = tmp_path / "caches.tar"
    monkeypatch.setattr(sys, "argv", ["helper", "dump", "--output", str(archive)])
    with pytest.raises(ValueError, match="No autotuning caches were written"):
        helper.main()
    monkeypatch.setattr(sys, "argv", ["helper", "dump", "--output", str(archive), "--allow-empty-autotune"])
    helper.main()

    target = tmp_path / "installed"
    monkeypatch.setattr(helper, "CACHE_ROOT", target)
    jit_env = MagicMock(FLASHINFER_AOT_DIR=aot)
    jit_env.get_aot_path.side_effect = lambda name: aot / name / f"{name}.so"
    monkeypatch.setitem(sys.modules, "flashinfer", ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.jit", MagicMock(env=jit_env))
    loader = MagicMock()
    monkeypatch.setitem(sys.modules, "tvm_ffi", loader)
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "0")
    monkeypatch.setattr(sys, "argv", ["helper", "install", "--input", str(archive)])
    with pytest.raises(ValueError, match="No autotuning caches collected"):
        helper.main()
    assert not (target / "warmed-manifest.json").exists()
    monkeypatch.setattr(sys, "argv", ["helper", "install", "--input", str(archive), "--allow-empty-autotune"])
    helper.main()

    installed_library = aot / "fused_moe_90/fused_moe_90.so"
    assert installed_library.read_bytes() == b"compiled library"
    loader.load_module.assert_called_once_with(str(installed_library))
    manifest_path = target / "warmed-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["autotune"] == {}
    assert manifest["allow_empty_autotune"] is True
    assert helper.inspect_manifest(target, aot, vllm / "startup_plan") == [installed_library]
    del manifest["allow_empty_autotune"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid warmed-container manifest"):
        helper.inspect_manifest(target, aot, vllm / "startup_plan")
    manifest["allow_empty_autotune"] = True
    manifest_path.write_text(json.dumps(manifest))
    installed_library.unlink()
    with pytest.raises(ValueError, match="Baked FlashInfer module missing or changed"):
        helper.inspect_manifest(target, aot, vllm / "startup_plan")


def test_allow_empty_autotune_still_rejects_export_without_artifacts(helper: ModuleType, tmp_path: Path) -> None:
    (tmp_path / ".warmup-start").touch()
    stream = io.BytesIO()
    helper.dump_warmup(
        tmp_path, tmp_path / "jit", tmp_path / "startup", stream, allow_empty=False, allow_empty_autotune=True
    )
    stream.seek(0)
    with pytest.raises(ValueError, match="No autotuning caches collected"):
        helper.install_warmup(tmp_path, tmp_path / "aot", tmp_path / "startup", stream, allow_empty_autotune=True)
    assert not (tmp_path / ".baked").exists()
    helper.write_manifest(tmp_path, tmp_path / "aot", tmp_path / "startup", [], allow_empty_autotune=True)
    with pytest.raises(ValueError, match="Invalid warmed-container manifest"):
        helper.inspect_manifest(tmp_path, tmp_path / "aot", tmp_path / "startup")


def test_ranked_autotune_caches_survive_export_install_and_verification(helper: ModuleType, tmp_path: Path) -> None:
    cache = tmp_path / "source"
    config = cache / ("a" * 64)
    config.mkdir(parents=True)
    (cache / ".warmup-start").touch()
    expected = {}
    for rank in range(4):
        filename = f"autotune_configs_dp{rank}_rank{rank}.json"
        contents = json.dumps({f"expert-rank-{rank}": ["prims", rank]})
        (config / filename).write_text(contents)
        expected[f"{'a' * 64}/{filename}"] = contents
    assert helper.collect_caches(cache, allow_empty=False) == expected
    stream = io.BytesIO()
    helper.dump_warmup(cache, tmp_path / "jit", tmp_path / "startup", stream, allow_empty=False)
    stream.seek(0)
    target, aot, startup = (tmp_path / name for name in ("target", "aot", "startup"))
    assert helper.install_warmup(target, aot, startup, stream) == []
    for key, contents in expected.items():
        assert (target / key).read_text() == contents
    assert not (target / ("a" * 64) / "autotune_configs.json").exists()
    helper.write_manifest(target, aot, startup, [])
    assert helper.inspect_manifest(target, aot, startup) == []
    (target / next(iter(expected))).write_text('{"changed": true}')
    with pytest.raises(ValueError, match="missing or changed"):
        helper.inspect_manifest(target, aot, startup)


@pytest.mark.parametrize(
    "suffix", ["../outside.json", "autotune_configs_dp0_rank0.json/../../outside", "autotune_configs_dpX_rank0.json"]
)
def test_ranked_cache_paths_are_validated(helper: ModuleType, tmp_path: Path, suffix: str) -> None:
    with pytest.raises(ValueError, match="Invalid vLLM cache"):
        helper.install_caches(tmp_path, [json.dumps({f"{'a' * 64}/{suffix}": '{"op": 1}'})])


def test_cli_transfers_node_archives_through_file(
    helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = tmp_path / "shared export" / "caches.tar"
    archive.parent.mkdir()
    for config in ("a" * 64, "b" * 64):
        cache = tmp_path / config
        (cache / config).mkdir(parents=True)
        (cache / ".warmup-start").touch()
        (cache / config / "autotune_configs.json").write_text('{"tactic": 1}')
        monkeypatch.setattr(helper, "CACHE_ROOT", cache)
        monkeypatch.setattr(helper, "JIT_WORKSPACE", tmp_path / "jit")
        monkeypatch.setattr(helper, "VLLM_CACHE_ROOT", tmp_path / "vllm")
        monkeypatch.setattr(helper, "CUTE_CACHE_ROOT", tmp_path / "cute")
        monkeypatch.setattr(sys, "argv", ["helper", "dump", "--output", str(archive)])
        print("Unrelated launcher output must not enter the archive")
        helper.main()
    with tarfile.open(archive, ignore_zeros=True) as contents:
        assert contents.getnames() == ["autotune.json", "autotune.json"]
    target = tmp_path / "installed"
    monkeypatch.setattr(helper, "CACHE_ROOT", target)
    monkeypatch.setitem(sys.modules, "flashinfer", ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.jit", MagicMock(env=MagicMock(FLASHINFER_AOT_DIR=tmp_path / "aot")))
    monkeypatch.setitem(sys.modules, "tvm_ffi", MagicMock())
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "0")
    monkeypatch.setattr(sys, "stdin", io.StringIO("Not an archive"))
    monkeypatch.setattr(sys, "argv", ["helper", "install", "--input", str(archive)])
    helper.main()
    for config in ("a" * 64, "b" * 64):
        assert (target / config / "autotune_configs.json").read_text() == '{"tactic": 1}'
    assert (target / "warmed-manifest.json").is_file()
    assert capsys.readouterr().out.count("Appended warmup artifacts") == 2


def test_install_combines_roles_and_preserves_complete_files(helper: ModuleType, tmp_path: Path) -> None:
    prefill = json.dumps({"_metadata": {"gpu": "GB200"}, "prefill|shape": ["runner", 1]})
    decode = json.dumps({"_metadata": {"gpu": "GB200"}, "decode|shape": ["runner", 2]})
    another_replica = json.dumps({"_metadata": {"gpu": "GB200"}, "prefill|shape": ["runner", 3]})
    helper.install_caches(
        tmp_path,
        [json.dumps({"a" * 64: prefill}), json.dumps({"b" * 64: decode}), json.dumps({"a" * 64: another_replica})],
    )
    assert (tmp_path / ("a" * 64) / "autotune_configs.json").read_text() == prefill
    assert (tmp_path / ("b" * 64) / "autotune_configs.json").read_text() == decode
    assert (tmp_path / ".baked").is_file()


@pytest.mark.parametrize(
    "contents",
    [
        "{}",
        '{"_metadata": {}}',
        "[]",
        "invalid json",
        '{"_metadata": [], "op": 1}',
        '{"_records": [], "op": 1}',
        '{"_records": {"moe": []}, "op": 1}',
    ],
)
def test_rejects_invalid_cache(helper: ModuleType, tmp_path: Path, contents: str) -> None:
    with pytest.raises(ValueError):
        helper.install_caches(tmp_path, [json.dumps({"a" * 64: contents})])
    assert not (tmp_path / ".baked").exists()


def test_rejects_path_traversal_and_empty_collection(helper: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid vLLM cache configuration hash"):
        helper.install_caches(tmp_path, [json.dumps({"../outside": '{"op": 1}'})])
    with pytest.raises(ValueError, match="No autotuning caches collected"):
        helper.install_caches(tmp_path, ["{}"])


@pytest.mark.parametrize("ranked", [False, True])
def test_archive_merges_prefill_and_decode_entries_for_same_config(
    helper: ModuleType, tmp_path: Path, ranked: bool
) -> None:
    stream = io.BytesIO()
    filename = "autotune_configs_dp0_rank0.json" if ranked else "autotune_configs.json"
    metadata = {"gpu": "GB300", "flashinfer_version": "0.7.0.post1", "cuda_version": "13.0"}
    for role, tactic in (("prefill", 1), ("decode", 2)):
        root = tmp_path / role
        cache = root / "autotune"
        config = cache / ("a" * 64)
        config.mkdir(parents=True)
        (cache / ".warmup-start").touch()
        data = {
            "_metadata": metadata,
            "shared|shape": ["runner", tactic, {"cold_l2": True}],
            f"{role}|shape": ["runner", tactic],
            "_records": {"moe": {role: {"tactic": tactic}, "shared": {"tactic": tactic}}},
        }
        data["_generation"] = hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        (config / filename).write_text(json.dumps(data))
        helper.dump_warmup(cache, root / "jit", root / "startup", stream, allow_empty=False)
    stream.seek(0)
    target, aot, startup = (tmp_path / name for name in ("target", "aot", "startup"))
    assert helper.install_warmup(target, aot, startup, stream) == []
    merged = json.loads((target / ("a" * 64) / filename).read_text())
    assert merged["_metadata"] == metadata
    assert merged["prefill|shape"] == ["runner", 1]
    assert merged["decode|shape"] == ["runner", 2]
    assert merged["shared|shape"] == ["runner", 1, {"cold_l2": True}]
    assert merged["_records"] == {"moe": {"prefill": {"tactic": 1}, "decode": {"tactic": 2}, "shared": {"tactic": 1}}}
    generation = merged.pop("_generation")
    assert generation == hashlib.sha256(json.dumps(merged, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (target / ".baked").is_file()
    helper.write_manifest(target, aot, startup, [])
    assert helper.inspect_manifest(target, aot, startup) == []


def test_merge_preserves_legacy_format_and_first_tactic(helper: ModuleType, tmp_path: Path) -> None:
    helper.install_caches(
        tmp_path,
        [json.dumps({"a" * 64: '{"op1": 1}'}), json.dumps({"a" * 64: '{"op1": 2, "op2": 2}'})],
    )
    assert json.loads((tmp_path / ("a" * 64) / "autotune_configs.json").read_text()) == {"op1": 1, "op2": 2}


def test_merge_includes_namespaced_records_when_tactic_keys_match(helper: ModuleType, tmp_path: Path) -> None:
    helper.install_caches(
        tmp_path,
        [
            json.dumps({"a" * 64: json.dumps({"op": 1, "_records": records})})
            for records in ({"moe": {"prefill": 1}}, {"moe": {"decode": 2}, "gemm": {"decode": 3}})
        ],
    )
    merged = json.loads((tmp_path / ("a" * 64) / "autotune_configs.json").read_text())
    assert merged == {"op": 1, "_records": {"moe": {"prefill": 1, "decode": 2}, "gemm": {"decode": 3}}}


@pytest.mark.parametrize(
    ("existing_metadata", "incoming_metadata"),
    [
        ({"_metadata": {"gpu": "GB200"}}, {"_metadata": {"gpu": "GB300"}}),
        ({"_metadata": {"flashinfer_version": "0.7.0"}}, {"_metadata": {"flashinfer_version": "0.7.5"}}),
        ({"_metadata": {"gpu": "GB200"}}, {}),
        ({"_schema": 1}, {"_schema": 2}),
    ],
)
def test_rejects_incompatible_replica_metadata(
    helper: ModuleType, tmp_path: Path, existing_metadata: dict, incoming_metadata: dict
) -> None:
    (tmp_path / ".warmup-start").touch()
    payloads = [
        json.dumps({"a" * 64: json.dumps({**metadata, "op": 1})})
        for metadata in (existing_metadata, incoming_metadata)
    ]
    with pytest.raises(ValueError, match="incompatible cache metadata"):
        helper.install_caches(tmp_path, payloads)
    assert (tmp_path / ".warmup-start").is_file()
    assert not (tmp_path / ".baked").exists()
    assert not (tmp_path / ("a" * 64)).exists()


def test_warmup_archive_merges_kernels_and_startup_plans_from_all_nodes(helper: ModuleType, tmp_path: Path) -> None:
    stream = io.BytesIO()
    checkpoint = "checkpointing_ssu_s_f32_i_bf16_dt_bf16_w_bf16_a_f32_si_i32_d_64_ds_128_np_6_mw_16_hpg_16_ng_2"
    materialize = "replayssm_materialize_s_f32_i_bf16_a_f32_d_64_ds_128_hpg_16_mw_16_pr_0"
    for node, module in enumerate((checkpoint, materialize)):
        root = tmp_path / str(node)
        cache = root / "autotune"
        cache.mkdir(parents=True)
        (cache / ".warmup-start").touch()
        config = cache / (str(node) * 64)
        config.mkdir()
        (config / "autotune_configs.json").write_text(json.dumps({f"role-{node}": 1}))
        # Include the custom-image build namespace and GPU architecture.
        directory = (
            root / "jit" / "flashinfer-builds" / "build-hash" / ".cache/flashinfer/0.7.0/100a/cached_ops" / module
        )
        directory.mkdir(parents=True)
        (directory / f"{module}.so").write_bytes(b"compiled-" + bytes([node]))
        (directory / "kernel.cuda.o").write_bytes(b"do not export object files")
        startup = root / "startup"
        startup.mkdir()
        for fingerprint in (str(node) * 16, "a" * 16):
            (startup / f"startup_plan_{fingerprint}.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "fingerprint": fingerprint,
                        "kv_cache_memory_bytes": 1000 - node,
                        "free_memory_baseline": 2000 + node,
                    }
                )
            )
        helper.dump_warmup(cache, root / "jit", startup, stream, allow_empty=False)

    stream.seek(0)
    target = tmp_path / "image"
    libraries = helper.install_warmup(target / "autotune", target / "aot", target / "startup", stream)
    assert {library.stem for library in libraries} == {checkpoint, materialize}
    assert (target / "aot" / checkpoint / f"{checkpoint}.so").read_bytes() == b"compiled-\x00"
    assert (target / "aot" / materialize / f"{materialize}.so").read_bytes() == b"compiled-\x01"
    assert not list(target.rglob("*.o"))
    assert len(list((target / "autotune").glob("*/autotune_configs.json"))) == 2
    assert len(list((target / "startup").glob("*.json"))) == 3
    shared_plan = json.loads((target / "startup" / f"startup_plan_{'a' * 16}.json").read_text())
    assert shared_plan["kv_cache_memory_bytes"] == 999
    assert shared_plan["free_memory_baseline"] == 2001
    assert (target / "autotune" / ".startup-plans-baked").is_file()


def test_compile_caches_include_both_roles_without_mixing_replicas(helper: ModuleType, tmp_path: Path) -> None:
    stream = io.BytesIO()
    for node, config in enumerate(("a", "b", "a")):
        root = tmp_path / str(node)
        cache = root / "cache"
        (cache / (config * 64)).mkdir(parents=True)
        (cache / ".warmup-start").touch()
        (cache / (config * 64) / "autotune_configs.json").write_text('{"tactic": 1}')
        for group in (f"{config * 10}/rank_0_0", f"torch_aot_compile/{config * 64}/rank_0_0"):
            directory = root / "torch_compile_cache" / group
            directory.mkdir(parents=True)
            (directory / "metadata").write_text(str(node))
            (directory / f"binary-{node}").write_text(str(node))
        shared = root / "torch_compile_cache" / "torch_aot_compile" / (config * 64) / "inductor_cache" / "2t"
        shared.mkdir(parents=True)
        (shared / "59d220.best_config").write_text(str(node))
        (shared / f"kernel-{node}.so").write_bytes(bytes([node]))
        helper.dump_warmup(cache, root / "jit", root / "startup", stream, allow_empty=False)
    stream.seek(0)
    target = tmp_path / "image"
    helper.install_warmup(target / "cache", target / "aot", target / "startup", stream)
    for node, config in enumerate(("a", "b")):
        for group in (f"{config * 10}/rank_0_0", f"torch_aot_compile/{config * 64}/rank_0_0"):
            directory = target / "torch_compile_cache" / group
            assert (directory / "metadata").read_text() == str(node)
            assert (directory / f"binary-{node}").read_text() == str(node)
            assert not (directory / "binary-2").exists()
        shared = target / "torch_compile_cache" / "torch_aot_compile" / (config * 64) / "inductor_cache" / "2t"
        assert (shared / "59d220.best_config").read_text() == str(node)
        assert (shared / f"kernel-{node}.so").read_bytes() == bytes([node])
    shared = target / "torch_compile_cache" / "torch_aot_compile" / ("a" * 64) / "inductor_cache" / "2t"
    assert (shared / "kernel-2.so").read_bytes() == b"\x02"
    helper.write_manifest(target / "cache", target / "aot", target / "startup", [])
    assert helper.inspect_manifest(target / "cache", target / "aot", target / "startup") == []


def test_cute_cache_merges_roles_and_preserves_file_layout(helper: ModuleType, tmp_path: Path) -> None:
    stream = io.BytesIO()
    for node in range(2):
        root = tmp_path / str(node)
        cache = root / "cache"
        config = cache / (str(node) * 64)
        config.mkdir(parents=True)
        (cache / ".warmup-start").touch()
        (config / "autotune_configs.json").write_text('{"tactic": 1}')
        cute = root / "cute"
        for name in (f"kernel-{node}.mlir", "nested/kernel.o", "kernel.lock", "tmp.pid_123/partial", ".warmed"):
            path = cute / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes([node]))
        helper.dump_warmup(cache, root / "jit", root / "startup", stream, allow_empty=False, cute_root=cute)
    stream.seek(0)
    with tarfile.open(fileobj=stream, ignore_zeros=True) as archive:
        assert not any("tmp.pid_" in name or name.endswith((".lock", ".warmed")) for name in archive.getnames())
    stream.seek(0)
    target = tmp_path / "image"
    cute = target / "cute"
    # Export overwrites an older entry in the destination using the first node.
    (cute / "nested").mkdir(parents=True)
    (cute / "nested/kernel.o").write_bytes(b"previous image")
    helper.install_warmup(target / "cache", target / "aot", target / "startup", stream, cute_root=cute)
    assert (cute / "kernel-0.mlir").read_bytes() == b"\x00"
    assert (cute / "kernel-1.mlir").read_bytes() == b"\x01"
    assert (cute / "nested/kernel.o").read_bytes() == b"\x00"
    assert (target / "cache/.cute-cache-baked").is_file()
    helper.write_manifest(target / "cache", target / "aot", target / "startup", [], cute_root=cute)
    assert helper.inspect_manifest(target / "cache", target / "aot", target / "startup", cute_root=cute) == []
    # Detect corruption even when the file length is unchanged.
    (cute / "kernel-1.mlir").write_bytes(b"\x02")
    with pytest.raises(ValueError, match="Baked CuTe cache missing or changed"):
        helper.inspect_manifest(target / "cache", target / "aot", target / "startup", cute_root=cute)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "x/../../outside", "x//file", "./file"])
def test_cute_archive_rejects_path_traversal(helper: ModuleType, tmp_path: Path, name: str) -> None:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        entry = tarfile.TarInfo(f"cute/{name}")
        entry.size = 1
        archive.addfile(entry, io.BytesIO(b"x"))
    stream.seek(0)
    with pytest.raises(ValueError, match="Invalid CuTe cache path"):
        helper.install_warmup(
            tmp_path / "cache", tmp_path / "aot", tmp_path / "startup", stream, cute_root=tmp_path / "cute"
        )


def test_cute_cache_rejects_symlinks(helper: ModuleType, tmp_path: Path) -> None:
    cute = tmp_path / "cute"
    cute.mkdir()
    (cute / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="Unexpected symlink"):
        helper.cute_cache_files(cute)
    with pytest.raises(ValueError, match="Invalid CuTe cache path"):
        helper.cute_cache_path(cute, "link/file")


@pytest.mark.parametrize("damaged", [None, "autotune", "startup", "jit", "compile", "cute"])
def test_manifest_checks_exported_artifacts(helper: ModuleType, tmp_path: Path, damaged: str | None) -> None:
    cache_root, aot_root, startup_root = (tmp_path / name for name in ("cache", "aot", "startup"))
    paths = {
        "autotune": cache_root / ("a" * 64) / "autotune_configs.json",
        "startup": startup_root / f"startup_plan_{'b' * 16}.json",
        "jit": aot_root / "checkpointing_ssu" / "checkpointing_ssu.so",
        "compile": tmp_path / "torch_compile_cache" / ("c" * 10) / "rank_0_0" / "model",
        "cute": tmp_path / "cute" / "cutlass_kernel.mlir",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True)
        path.write_bytes(b"original")
    helper.write_manifest(cache_root, aot_root, startup_root, [paths["jit"]], cute_root=tmp_path / "cute")
    if damaged:
        paths[damaged].write_bytes(b"changed artifact")
        with pytest.raises(ValueError, match="missing or changed"):
            helper.inspect_manifest(cache_root, aot_root, startup_root, cute_root=tmp_path / "cute")
    else:
        assert helper.inspect_manifest(cache_root, aot_root, startup_root, cute_root=tmp_path / "cute") == [
            paths["jit"]
        ]
        original = json.loads((cache_root / "warmed-manifest.json").read_text())
        # Rewarming may reuse every AOT library without producing any new JIT files.
        helper.write_manifest(cache_root, aot_root, startup_root, [], cute_root=tmp_path / "cute")
        rebuilt = json.loads((cache_root / "warmed-manifest.json").read_text())
        assert rebuilt["build_id"] != original["build_id"]
        assert rebuilt["jit_modules"] == original["jit_modules"]
        assert rebuilt["cute_files"] == original["cute_files"]
        assert helper.inspect_manifest(cache_root, aot_root, startup_root, cute_root=tmp_path / "cute") == [
            paths["jit"]
        ]


def test_headless_warmup_exports_kernels_without_autotuning(helper: ModuleType, tmp_path: Path) -> None:
    (tmp_path / ".warmup-start").touch()
    library = tmp_path / "jit/version/100a/cached_ops/module/module.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"compiled")
    stream = io.BytesIO()
    helper.dump_warmup(tmp_path, tmp_path / "jit", tmp_path / "startup", stream, allow_empty=True)
    stream.seek(0)
    with tarfile.open(fileobj=stream) as archive:
        assert archive.getnames() == ["autotune.json", "jit/module.so"]


@pytest.mark.parametrize(
    "name",
    [
        "jit/../../outside.so",
        "startup/../../outside.json",
        "unexpected",
        "compile/../../outside",
        f"compile/torch_aot_compile/{'a' * 64}/inductor_cache/../../outside",
    ],
)
def test_warmup_archive_rejects_unexpected_paths(helper: ModuleType, tmp_path: Path, name: str) -> None:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        entry = tarfile.TarInfo(name)
        entry.size = 1
        archive.addfile(entry, io.BytesIO(b"x"))
    stream.seek(0)
    with pytest.raises(ValueError, match="Unexpected warmup archive entry|Invalid Torch compilation cache path"):
        helper.install_warmup(tmp_path / "cache", tmp_path / "aot", tmp_path / "startup", stream)
    assert not (tmp_path / "cache/.baked").exists()


def test_warmup_archive_rejects_links_and_invalid_plans(helper: ModuleType, tmp_path: Path) -> None:
    for is_link in (True, False):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            entry = tarfile.TarInfo(f"startup/startup_plan_{'a' * 16}.json")
            if is_link:
                entry.type = tarfile.SYMTYPE
                entry.linkname = "/outside"
                archive.addfile(entry)
            else:
                entry.size = 2
                archive.addfile(entry, io.BytesIO(b"{}"))
        stream.seek(0)
        with pytest.raises(ValueError, match="Unexpected warmup archive entry|Invalid startup plan"):
            helper.install_warmup(tmp_path / "cache", tmp_path / "aot", tmp_path / "startup", stream)
        assert not (tmp_path / "cache/.baked").exists()


def test_baked_kernels_resolve_as_aot_before_load(
    helper: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = tmp_path / "checkpointing_ssu.so"
    load = MagicMock()
    env = MagicMock()
    env.get_aot_path.return_value = library
    monkeypatch.setitem(sys.modules, "tvm_ffi", MagicMock(load_module=load))
    monkeypatch.setitem(sys.modules, "flashinfer", ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.jit", MagicMock(env=env))
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "0")
    helper.verify_libraries([library])
    assert os.environ["FLASHINFER_DISABLE_JIT"] == "1"
    env.get_aot_path.assert_called_once_with("checkpointing_ssu")
    load.assert_called_once_with(str(library))

    env.get_aot_path.return_value = tmp_path / "wrong.so"
    load.reset_mock()
    with pytest.raises(ValueError, match="does not resolve baked module"):
        helper.verify_libraries([library])
    load.assert_not_called()


@pytest.mark.parametrize("conflicting_metadata", [False, True])
def test_flashinfer_cute_roundtrip_and_metadata_isolation(
    helper: ModuleType, tmp_path: Path, conflicting_metadata: bool
) -> None:
    stream = io.BytesIO()
    module = "0.7.0.post1/103a/cached_ops/sdsa_top_k_sm103a_cute_dsl"
    metadata = {"arch": "sm103a", "cute_dsl_version": "test", "source_sha256": "a" * 64}
    for rank in range(2):
        root = tmp_path / f"rank{rank}"
        cache = root / "cache"
        config = cache / ("a" * 64)
        config.mkdir(parents=True)
        (cache / ".warmup-start").touch()
        (config / "autotune_configs.json").write_text('{"op": 1}')
        objects = root / "jit/.cache/flashinfer" / module
        objects.mkdir(parents=True)
        current = dict(metadata, source_sha256="b" * 64) if conflicting_metadata and rank else metadata
        (objects / "meta.json").write_text(json.dumps(current))
        (objects / f"kernel_{rank}.o").write_bytes(bytes([rank + 1]))
        (objects / "build.ninja").write_text("do not export")
        helper.dump_warmup(cache, root / "jit", root / "startup", stream, allow_empty=False)
    stream.seek(0)
    cache, aot, startup = (tmp_path / name for name in ("installed", "aot", "startup"))
    if conflicting_metadata:
        with pytest.raises(ValueError, match="Incompatible FlashInfer CuTe metadata"):
            helper.install_warmup(cache, aot, startup, stream)
        return
    helper.install_warmup(cache, aot, startup, stream)
    helper.write_manifest(cache, aot, startup, [])
    assert helper.inspect_manifest(cache, aot, startup) == []
    workspace = tmp_path / "relocated-workspace"
    restored = workspace / ".cache/flashinfer" / module
    restored.mkdir(parents=True)
    (restored / "stale.o").write_bytes(b"stale source")
    helper.restore_flashinfer_cute(cache, workspace)
    assert {p.name for p in restored.iterdir()} == {"meta.json", "kernel_0.o", "kernel_1.o"}
    assert json.loads((restored / "meta.json").read_text()) == metadata
    assert (restored / "kernel_1.o").read_bytes() == b"\x02"
    (cache / "flashinfer_cute" / module / "kernel_0.o").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Baked FlashInfer CuTe cache missing or changed"):
        helper.inspect_manifest(cache, aot, startup)


@pytest.mark.parametrize("name", ["../outside.o", "v/a/cached_ops/kernel_cute_dsl/../../evil.o"])
def test_flashinfer_cute_rejects_path_traversal(helper: ModuleType, tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        helper.flashinfer_cute_path(tmp_path, name)
