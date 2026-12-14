# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for MRCR preparation configs, manifests, and default worker parallelism."""

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks.mrcr import prepare as prepare_module
from benchmarks.mrcr import prepare_n3_1m, prepare_n3_128k
from nemo_gym.config.config_types import BenchmarkDatasetConfig
from nemo_gym.environment.manifest import (
    ManifestDataset,
    dump_manifest,
    load_manifest,
    resolve_manifest_config_path,
)


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DATASET_FIELDS = ("name", "type", "jsonl_fpath", "prepare_script", "prompt_config", "num_repeats")


class _FakeTokenizer:
    """Whitespace tokenizer used to test HF token counting offline without transformers."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()


class _FakeAsyncResult:
    def __init__(self, pool: "_FakePool", fn: Any, args: tuple[Any, ...]) -> None:
        self._pool = pool
        self._fn = fn
        self._args = args
        self._done = False

    def get(self) -> Any:
        if not self._done:
            self._done = True
            self._pool.in_flight -= 1
        return self._fn(*self._args)


class _FakePool:
    """In-process stand-in for a spawned Pool that tracks worker count and in-flight window."""

    def __init__(self, processes: int, initializer: Any = None, initargs: tuple[Any, ...] = ()) -> None:
        self.processes = processes
        self.initializer = initializer
        self.initargs = initargs
        self.in_flight = 0
        self.max_in_flight = 0
        if initializer is not None:
            initializer(*initargs)

    def __enter__(self) -> "_FakePool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def apply_async(self, fn: Any, args: tuple[Any, ...]) -> _FakeAsyncResult:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        return _FakeAsyncResult(self, fn, args)


def _source_rows(count: int = 20) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(count):
        if index % 3 == 0:
            messages = [
                {"role": "user", "content": "alpha beta gamma"},
                {"role": "assistant", "content": "delta epsilon"},
            ]
        elif index % 3 == 1:
            messages = [{"role": "user", "content": "one two"}]
        else:
            messages = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ]
        rows.append(
            {
                "prompt": json.dumps(messages),
                "answer": f"ans-{index}",
                "random_string_to_prepend": f"pfx-{index}",
                "n_needles": 2 if index % 2 == 0 else 4,
            }
        )
    return rows


@pytest.mark.parametrize(
    ("manifest_rel", "config_rel", "agent_key", "expected_deps"),
    [
        ("benchmarks/mrcr/manifest.yaml", "benchmarks/mrcr/config.yaml", "mrcr_benchmark_simple_agent", ["tiktoken"]),
        (
            "benchmarks/mrcr/config_n3_128k/manifest.yaml",
            "benchmarks/mrcr/config_n3_128k.yaml",
            "mrcr_n3_128k_benchmark_simple_agent",
            ["tiktoken", "transformers"],
        ),
        (
            "benchmarks/mrcr/config_n3_1m/manifest.yaml",
            "benchmarks/mrcr/config_n3_1m.yaml",
            "mrcr_n3_1m_benchmark_simple_agent",
            ["tiktoken", "transformers"],
        ),
    ],
)
def test_mrcr_configs_declare_prepare_dependencies_and_match_manifests(
    tmp_path: Path,
    manifest_rel: str,
    config_rel: str,
    agent_key: str,
    expected_deps: list[str],
) -> None:
    manifest_path = ROOT / manifest_rel
    config_path = ROOT / config_rel

    manifest = load_manifest(manifest_path)
    assert resolve_manifest_config_path(manifest_path, manifest) == config_path.resolve()

    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    datasets = raw_config[agent_key]["responses_api_agents"]["simple_agent"]["datasets"]
    assert len(datasets) == 1

    parsed = BenchmarkDatasetConfig.model_validate(datasets[0])
    assert parsed.prepare_dependencies == expected_deps

    mirrored = ManifestDataset.model_validate(
        {
            key: value
            for key, value in parsed.model_dump(mode="json", exclude_none=True).items()
            if key in MANIFEST_DATASET_FIELDS
        }
    )
    assert manifest.datasets == [mirrored]

    roundtrip = tmp_path / "manifest.yaml"
    roundtrip.write_text(dump_manifest(manifest), encoding="utf-8")
    assert load_manifest(roundtrip) == manifest


@pytest.mark.parametrize(
    ("available_cpus", "expected"),
    [(1, 1), (4, 4), (8, 8), (64, 8), (256, 8), (None, 1)],
)
def test_default_num_workers_bounds_high_core_hosts(
    monkeypatch: pytest.MonkeyPatch, available_cpus: int | None, expected: int
) -> None:
    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: available_cpus)
    if hasattr(os, "sched_getaffinity"):
        if available_cpus is None:
            monkeypatch.delattr(os, "sched_getaffinity")
        else:
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(available_cpus)))
    monkeypatch.setattr(os, "cpu_count", lambda: available_cpus)

    assert prepare_module.default_num_workers() == expected


def test_default_num_workers_falls_back_to_cpu_count_when_affinity_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: None)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: 16)

    assert prepare_module.default_num_workers() == prepare_module.MAX_DEFAULT_NUM_WORKERS


@pytest.mark.parametrize("wrapper", [prepare_n3_128k, prepare_n3_1m])
def test_n3_wrappers_pass_parallel_workers_by_default_and_respect_overrides(
    monkeypatch: pytest.MonkeyPatch, wrapper: Any
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(wrapper, "default_num_workers", lambda: 6)
    monkeypatch.setattr(wrapper, "_prepare", lambda **kwargs: calls.append(kwargs) or kwargs["output_fpath"])

    result = wrapper.prepare()
    assert result == wrapper.OUTPUT_FPATH
    assert calls[-1] == {
        "tokenizer_name": wrapper.TOKENIZER_NAME,
        "max_context_tokens": wrapper.MAX_CONTEXT_TOKENS,
        "output_fpath": wrapper.OUTPUT_FPATH,
        "num_workers": 6,
    }

    wrapper.prepare(num_workers=1)
    assert calls[-1]["num_workers"] == 1

    wrapper.prepare(num_workers=3)
    assert calls[-1]["num_workers"] == 3


def test_prepare_n3_128k_default_parallel_matches_serial_with_mock_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: _FakeTokenizer())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    rows = _source_rows(20)
    monkeypatch.setattr(prepare_module, "load_dataset", lambda *args, **kwargs: rows)
    monkeypatch.setattr(prepare_n3_128k, "TOKENIZER_NAME", "org/fake-nemotron-3-super")
    monkeypatch.setattr(prepare_n3_128k, "MAX_CONTEXT_TOKENS", 2)

    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: 128)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)))
    monkeypatch.setattr(os, "cpu_count", lambda: 128)

    created_pools: list[_FakePool] = []

    class _FakeContext:
        def Pool(self, processes: int, initializer: Any = None, initargs: tuple[Any, ...] = ()) -> _FakePool:
            pool = _FakePool(processes, initializer=initializer, initargs=initargs)
            created_pools.append(pool)
            return pool

    monkeypatch.setattr(prepare_module, "get_context", lambda method: _FakeContext())

    serial_path = tmp_path / "serial.jsonl"
    parallel_path = tmp_path / "parallel.jsonl"

    monkeypatch.setattr(prepare_n3_128k, "OUTPUT_FPATH", serial_path)
    prepare_n3_128k.prepare(num_workers=1)
    assert created_pools == []

    monkeypatch.setattr(prepare_n3_128k, "OUTPUT_FPATH", parallel_path)
    prepare_n3_128k.prepare()

    assert len(created_pools) == 1
    assert created_pools[0].processes == prepare_module.MAX_DEFAULT_NUM_WORKERS
    assert created_pools[0].processes > 1
    assert created_pools[0].max_in_flight <= created_pools[0].processes * 2

    assert parallel_path.read_bytes() == serial_path.read_bytes()
    prepared = [json.loads(line) for line in parallel_path.read_text(encoding="utf-8").splitlines()]
    expected_indices = [index for index in range(len(rows)) if index % 3 != 0]
    assert [row["expected_answer"] for row in prepared] == [f"ans-{index}" for index in expected_indices]
    assert all(row["n_tokens"] == 2 for row in prepared)


def test_count_message_tokens_stops_early_when_cap_exceeded() -> None:
    seen: list[str] = []

    def count_one(text: str) -> int:
        seen.append(text)
        return len(text.split())

    messages = [
        {"role": "user", "content": "one two three"},
        {"role": "assistant", "content": "four five"},
        {"role": "user", "content": "six"},
    ]

    assert prepare_module._count_message_tokens(messages, count_one, max_tokens=2) == 3
    assert seen == ["one two three"]

    seen.clear()
    assert prepare_module._count_message_tokens(messages, count_one, max_tokens=6) == 6
    assert len(seen) == 3


@pytest.mark.parametrize("module", [prepare_module, prepare_n3_128k, prepare_n3_1m])
def test_cli_parses_num_workers_flags(module: Any) -> None:
    assert module._parse_args([]).num_workers is None
    assert module._parse_args(["--num_workers", "4"]).num_workers == 4
    assert module._parse_args(["--num-workers", "2"]).num_workers == 2
