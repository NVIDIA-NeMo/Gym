# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise receipt reuse and failure boundaries with the provisioned author source."""

import json
import shutil

import pytest

from nemo_gym.verification import exercise_verifier_fixture
from resources_servers.vs_bench_reference import fixture_runtime as runtime
from resources_servers.vs_bench_reference.app import VERIFIER_FIXTURE


async def test_real_verifier_cases_need_no_download_after_setup(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Verifier execution must not download source")

    monkeypatch.setattr(runtime.urllib.request, "urlopen", forbidden)
    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=(0, 1), determinism="unknown")
    assert len(results) == 3


def test_prepared_runtime_reuses_without_network_or_installer(monkeypatch):
    expected = runtime.verifier_paths()

    def forbidden(*args, **kwargs):
        pytest.fail("A prepared verifier runtime must not download or install anything")

    monkeypatch.setattr(runtime.urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(runtime.subprocess, "run", forbidden)
    assert runtime.prepare_verifier_runtime() == expected


def test_explicit_runtime_needs_no_cache(monkeypatch, tmp_path):
    source, python = runtime.verifier_paths()
    monkeypatch.setenv("VS_BENCH_AUTHOR_ROOT", str(source))
    monkeypatch.setenv("VS_BENCH_AUTHOR_PYTHON", str(python))
    monkeypatch.setenv("VS_BENCH_VERIFIER_CACHE", str(tmp_path / "unused"))
    assert runtime.prepare_verifier_runtime() == (source, python)
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("missing", ["VS_BENCH_AUTHOR_ROOT", "VS_BENCH_AUTHOR_PYTHON"])
def test_partial_explicit_runtime_fails(monkeypatch, missing):
    source, python = runtime.verifier_paths()
    monkeypatch.setenv("VS_BENCH_AUTHOR_ROOT", str(source))
    monkeypatch.setenv("VS_BENCH_AUTHOR_PYTHON", str(python))
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match="Set both"):
        runtime.prepare_verifier_runtime()


def test_unprepared_verifier_fails_offline(monkeypatch, tmp_path):
    monkeypatch.delenv("VS_BENCH_AUTHOR_ROOT", raising=False)
    monkeypatch.delenv("VS_BENCH_AUTHOR_PYTHON", raising=False)
    monkeypatch.setenv("VS_BENCH_VERIFIER_CACHE", str(tmp_path))
    with pytest.raises(RuntimeError, match="prepare verifier fixtures"):
        runtime.verifier_paths()


def test_receipt_cannot_select_another_cache(monkeypatch, tmp_path):
    source, python = runtime.verifier_paths()
    monkeypatch.delenv("VS_BENCH_AUTHOR_ROOT", raising=False)
    monkeypatch.delenv("VS_BENCH_AUTHOR_PYTHON", raising=False)
    monkeypatch.setenv("VS_BENCH_VERIFIER_CACHE", str(tmp_path))
    cache = runtime.runtime_cache()
    cache.mkdir()
    (cache / "ready.json").write_text(json.dumps({"source": str(source), "python": str(python)}))
    with pytest.raises(ValueError, match="outside its cache"):
        runtime.prepare_verifier_runtime()


def test_modified_author_source_is_rejected(monkeypatch, tmp_path):
    source, python = runtime.verifier_paths()
    copied = tmp_path / "author"
    shutil.copytree(source, copied)
    (copied / "envs/kuhn_poker.py").write_text("# modified parser\n")
    monkeypatch.setenv("VS_BENCH_AUTHOR_ROOT", str(copied))
    monkeypatch.setenv("VS_BENCH_AUTHOR_PYTHON", str(python))
    with pytest.raises(ValueError, match="differs from pinned reference"):
        runtime.prepare_verifier_runtime()


def test_corrupt_archive_never_marks_runtime_ready(monkeypatch, tmp_path):
    monkeypatch.delenv("VS_BENCH_AUTHOR_ROOT", raising=False)
    monkeypatch.delenv("VS_BENCH_AUTHOR_PYTHON", raising=False)
    monkeypatch.setenv("VS_BENCH_VERIFIER_CACHE", str(tmp_path))
    archive = tmp_path / "corrupt.tar.gz"
    archive.write_bytes(b"corrupt archive")
    monkeypatch.setattr(runtime.urllib.request, "urlopen", lambda *args, **kwargs: archive.open("rb"))
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/unused/uv")
    with pytest.raises(ValueError, match="checksum mismatch"):
        runtime.prepare_verifier_runtime()
    assert not (runtime.runtime_cache() / "ready.json").exists()
