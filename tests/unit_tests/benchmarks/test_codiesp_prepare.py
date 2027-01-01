# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CodiEsp-D benchmark preparation, checksum pinning, split/language options, and config alignment."""

import hashlib
import http.client
import json
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from omegaconf import OmegaConf

from benchmarks.codiesp import prepare as codiesp_prepare
from benchmarks.codiesp.prepare import ARCHIVE_ROOT, default_output_path, fetch_archive, load_rows, prepare
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config
from resources_servers.codiesp.task_data import TaskData


BENCHMARK_DIR = Path(codiesp_prepare.__file__).parent


def make_archive(path: Path) -> Path:
    """Create a tiny synthetic CodiEsp v1.4-shaped zip with test, dev, and train splits in EN and ES."""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{ARCHIVE_ROOT}/test/testD.tsv", "CASE-T2\te11.9\nCASE-T1\ti10\nCASE-T1\tr69\nCASE-T1\ti10\n")
        zf.writestr(f"{ARCHIVE_ROOT}/test/text_files_en/CASE-T1.txt", "Test case one in English.")
        zf.writestr(f"{ARCHIVE_ROOT}/test/text_files_en/CASE-T2.txt", "Test case two in English.")
        zf.writestr(f"{ARCHIVE_ROOT}/test/text_files/CASE-T1.txt", "Caso de prueba uno en espanol.")
        zf.writestr(f"{ARCHIVE_ROOT}/test/text_files/CASE-T2.txt", "Caso de prueba dos en espanol.")

        zf.writestr(f"{ARCHIVE_ROOT}/dev/devD.tsv", "CASE-D1\tj18.9\n")
        zf.writestr(f"{ARCHIVE_ROOT}/dev/text_files_en/CASE-D1.txt", "Dev case one in English.")
        zf.writestr(f"{ARCHIVE_ROOT}/dev/text_files/CASE-D1.txt", "Caso dev uno en espanol.")

        zf.writestr(f"{ARCHIVE_ROOT}/train/trainD.tsv", "CASE-TR1\ts22.49xa\nCASE-TR1\tn28.1\n")
        zf.writestr(f"{ARCHIVE_ROOT}/train/text_files_en/CASE-TR1.txt", "Train case one in English.")
        zf.writestr(f"{ARCHIVE_ROOT}/train/text_files/CASE-TR1.txt", "Caso train uno en espanol.")
    return path


@pytest.fixture
def sample_archive(tmp_path: Path) -> Path:
    return make_archive(tmp_path / "codiesp.zip")


def test_load_rows_supports_all_splits_and_languages_and_deduplicates(sample_archive: Path):
    test_en = load_rows(sample_archive, split="test", language="en")
    assert [row["case_id"] for row in test_en] == ["CASE-T1", "CASE-T2"]
    assert test_en[0]["expected_codes"] == ["I10", "R69"]
    assert test_en[1]["expected_codes"] == ["E11.9"]
    assert test_en[0]["clinical_case"] == "Test case one in English."

    test_es = load_rows(sample_archive, split="test", language="es")
    assert test_es[0]["clinical_case"] == "Caso de prueba uno en espanol."
    assert test_es[0]["language"] == "es"

    dev_en = load_rows(sample_archive, split="dev", language="en")
    assert [row["case_id"] for row in dev_en] == ["CASE-D1"]
    assert dev_en[0]["expected_codes"] == ["J18.9"]

    train_en = load_rows(sample_archive, split="train", language="en")
    assert [row["case_id"] for row in train_en] == ["CASE-TR1"]
    assert train_en[0]["expected_codes"] == ["S22.49XA", "N28.1"]

    prompt_config = load_prompt_config(str(BENCHMARK_DIR / "prompt.yaml"))
    for row in test_en + dev_en + train_en:
        TaskData.model_validate(row)
        messages = apply_prompt_to_row(row, prompt_config)["responses_create_params"]["input"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert row["clinical_case"] in messages[1]["content"]
        assert "Q99.9" in messages[1]["content"] and "P96.9" in messages[1]["content"]
        for gold in row["expected_codes"]:
            assert gold not in messages[1]["content"]


def test_load_rows_rejects_invalid_inputs(sample_archive: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported split"):
        load_rows(sample_archive, split="background")
    with pytest.raises(ValueError, match="Unsupported language"):
        load_rows(sample_archive, language="fr")

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(f"{ARCHIVE_ROOT}/test/testD.tsv", "CASE-1\tNOTACODE\n")
    with pytest.raises(ValueError, match="Unexpected CodiEsp-D entry"):
        load_rows(bad_zip, split="test", language="en")

    missing_txt = tmp_path / "missing_txt.zip"
    with zipfile.ZipFile(missing_txt, "w") as zf:
        zf.writestr(f"{ARCHIVE_ROOT}/test/testD.tsv", "CASE-1\tE11.9\n")
    with pytest.raises(ValueError, match="missing clinical case text"):
        load_rows(missing_txt, split="test", language="en")


def test_prepare_verifies_sha256_and_expected_counts(sample_archive: Path, tmp_path: Path):
    output = tmp_path / "out" / "rows.jsonl"
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(output, sample_archive)
    assert not output.exists()

    pinned = hashlib.sha256(sample_archive.read_bytes()).hexdigest()
    with patch.object(codiesp_prepare, "SOURCE_SHA256", pinned):
        with pytest.raises(ValueError, match="expected 250"):
            prepare(output, sample_archive, split="test")
        with (
            patch.object(codiesp_prepare, "EXPECTED_CASE_COUNTS", {"test": 2, "dev": 1, "train": 1}),
            patch.object(codiesp_prepare, "EXPECTED_CODE_COUNTS", {"test": 999, "dev": 1, "train": 2}),
        ):
            with pytest.raises(ValueError, match="expected 999"):
                prepare(output, sample_archive, split="test")
        with (
            patch.object(codiesp_prepare, "EXPECTED_CASE_COUNTS", {"test": 2, "dev": 1, "train": 1}),
            patch.object(codiesp_prepare, "EXPECTED_CODE_COUNTS", {"test": 3, "dev": 1, "train": 2}),
        ):
            assert prepare(output, sample_archive, split="test") == output
            train_out = tmp_path / "out" / "train.jsonl"
            assert prepare(train_out, sample_archive, split="train") == train_out

    written = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["case_id"] for row in written] == ["CASE-T1", "CASE-T2"]

    unverified = tmp_path / "out" / "custom.jsonl"
    assert prepare(unverified, sample_archive, verify_checksum=False) == unverified
    assert len(unverified.read_text(encoding="utf-8").splitlines()) == 2


def test_default_output_path_naming():
    assert default_output_path("test", "en").name == "codiesp_benchmark.jsonl"
    assert default_output_path("train", "en").name == "codiesp_train.jsonl"
    assert default_output_path("dev", "en").name == "codiesp_dev.jsonl"
    assert default_output_path("test", "es").name == "codiesp_test_es.jsonl"
    assert default_output_path("train", "es").name == "codiesp_train_es.jsonl"


class _Reply:
    def __init__(self, content: bytes):
        self._blocks = [content, b""]

    def read(self, _size: int) -> bytes:
        return self._blocks.pop(0)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _CutOffReply(_Reply):
    def __init__(self):
        self._blocks = [b"par"]

    def read(self, _size: int) -> bytes:
        if self._blocks:
            return self._blocks.pop(0)
        raise http.client.IncompleteRead(b"", 4)


def test_fetch_archive_caches_verifies_and_retries(tmp_path: Path):
    target = tmp_path / "source" / "codiesp.zip"
    content = b"pinned zip bytes"
    digest = hashlib.sha256(content).hexdigest()
    with (
        patch.object(codiesp_prepare, "SOURCE_SHA256", digest),
        patch.object(codiesp_prepare.urllib.request, "urlopen", return_value=_Reply(content)) as urlopen,
    ):
        assert fetch_archive(target) == target
        assert fetch_archive(target) == target
        assert urlopen.call_count == 1

    # Corrupt cached file is rejected
    target.write_bytes(b"corrupted")
    with patch.object(codiesp_prepare, "SOURCE_SHA256", digest):
        with pytest.raises(ValueError, match="SHA-256"):
            fetch_archive(target)

    # Retries on transient network errors
    target2 = tmp_path / "retry.zip"
    with (
        patch.object(codiesp_prepare.time, "sleep"),
        patch.object(
            codiesp_prepare.urllib.request,
            "urlopen",
            side_effect=[urllib.error.URLError("reset"), _CutOffReply(), _Reply(b"ok")],
        ),
    ):
        assert fetch_archive(target2, verify_checksum=False) == target2
        assert target2.read_bytes() == b"ok"


def test_manifest_and_config_consistency():
    manifest = yaml.safe_load((BENCHMARK_DIR / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["name"] == "codiesp"
    assert manifest["primary_metric"] == "micro_f1"
    assert manifest["licensing"] == "CC-BY-4.0"
    assert manifest["determinism"] == "seeded"
    assert manifest["experimental"] is True

    raw = OmegaConf.load(BENCHMARK_DIR / "config.yaml")
    dataset = OmegaConf.to_container(
        raw["codiesp_resources_server"]["resources_servers"]["codiesp"]["datasets"][0],
        resolve=True,
    )
    assert dataset.pop("taskset") == "codiesp"
    assert dataset == manifest["datasets"][0]
    assert "license" not in dataset
