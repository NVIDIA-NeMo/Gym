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
"""Unit tests for ZeroBench (main and subquestions) dataset preparation scripts."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from benchmarks.zerobench import prepare as main_prepare
from benchmarks.zerobench_subquestions import prepare as sub_prepare
from nemo_gym.data import TaskDataValidator, load_task_data_schema


REPO_ROOT = Path(__file__).resolve().parents[3]
SERVER_DIR = Path(__file__).resolve().parents[1]

# Minimal valid binary headers for image MIME detection tests.
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16
GIF87_BYTES = b"GIF87a" + b"\x00" * 10
GIF89_BYTES = b"GIF89a" + b"\x00" * 10
WEBP_BYTES = b"RIFF\x14\x00\x00\x00WEBP" + b"\x00" * 12


def _write_synthetic_parquet(path: Path, rows: list[dict[str, Any]]) -> str:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_raw_row(
    question_id: str,
    *,
    question_text: str = "How many items are shown?",
    question_answer: str = "42",
    images: list[bytes] | None = None,
) -> dict[str, Any]:
    raw_images = images if images is not None else [PNG_BYTES]
    return {
        "question_id": question_id,
        "question_text": question_text,
        "question_answer": question_answer,
        "question_images_decoded": [
            {"bytes": img, "path": f"{question_id}_{i}.png"} for i, img in enumerate(raw_images)
        ],
        "question_images": [f"images/{question_id}_{i}.png" for i in range(len(raw_images))],
        "image_attribution": "synthetic-test",
    }


class TestImageAndRecordConversion:
    @pytest.mark.parametrize(
        ("data", "expected_mime"),
        [
            (PNG_BYTES, "image/png"),
            (JPEG_BYTES, "image/jpeg"),
            (GIF87_BYTES, "image/gif"),
            (GIF89_BYTES, "image/gif"),
            (WEBP_BYTES, "image/webp"),
        ],
    )
    def test_detect_image_mime_type(self, data: bytes, expected_mime: str) -> None:
        assert main_prepare.detect_image_mime_type(data) == expected_mime

    def test_detect_image_mime_type_rejects_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unsupported or corrupted"):
            main_prepare.detect_image_mime_type(b"NOT_AN_IMAGE")

    def test_encode_image_data_url_variants(self) -> None:
        url = main_prepare.encode_image_data_url({"bytes": PNG_BYTES, "path": "x.png"})
        assert url == f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode('ascii')}"

        url_ba = main_prepare.encode_image_data_url(bytearray(JPEG_BYTES))
        assert url_ba.startswith("data:image/jpeg;base64,")

        url_mv = main_prepare.encode_image_data_url(memoryview(WEBP_BYTES))
        assert url_mv.startswith("data:image/webp;base64,")

        with pytest.raises(ValueError, match="missing non-empty raw bytes"):
            main_prepare.encode_image_data_url({"bytes": b""})

    def test_convert_record_structure_and_no_answer_leakage(self) -> None:
        raw = _make_raw_row(
            "7_2",
            question_text="Count the blue gears across both views.",
            question_answer="SECRET_ANSWER_99",
            images=[PNG_BYTES, JPEG_BYTES],
        )
        row = main_prepare.convert_record(raw, split="zerobench_subquestions")

        assert row["task_id"] == "zerobench_subquestions_7_2"
        params = row["responses_create_params"]
        assert "temperature" not in params
        assert "top_p" not in params
        assert "SECRET_ANSWER_99" not in orjson.dumps(params).decode("utf-8")

        messages = params["input"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        content = messages[0]["content"]
        assert len(content) == 3
        assert content[0] == {
            "type": "input_text",
            "text": "Count the blue gears across both views." + main_prepare.ANSWER_INSTRUCTION,
        }
        assert content[1]["type"] == "input_image"
        assert content[1]["image_url"].startswith("data:image/png;base64,")
        assert content[1]["detail"] == "high"
        assert content[2]["image_url"].startswith("data:image/jpeg;base64,")

        meta = row["verifier_metadata"]
        assert meta["question_id"] == "7_2"
        assert meta["parent_question_id"] == "7"
        assert meta["question"] == "Count the blue gears across both views."
        assert meta["answer"] == "SECRET_ANSWER_99"
        assert meta["split"] == "zerobench_subquestions"
        assert meta["num_images"] == 2
        assert meta["dataset_revision"] == main_prepare.HF_REVISION

    @pytest.mark.parametrize(
        ("field", "bad_value", "match"),
        [
            ("question_id", "", "question_id"),
            ("question_text", "   ", "question_text"),
            ("question_answer", "", "question_answer"),
            ("question_images_decoded", [], "no decoded images"),
        ],
    )
    def test_convert_record_rejects_incomplete_rows(self, field: str, bad_value: Any, match: str) -> None:
        raw = _make_raw_row("1")
        raw[field] = bad_value
        with pytest.raises(ValueError, match=match):
            main_prepare.convert_record(raw)


class TestPreparePipelines:
    def test_prepare_main_split_full_and_task_data_valid(self, tmp_path: Path) -> None:
        rows = [_make_raw_row(str(i), question_answer=str(i * 10)) for i in range(1, 101)]
        parquet_path = tmp_path / "zerobench-00000-of-00001.parquet"
        sha = _write_synthetic_parquet(parquet_path, rows)
        out_path = tmp_path / "zerobench_benchmark.jsonl"

        result = main_prepare.prepare(source_path=parquet_path, output_path=out_path, expected_sha256=sha)
        assert result == out_path
        lines = out_path.read_bytes().splitlines()
        assert len(lines) == 100

        adapter = load_task_data_schema(SERVER_DIR)
        assert adapter is not None
        validator = TaskDataValidator("zerobench", adapter, str(out_path))
        first = orjson.loads(lines[0])
        assert first["task_id"] == "zerobench_1"
        validator.validate_row(0, first)
        assert validator.report.clean, validator.report.summary()

    def test_prepare_main_split_validation_errors(self, tmp_path: Path) -> None:
        rows = [_make_raw_row(str(i)) for i in range(1, 101)]
        parquet_path = tmp_path / "zerobench.parquet"
        sha = _write_synthetic_parquet(parquet_path, rows)
        out_path = tmp_path / "out.jsonl"

        # SHA mismatch
        with pytest.raises(ValueError, match="expected pinned"):
            main_prepare.prepare(source_path=parquet_path, output_path=out_path, expected_sha256="0" * 64)

        # Non-positive limit
        with pytest.raises(ValueError, match="limit must be positive"):
            main_prepare.prepare(source_path=parquet_path, output_path=out_path, limit=0)

        # Duplicate question_id
        dup_rows = [_make_raw_row("1"), _make_raw_row("1")]
        dup_parquet = tmp_path / "dup.parquet"
        dup_sha = _write_synthetic_parquet(dup_parquet, dup_rows)
        with pytest.raises(ValueError, match="Duplicate task_id"):
            main_prepare.prepare(source_path=dup_parquet, output_path=out_path, expected_sha256=dup_sha)
        assert not out_path.with_name(out_path.name + ".tmp").exists()

        # Wrong task count
        short_parquet = tmp_path / "short.parquet"
        short_sha = _write_synthetic_parquet(short_parquet, [_make_raw_row("1")])
        with pytest.raises(ValueError, match="expected 100"):
            main_prepare.prepare(source_path=short_parquet, output_path=out_path, expected_sha256=short_sha)

        # Unexpected ID set (100 rows, but ID "101" instead of "100")
        bad_id_rows = [_make_raw_row(str(i)) for i in range(1, 100)] + [_make_raw_row("101")]
        bad_id_parquet = tmp_path / "bad_ids.parquet"
        bad_id_sha = _write_synthetic_parquet(bad_id_parquet, bad_id_rows)
        with pytest.raises(ValueError, match="Unexpected question_id set"):
            main_prepare.prepare(source_path=bad_id_parquet, output_path=out_path, expected_sha256=bad_id_sha)

        # Smoke limit skips full count & sha check
        smoke_out = tmp_path / "smoke.jsonl"
        main_prepare.prepare(source_path=parquet_path, output_path=smoke_out, limit=3, expected_sha256=sha)
        assert len(smoke_out.read_bytes().splitlines()) == 3

    def test_prepare_subquestions_split_full(self, tmp_path: Path) -> None:
        rows = [_make_raw_row(f"{(i // 4) + 1}_{(i % 4) + 1}", question_answer=f"ans{i}") for i in range(334)]
        parquet_path = tmp_path / "zerobench_subquestions-00000-of-00001.parquet"
        sha = _write_synthetic_parquet(parquet_path, rows)
        out_path = tmp_path / "zerobench_subquestions_benchmark.jsonl"

        with pytest.raises(ValueError, match="expected pinned"):
            sub_prepare.prepare(source_path=parquet_path, output_path=out_path, expected_sha256="0" * 64)

        result = sub_prepare.prepare(source_path=parquet_path, output_path=out_path, expected_sha256=sha)
        assert result == out_path
        lines = out_path.read_bytes().splitlines()
        assert len(lines) == 334

        adapter = load_task_data_schema(SERVER_DIR)
        assert adapter is not None
        validator = TaskDataValidator("zerobench_subquestions", adapter, str(out_path))
        first = orjson.loads(lines[0])
        assert first["task_id"] == "zerobench_subquestions_1_1"
        assert first["verifier_metadata"]["parent_question_id"] == "1"
        assert first["verifier_metadata"]["split"] == "zerobench_subquestions"
        validator.validate_row(0, first)
        assert validator.report.clean, validator.report.summary()

    def test_source_resolution_from_env_and_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        parquet_path = data_dir / "zerobench-00000-of-00001.parquet"
        _write_synthetic_parquet(parquet_path, [_make_raw_row("1")])

        # Resolve from ZEROBENCH_DATA_ROOT pointing to root containing data/<file>
        monkeypatch.setenv(main_prepare.SOURCE_ENV, str(tmp_path))
        resolved = main_prepare._resolve_source_parquet(None, hf_filename=main_prepare.HF_FILENAME)
        assert resolved == parquet_path

        # Resolve from directory directly containing basename
        resolved_flat = main_prepare._resolve_source_parquet(data_dir, hf_filename=main_prepare.HF_FILENAME)
        assert resolved_flat == parquet_path

        # Missing file errors
        with pytest.raises(FileNotFoundError):
            main_prepare._resolve_source_parquet(tmp_path / "missing.parquet", hf_filename=main_prepare.HF_FILENAME)
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            main_prepare._resolve_source_parquet(empty_dir, hf_filename=main_prepare.HF_FILENAME)

    def test_gated_hf_error_has_actionable_message(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace

        import huggingface_hub
        from huggingface_hub.errors import GatedRepoError

        monkeypatch.delenv(main_prepare.SOURCE_ENV, raising=False)

        def _raise_gated(*_args: Any, **_kwargs: Any) -> str:
            fake_response = SimpleNamespace(
                status_code=403,
                headers={},
                request=SimpleNamespace(url="https://huggingface.co/datasets/jonathan-roberts1/zerobench"),
            )
            raise GatedRepoError("403 gated", response=fake_response)  # type: ignore[arg-type]

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _raise_gated)
        with pytest.raises(RuntimeError, match="https://huggingface.co/datasets/jonathan-roberts1/zerobench"):
            main_prepare._resolve_source_parquet(None, hf_filename=main_prepare.HF_FILENAME)

    def test_resolve_hf_token_precedence(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import huggingface_hub

        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        # No token anywhere -> None
        assert main_prepare._resolve_hf_token() is None

        # Fallback to ~/.cache/huggingface/token
        token_file = tmp_path / ".cache" / "huggingface" / "token"
        token_file.parent.mkdir(parents=True)
        token_file.write_text("hf_cached_file_token\n", encoding="utf-8")
        assert main_prepare._resolve_hf_token() == "hf_cached_file_token"

        # Env var overrides fallback token file
        monkeypatch.setenv("HF_TOKEN", "hf_env_token")
        assert main_prepare._resolve_hf_token() == "hf_env_token"

    def test_cli_entrypoints_smoke(self, tmp_path: Path) -> None:
        main_parquet = tmp_path / "main.parquet"
        _write_synthetic_parquet(main_parquet, [_make_raw_row("1"), _make_raw_row("2")])
        main_out = tmp_path / "main.jsonl"
        proc_main = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "zerobench" / "prepare.py"),
                "--source",
                str(main_parquet),
                "--output",
                str(main_out),
                "--limit",
                "2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Wrote 2 zerobench tasks" in proc_main.stdout
        assert len(main_out.read_bytes().splitlines()) == 2

        sub_parquet = tmp_path / "sub.parquet"
        _write_synthetic_parquet(sub_parquet, [_make_raw_row("1_1"), _make_raw_row("1_2")])
        sub_out = tmp_path / "sub.jsonl"
        proc_sub = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "zerobench_subquestions" / "prepare.py"),
                "--source",
                str(sub_parquet),
                "--output",
                str(sub_out),
                "--limit",
                "2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "Wrote 2 zerobench_subquestions tasks" in proc_sub.stdout
        assert len(sub_out.read_bytes().splitlines()) == 2

    def test_configs_and_manifests_align(self) -> None:
        for name, expected_repeats, expected_metric in (
            ("zerobench", 5, "pass@5/accuracy"),
            ("zerobench_subquestions", 1, "mean/reward"),
        ):
            bmk_dir = REPO_ROOT / "benchmarks" / name
            cfg = yaml.safe_load((bmk_dir / "config.yaml").read_text(encoding="utf-8"))
            manifest = yaml.safe_load((bmk_dir / "manifest.yaml").read_text(encoding="utf-8"))

            rs_key = f"{name}_benchmark_resources_server"
            datasets = cfg[rs_key]["resources_servers"]["zerobench"]["datasets"]
            assert len(datasets) == 1
            assert datasets[0]["name"] == name
            assert datasets[0]["num_repeats"] == expected_repeats
            assert datasets[0]["prepare_dependencies"] == ["pyarrow"]

            assert manifest["name"] == name
            assert manifest["primary_metric"] == expected_metric
            assert manifest["resources_server"] == "zerobench"
            assert manifest["datasets"][0]["num_repeats"] == expected_repeats
            assert "prepare_dependencies" not in manifest["datasets"][0]
