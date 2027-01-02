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
"""Offline checks for the FLEURS multilingual ASR benchmark: declaration, row building, WAV header, prepare()."""

import io
import json
import struct
import tarfile
from pathlib import Path

import pytest

from benchmarks import audio_manifest
from benchmarks.fleurs_multilingual_asr import prepare as fleurs
from nemo_gym.environment.manifest import load_manifest


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks" / "fleurs_multilingual_asr"


def _float_wav(num_frames: int, rate: int = 16000) -> bytes:
    """A minimal IEEE-float (format 3) mono WAV, the format of the FLEURS clips."""
    data = struct.pack(f"<{num_frames}f", *([0.0] * num_frames))
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_declaration_specifics() -> None:
    manifest = load_manifest(BENCHMARK / "manifest.yaml")
    assert manifest.canonical_split == "test" and manifest.prompt_source == "prepared" and manifest.experimental
    assert manifest.licensing == "CC-BY-4.0"


def test_language_table() -> None:
    assert list(fleurs.LANGUAGES) == ["en", "es", "fr", "it", "pt", "ru", "de", "ar", "hi", "zh", "ja", "ko", "vi"]
    assert sum(rows for _, _, rows in fleurs.LANGUAGES.values()) == 9332
    assert fleurs.CER_LOCALES <= {locale for locale, _, _ in fleurs.LANGUAGES.values()}
    assert fleurs.CER_LOCALES == {"cmn_hans_cn", "ja_jp", "ko_kr", "vi_vn"}


def test_wav_duration_reads_float_wav(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(_float_wav(24000))
    assert fleurs.wav_duration(clip) == pytest.approx(1.5)


def test_read_tsv_keeps_raw_and_normalized_text(tmp_path: Path) -> None:
    tsv = tmp_path / "test.tsv"
    tsv.write_text("7\ta.wav\tHello, World.\thello world\th e l l o\t160000\tMALE\n\n", encoding="utf-8")
    assert fleurs.read_tsv(tsv) == [
        {"id": 7, "wav": "a.wav", "raw_transcription": "Hello, World.", "transcription": "hello world"}
    ]


def test_rows_carry_scoring_fields_and_language(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fleurs, "DATA_DIR", tmp_path)
    clips = tmp_path / "raw" / "clips" / "cmn_hans_cn"
    clips.mkdir(parents=True)
    (clips / "a.wav").write_bytes(_float_wav(8000))
    source = fleurs.format_source_row(
        {"id": 1, "wav": "a.wav", "raw_transcription": "你好。", "transcription": "你好"}, "zh", "/audio"
    )
    assert source["expected_answer"] == "你好" and source["duration"] == 0.5
    assert source["task_type"] == "Multilingual-ASR" and source["subset_for_metrics"] == "cmn_hans_cn"
    assert source["extra_fields"]["use_cer"] is True and source["extra_fields"]["src_lang"] == "cmn_hans_cn"

    (row,) = fleurs._with_language(audio_manifest.profile_rows(fleurs.PROFILES, {fleurs.PROFILE: [source]}))
    metadata = row["responses_create_params"]["metadata"]
    assert metadata["audio_path"] == "/audio/cmn_hans_cn/a.wav" and metadata["language"] == "zh"
    assert row["ng_source_row_sha256"] == audio_manifest.source_hash(row["ng_source_row"])


def test_prepare_writes_selected_languages(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fleurs, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fleurs, "OUTPUT_FPATH", tmp_path / "out.jsonl")
    monkeypatch.setattr(fleurs, "LANGUAGES", {"de": ("de_de", "German", 2)})

    def fake_download(locale: str):
        tsv = tmp_path / f"{locale}.tsv"
        tsv.write_text("1\ta.wav\tA.\ta\tx\t1\tM\n2\tb.wav\tB.\tb\tx\t1\tF\n", encoding="utf-8")
        tar_path = tmp_path / f"{locale}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            for name in ("a.wav", "b.wav"):
                payload = _float_wav(1600)
                info = tarfile.TarInfo(f"test/{name}")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        return tsv, tar_path

    monkeypatch.setattr(fleurs, "download_locale", fake_download)
    out = fleurs.prepare(max_samples_per_language=1)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["language"] == "de" and rows[0]["expected_answer"] == "a"
    assert (tmp_path / "raw" / "clips" / "de_de" / "a.wav").is_file()
    assert not (tmp_path / "raw" / "clips" / "de_de" / "b.wav").exists()  # only the kept rows are extracted


def test_prepare_rejects_unexpected_row_count(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fleurs, "DATA_DIR", tmp_path)
    monkeypatch.setattr(fleurs, "LANGUAGES", {"de": ("de_de", "German", 5)})
    tsv = tmp_path / "t.tsv"
    tsv.write_text("1\ta.wav\tA.\ta\tx\t1\tM\n", encoding="utf-8")
    monkeypatch.setattr(fleurs, "download_locale", lambda locale: (tsv, tmp_path / "unused.tar.gz"))
    with pytest.raises(ValueError, match="expected 5 rows"):
        fleurs.prepare()
