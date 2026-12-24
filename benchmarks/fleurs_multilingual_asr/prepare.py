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
"""Prepare FLEURS multilingual ASR (13 languages, test split) for Gym.

Each language's ``test.tsv`` and ``audio/test.tar.gz`` come from the pinned ``google/fleurs`` revision. The clips are
extracted unchanged (16 kHz WAV) under ``data/raw/<locale>/``. Rows follow the NeMo Skills ``fleurs.asr`` layout
(``Multilingual-ASR`` task type, the normalized FLEURS ``transcription`` as reference, CER for scripts without word
boundaries), so ``audio_eval`` scores them like Skills does. Each row also carries ``metadata.language`` (ISO 639-1),
which transcription endpoints use to select the language.
"""

from __future__ import annotations

import struct
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from benchmarks import audio_manifest


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
OUTPUT_FPATH = DATA_DIR / "fleurs_multilingual_asr_benchmark.jsonl"
PROFILES = BENCHMARK_DIR / "profiles.json"
PROFILE = "fleurs-multilingual-asr"
CODE_FILES = (Path(__file__), PROFILES, Path(audio_manifest.__file__))

HF_REPO_ID = "google/fleurs"
HF_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # pragma: allowlist secret (a dataset commit, not a secret)
SPLIT = "test"

# ISO 639-1 code -> (FLEURS locale, display name, test rows at HF_REVISION).
LANGUAGES: dict[str, tuple[str, str, int]] = {
    "en": ("en_us", "English", 647),
    "es": ("es_419", "Spanish", 908),
    "fr": ("fr_fr", "French", 676),
    "it": ("it_it", "Italian", 865),
    "pt": ("pt_br", "Portuguese", 919),
    "ru": ("ru_ru", "Russian", 775),
    "de": ("de_de", "German", 862),
    "ar": ("ar_eg", "Arabic", 428),
    "hi": ("hi_in", "Hindi", 418),
    "zh": ("cmn_hans_cn", "Mandarin Chinese", 945),
    "ja": ("ja_jp", "Japanese", 650),
    "ko": ("ko_kr", "Korean", 382),
    "vi": ("vi_vn", "Vietnamese", 857),
}
# Scored with character error rate (NeMo Skills `fleurs` CER_LOCALES, restricted to LANGUAGES).
CER_LOCALES = frozenset({"cmn_hans_cn", "ja_jp", "ko_kr", "vi_vn"})
# FLEURS' normalized Mandarin `transcription` separates every character with a space ("场 景 在 ..."), while
# transcripts have none. Scoring those spaces as characters (Skills' behavior) roughly doubles the CER, so spaces
# next to Han characters are ignored for Mandarin; spaces around Latin words still count.
CER_WHITESPACE_MODE = {"cmn_hans_cn": "han_adjacent"}

SYSTEM_PROMPT = "You are a helpful assistant. /no_think"
USER_PROMPT = "Transcribe the following audio."


def read_tsv(path: Path) -> list[dict]:
    """Rows of a FLEURS ``<split>.tsv``: id, file name, raw and normalized transcription (in file order)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row_id, wav_name, raw_transcription, transcription, *_ = line.split("\t")
        rows.append(
            {
                "id": int(row_id),
                "wav": wav_name,
                "raw_transcription": raw_transcription,
                "transcription": transcription,
            }
        )
    return rows


def download_locale(locale: str) -> tuple[Path, Path]:
    """Download the locale's ``test.tsv`` and ``audio/test.tar.gz`` (cached by huggingface_hub)."""
    raw = DATA_DIR / "raw"
    tsv = hf_hub_download(
        HF_REPO_ID, f"data/{locale}/{SPLIT}.tsv", repo_type="dataset", revision=HF_REVISION, local_dir=str(raw)
    )
    tar = hf_hub_download(
        HF_REPO_ID,
        f"data/{locale}/audio/{SPLIT}.tar.gz",
        repo_type="dataset",
        revision=HF_REVISION,
        local_dir=str(raw),
    )
    return Path(tsv), Path(tar)


def extract_clips(tar_path: Path, wav_names: set[str], destination: Path) -> None:
    """Extract the listed WAV members unchanged into ``destination`` (skips clips already there)."""
    destination.mkdir(parents=True, exist_ok=True)
    missing = {name for name in wav_names if not (destination / name).is_file()}
    if not missing:
        return
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and name in missing:
                staged = destination / (name + ".tmp")
                staged.write_bytes(tar.extractfile(member).read())
                staged.replace(destination / name)
                missing.discard(name)
    if missing:
        raise FileNotFoundError(f"{tar_path}: {len(missing)} clips missing, e.g. {sorted(missing)[:3]}")


def wav_duration(path: Path) -> float:
    """Duration in seconds from a RIFF/WAVE header (FLEURS clips are 32-bit float WAV, which `wave` cannot read)."""
    with path.open("rb") as stream:
        riff, _, wave_id = struct.unpack("<4sI4s", stream.read(12))
        if riff != b"RIFF" or wave_id != b"WAVE":
            raise ValueError(f"{path} is not a RIFF/WAVE file")
        rate = block_align = None
        while header := stream.read(8):
            chunk_id, size = struct.unpack("<4sI", header)
            if chunk_id == b"fmt ":
                fmt = stream.read(size)
                rate, block_align = struct.unpack("<I", fmt[4:8])[0], struct.unpack("<H", fmt[12:14])[0]
            elif chunk_id == b"data" and rate:
                return size / block_align / rate
            else:
                stream.seek(size + (size & 1), 1)
    raise ValueError(f"{path}: no fmt/data chunk")


def format_source_row(row: dict, iso: str, audio_root: str) -> dict:
    """Source row of one clip in the NeMo Skills ``fleurs.asr`` layout."""
    locale, name, _ = LANGUAGES[iso]
    audio_path = f"{audio_root}/{locale}/{row['wav']}"
    duration = round(wav_duration(DATA_DIR / "raw" / "clips" / locale / row["wav"]), 3)
    return {
        "id": row["id"],
        "expected_answer": row["transcription"],
        "audio_path": audio_path,
        "duration": duration,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT, "audio": {"path": audio_path, "duration": duration}},
        ],
        "language": iso,
        "subset_for_metrics": locale,
        "task_type": "Multilingual-ASR",
        "extra_fields": {
            "src_text": row["transcription"],
            "src_raw_text": row["raw_transcription"],
            "src_lang_name": name,
            "src_lang": locale,
            "use_cer": locale in CER_LOCALES,
            **({"cer_whitespace_mode": CER_WHITESPACE_MODE[locale]} if locale in CER_WHITESPACE_MODE else {}),
        },
        "source_provenance": {"dataset": HF_REPO_ID, "dataset_revision": HF_REVISION, "split": SPLIT},
    }


def _with_language(rows):
    """Add the source row's ISO language to the request metadata (read by transcription model servers)."""
    for row in rows:
        row["responses_create_params"]["metadata"]["language"] = row["language"]
        yield row


is_prepared_data_current = audio_manifest.currency_check(CODE_FILES)


def prepare(
    *,
    audio_root: str | None = None,
    languages: str | list[str] | None = None,
    max_samples_per_language: int | None = None,
) -> Path:
    """Download FLEURS (13 languages, test split, about 5.7 GB of audio) and write the benchmark JSONL.

    Args:
        audio_root: Prefix of the audio paths in the rows (see ``audio_manifest.audio_prefix``).
        languages: Comma-separated ISO codes (or a list) to keep; default all of ``LANGUAGES``.
        max_samples_per_language: Keep only the first N rows of each language (smoke runs). All clips of a selected
            language are still downloaded, since FLEURS ships one archive per language.
    """
    if max_samples_per_language is not None and (
        isinstance(max_samples_per_language, bool)
        or not isinstance(max_samples_per_language, int)
        or max_samples_per_language < 1
    ):
        raise ValueError(f"max_samples_per_language must be a positive integer, got {max_samples_per_language!r}")
    selected = audio_manifest.select(languages, LANGUAGES, "languages", keep_order=True)
    row_audio_root = f"{audio_manifest.audio_prefix(DATA_DIR, audio_root)}/raw/clips"

    sources = []
    for iso in selected:
        locale, _, expected_rows = LANGUAGES[iso]
        tsv, tar = download_locale(locale)
        rows = read_tsv(tsv)
        if len(rows) != expected_rows:
            raise ValueError(f"FLEURS {locale}: expected {expected_rows} rows at {HF_REVISION}, found {len(rows)}")
        rows = rows[:max_samples_per_language]
        extract_clips(tar, {row["wav"] for row in rows}, DATA_DIR / "raw" / "clips" / locale)
        sources.extend(format_source_row(row, iso, row_audio_root) for row in rows)

    prepared = _with_language(audio_manifest.profile_rows(PROFILES, {PROFILE: sources}))
    options = {"audio_root": audio_root, "languages": languages, "max_samples_per_language": max_samples_per_language}
    return audio_manifest.write_rows(OUTPUT_FPATH, prepared, code_files=CODE_FILES, **options)


if __name__ == "__main__":
    print(prepare())
