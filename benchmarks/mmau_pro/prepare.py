# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare MMAU-Pro (open-ended and instruction-following audio questions) for Gym.

The rows are the questions of the pinned ``gamma-lab-umd/MMAU-Pro`` revision whose category the ``audio_eval``
server can score: 87 instruction-following questions (deterministic constraint checks) and 625 open-ended questions
(LLM judge). The 4,593 closed-form multiple-choice questions (speech, sound, music, spatial audio and their mixes)
are scored by the official NV-Embed-v2 retrieval metric, which Gym does not provide, so they are not prepared;
``CATEGORIES`` lists what is. ``categories`` narrows the set; the default is both. Audio
(1 to 3 clips per question) is read member by member from the dataset's 47.5 GB ``data.zip`` with HTTP range
requests, so only the selected clips are downloaded, and written unchanged to ``data/audio/data/``.
"""

from __future__ import annotations

import shutil
import stat
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

from benchmarks import audio_manifest


BENCHMARK_DIR = Path(__file__).parent
DATA_DIR = BENCHMARK_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio"
OUTPUT_FPATH = DATA_DIR / "mmau_pro_benchmark.jsonl"
PROFILES = BENCHMARK_DIR / "profiles.json"
CODE_FILES = (Path(__file__), PROFILES, Path(audio_manifest.__file__))

HF_REPO_ID = "gamma-lab-umd/MMAU-Pro"
HF_REVISION = "b8516c217464d53be36d6dc334fda3cd578ed103"
PARQUET_SHA256 = "6a0d3d5ded7ea0ced0aa73365a75804a9eeec19db00216890b2349975d097c97"
ARCHIVE_SHA256 = "8fab3e820b27bf7f239ae74a45a1085f1364b6971a7b5ac53f220d091b9b111c"
# Revision of https://github.com/sonalkum/MMAUPro whose protocol (instruction-following checks, judge prompt) this follows.
OFFICIAL_SCORER_REPO = "sonalkum/MMAUPro"
OFFICIAL_SCORER_REVISION = "960e93a415e2267e987ae242516e21030a7d45dc"

# Exact census of the pinned test.parquet; keeping every category detects upstream drift before rows are written.
PINNED_CATEGORY_COUNTS = {
    "instruction following": 87,
    "multi": 430,
    "music": 1418,
    "music_speech": 46,
    "open": 625,
    "sound": 1048,
    "sound_music": 50,
    "sound_music_speech": 7,
    "sound_speech": 88,
    "spatial_audio": 325,
    "speech": 891,
    "voice_chat": 290,
}
PINNED_TOTAL_ROWS = 5305
PINNED_AUDIO_ARITY_COUNTS = {1: 4849, 2: 430, 3: 26}

# Prepared categories: source category -> (name accepted by ``categories``, profile).
CATEGORY_PROFILES = {
    "instruction following": ("instruction_following", "mmau-pro.instruction_following"),
    "open": ("open_ended", "mmau-pro.open_ended"),
}
CATEGORIES = tuple(name for name, _ in CATEGORY_PROFILES.values())


def validate_census(rows: list[dict[str, Any]]) -> None:
    """Fail if the pinned metadata differs from the released one (rows, categories, audio arity)."""
    if len(rows) != PINNED_TOTAL_ROWS:
        raise ValueError(f"Pinned MMAU-Pro has {len(rows)} rows; expected {PINNED_TOTAL_ROWS}")
    if (counts := Counter(row.get("category") for row in rows)) != Counter(PINNED_CATEGORY_COUNTS):
        raise ValueError(f"Pinned MMAU-Pro category census mismatch: {dict(sorted(counts.items(), key=str))}")
    arity = Counter(len(row.get("audio_path") or []) for row in rows)
    if arity != Counter(PINNED_AUDIO_ARITY_COUNTS):
        raise ValueError(f"Pinned MMAU-Pro audio arity census mismatch: {dict(sorted(arity.items()))}")


def select_categories(categories: str | list[str] | tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Normalize a list or comma-separated string of category names; ``None`` selects all of ``CATEGORIES``."""
    return audio_manifest.select(categories, CATEGORIES, "MMAU-Pro categories", keep_order=True)


def load_rows(categories: str | list[str] | tuple[str, ...] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Read the pinned metadata and return the selected rows per category name, in file order."""
    import pyarrow.parquet as pq

    selected = select_categories(categories)
    path = Path(hf_hub_download(HF_REPO_ID, "test.parquet", repo_type="dataset", revision=HF_REVISION))
    if (digest := audio_manifest.sha256_file(path)) != PARQUET_SHA256:
        raise ValueError(f"MMAU-Pro test.parquet hash mismatch: expected {PARQUET_SHA256}, got {digest}")
    rows = pq.read_table(path).to_pylist()
    validate_census(rows)
    by_category: dict[str, list[dict[str, Any]]] = {name: [] for name in selected}
    for row in rows:
        entry = CATEGORY_PROFILES.get(row["category"])
        if entry and entry[0] in by_category:
            by_category[entry[0]].append(row)
    return by_category


def _safe_relative_path(filename: str) -> PurePosixPath:
    path = PurePosixPath(filename) if isinstance(filename, str) and filename else None
    if path is None or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe MMAU-Pro audio path: {filename!r}")
    return path


def _source_audio_paths(row: dict[str, Any]) -> list[PurePosixPath]:
    paths = row.get("audio_path") or []
    if not isinstance(paths, list) or not 1 <= len(paths) <= 3:
        raise ValueError(f"MMAU-Pro row {row.get('id')!r} must reference between one and three ordered audio files")
    return [_safe_relative_path(path) for path in paths]


def download_audio(rows: list[dict[str, Any]], audio_dir: Path) -> None:
    """Fetch the clips of ``rows`` from the pinned archive by range requests; existing complete files are kept."""
    wanted = list(dict.fromkeys(path for row in rows for path in _source_audio_paths(row)))
    todo = [path for path in wanted if not audio_dir.joinpath(*path.parts).is_file()]
    if todo:
        lfs = (
            HfApi()
            .get_paths_info(HF_REPO_ID, ["data.zip"], repo_type="dataset", revision=HF_REVISION, expand=True)[0]
            .lfs
        )
        if lfs is None or lfs.sha256 != ARCHIVE_SHA256:
            raise ValueError(f"MMAU-Pro data.zip is not the pinned archive {ARCHIVE_SHA256}")
        root = audio_dir.resolve()
        with HfFileSystem().open(f"datasets/{HF_REPO_ID}@{HF_REVISION}/data.zip", "rb", block_size=1 << 20) as stream:
            archive = zipfile.ZipFile(stream)
            members = {info.filename: info for info in archive.infolist()}
            missing = [path.as_posix() for path in todo if path.as_posix() not in members]
            if missing:
                raise FileNotFoundError(f"MMAU-Pro data.zip is missing {len(missing)} clips (first: {missing[:3]})")
            for path in todo:
                info = members[path.as_posix()]
                if info.is_dir() or (info.external_attr >> 16) & 0o170000 == stat.S_IFLNK:
                    raise ValueError(f"Unsafe MMAU-Pro archive member: {info.filename!r}")
                target = audio_dir.joinpath(*path.parts)
                if not target.resolve().is_relative_to(root):
                    raise ValueError(f"MMAU-Pro archive member escapes the audio directory: {info.filename!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                with archive.open(info) as source, partial.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=1 << 20)
                partial.replace(target)
    bad = [str(path) for path in wanted if not (audio_dir.joinpath(*path.parts)).is_file()]
    if bad:
        raise FileNotFoundError(f"Missing MMAU-Pro audio: {len(bad)} files (first: {bad[:3]})")


def _duration_seconds(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate <= 0 or info.frames <= 0:
        raise ValueError(f"MMAU-Pro audio has no valid frames: {path}")
    return round(float(info.frames) / float(info.samplerate), 6)


def mcq_fields(question: str, choices: list[str]) -> dict[str, str]:
    """Option-text fields of the source row (``problem``, ``options`` and one key per option letter)."""
    options = {chr(ord("A") + index): option for index, option in enumerate(choices)}
    options_text = "\n".join(f"{letter}) {option}" for letter, option in options.items())
    question = question.strip("\n")
    return {"problem": f"{question}\n\n{options_text}", "options": options_text, **options}


def format_source_row(row: dict[str, Any], audio_dir: Path, audio_prefix: str) -> dict[str, Any]:
    """One source row; the measured clip durations are kept in order and summed into ``duration``."""
    clips = []
    for relative in _source_audio_paths(row):
        local = audio_dir.joinpath(*relative.parts)
        clips.append({"path": f"{audio_prefix}/{relative.as_posix()}", "duration": _duration_seconds(local)})
    user_message: dict[str, Any] = {"role": "user", "content": row["question"]}
    if len(clips) == 1:
        audio_path: str | list[str] = clips[0]["path"]
        user_message["audio"] = clips[0]
    else:
        audio_path = [clip["path"] for clip in clips]
        user_message["audios"] = clips
    return {
        "expected_answer": row.get("answer"),
        **mcq_fields(row["question"], row.get("choices") or []),
        **{key: value for key, value in row.items() if key not in {"answer", "audio_path"}},
        "source_audio_path": list(row["audio_path"]),
        "dataset_revision": HF_REVISION,
        "official_scorer_repo": OFFICIAL_SCORER_REPO,
        "official_scorer_revision": OFFICIAL_SCORER_REVISION,
        "duration": round(sum(clip["duration"] for clip in clips), 6),
        "audio_path": audio_path,
        "messages": [user_message],
    }


is_prepared_data_current = audio_manifest.currency_check(CODE_FILES)


def prepare(
    *,
    categories: str | list[str] | tuple[str, ...] | None = None,
    audio_root: str | None = None,
    max_samples_per_profile: int | None = None,
) -> Path:
    """Download MMAU-Pro questions and audio and write the combined benchmark JSONL (one profile per category).

    Args:
        categories: ``instruction_following`` and/or ``open_ended`` (a list or a comma-separated string; default:
            both).
        audio_root: Directory the rows use for ``data/audio/`` when the model server sees it somewhere other than
            its local path (for example ``/data/mmau-pro/audio`` when it is mounted there). Default: the absolute
            local path.
        max_samples_per_profile: Keep only the first N rows of each category (smoke runs).
    """
    if max_samples_per_profile is not None and (
        isinstance(max_samples_per_profile, bool)
        or not isinstance(max_samples_per_profile, int)
        or max_samples_per_profile < 1
    ):
        raise ValueError(f"max_samples_per_profile must be a positive integer, got {max_samples_per_profile!r}")
    selected = select_categories(categories)
    by_category = {name: rows[:max_samples_per_profile] for name, rows in load_rows(selected).items()}
    download_audio([row for rows in by_category.values() for row in rows], AUDIO_DIR)

    audio_prefix = audio_manifest.audio_prefix(AUDIO_DIR, audio_root)
    prepared = audio_manifest.profile_rows(
        PROFILES,
        {
            profile: [format_source_row(row, AUDIO_DIR, audio_prefix) for row in by_category[name]]
            for name, profile in CATEGORY_PROFILES.values()
            if name in by_category
        },
    )
    options = {
        "categories": selected if selected != CATEGORIES else None,
        "audio_root": audio_root,
        "max_samples_per_profile": max_samples_per_profile,
    }
    return audio_manifest.write_rows(OUTPUT_FPATH, prepared, code_files=CODE_FILES, **options)
