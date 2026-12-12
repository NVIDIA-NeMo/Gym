# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the MMAU-Pro benchmark: declaration, census, row building, audio extraction, prepare()."""

import asyncio
import json
import wave
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from fastapi import HTTPException

from benchmarks import audio_manifest
from benchmarks.mmau_pro import prepare as mm
from nemo_gym.client.server_client import ServerClient
from nemo_gym.environment.benchmarks import BenchmarkConfig
from nemo_gym.environment.manifest import load_manifest
from nemo_gym.verification.judge import judge_failsafe
from resources_servers.audio_eval._scoring.evaluation.evaluator.mmau_pro import eval_mmau_pro
from resources_servers.audio_eval._scoring.evaluation.metrics.mmau_pro_metrics import MMAUProMetrics
from resources_servers.audio_eval.app import AudioEvalConfig, AudioEvalResourcesServer, AudioEvalVerifyRequest
from resources_servers.audio_eval.score import locate, resolve
from tests.unit_tests.benchmarks.audio_benchmark_helpers import assert_capped_and_remapped_rows


USES_AUDIO_LIBRARIES = True
ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "benchmarks" / "mmau_pro"
NAME = "mmau_pro"


def _row(row_id: str, category: str, audio: list[str], **overrides) -> dict:
    row = {
        "id": row_id,
        "question": "What is said?\n",
        "answer": None if category == "instruction following" else "A pressure cooker.",
        "choices": None if category == "instruction following" else ["A pressure cooker."],
        "category": category,
        "audio_path": audio,
        "task_identifier": "Include Keywords" if category == "instruction following" else None,
    }
    return row | overrides


def _synthetic_rows() -> list[dict]:
    """Two instruction-following rows, two open rows (one with two clips) and a closed-form and a music row."""
    return [
        _row("AIF_0000", "instruction following", ["data/AIF_0000.wav"]),
        _row("o1", "open", ["data/o1.wav"]),
        _row("m1", "music", ["data/m1.wav"]),
        _row("AIF_0001", "instruction following", ["data/AIF_0001.wav"]),
        _row("o2", "open", ["data/o2a.wav", "data/o2b.wav"]),
        _row("s1", "sound", ["data/s1.wav"]),
    ]


def _install_census(monkeypatch, rows: list[dict]) -> None:
    monkeypatch.setattr(mm, "PINNED_TOTAL_ROWS", len(rows))
    monkeypatch.setattr(mm, "PINNED_CATEGORY_COUNTS", dict(Counter(row["category"] for row in rows)))
    monkeypatch.setattr(mm, "PINNED_AUDIO_ARITY_COUNTS", dict(Counter(len(row["audio_path"]) for row in rows)))


def _wav(path_or_buffer, seconds: float = 0.5) -> None:
    with wave.open(path_or_buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b"\x00\x00" * int(8000 * seconds))


def test_declaration_specifics() -> None:
    dataset = BenchmarkConfig.from_config_path(BENCHMARK / "config.yaml").dataset
    manifest = load_manifest(BENCHMARK / "manifest.yaml")
    config = yaml.safe_load((BENCHMARK / "config.yaml").read_text())
    assert {"pyarrow", "soundfile"} <= set(dataset.prepare_dependencies)
    assert manifest.canonical_split == "test" and manifest.prompt_source == "prepared" and manifest.experimental
    assert manifest.licensing == "CC-BY-NC-4.0"
    server = config[f"{NAME}_resources_server"]["resources_servers"]["audio_eval"]
    assert server["judge_model_server"] == {"type": "responses_api_models", "name": "judge_model"}
    assert "judge_model" in config


def test_profile_contracts_resolve_and_match_the_prepared_categories() -> None:
    profiles = audio_manifest.load_profiles(mm.PROFILES)["profiles"]
    assert set(profiles) == {profile for _, profile in mm.CATEGORY_PROFILES.values()}
    assert all(name.startswith("mmau-pro.") for name in profiles)
    instruction, open_ended = profiles["mmau-pro.instruction_following"], profiles["mmau-pro.open_ended"]
    assert set(instruction) == {"prompt_override", "request", "skills"}
    assert instruction["skills"] == {
        "EVAL_ARGS": "++eval_type=mmau-pro",
        "METRICS_TYPE": "mmau_pro_instruction_following",
    }
    assert set(open_ended) == {"judge_prompt_template", "prompt_override", "request", "skills"}
    assert open_ended["skills"] == {"METRICS_TYPE": "mmau_pro_open_ended"}
    template = open_ended["judge_prompt_template"]["user"]
    assert all(token in template for token in ("{question}", "{expected_answer}", "{generation}"))
    for contract in profiles.values():
        controls = audio_manifest.request_controls(contract)
        assert controls["max_output_tokens"] == 20480 and controls["temperature"] == 0.6


def test_constants_describe_the_released_census() -> None:
    assert sum(mm.PINNED_CATEGORY_COUNTS.values()) == mm.PINNED_TOTAL_ROWS == 5305
    assert sum(mm.PINNED_AUDIO_ARITY_COUNTS.values()) == 5305
    assert mm.PINNED_CATEGORY_COUNTS["instruction following"] == 87 and mm.PINNED_CATEGORY_COUNTS["open"] == 625
    assert mm.CATEGORIES == ("instruction_following", "open_ended")


def test_census_detects_row_category_and_arity_drift(monkeypatch) -> None:
    rows = _synthetic_rows()
    _install_census(monkeypatch, rows)
    mm.validate_census(rows)
    with pytest.raises(ValueError, match="has 5 rows"):
        mm.validate_census(rows[1:])
    with pytest.raises(ValueError, match="category census"):
        mm.validate_census([rows[0] | {"category": "speech"}, *rows[1:]])
    with pytest.raises(ValueError, match="arity census"):
        mm.validate_census([rows[0] | {"audio_path": ["a", "b"]}, *rows[1:5], rows[5] | {"audio_path": []}])


def test_select_categories_defaults_to_all_and_rejects_unknown_names() -> None:
    assert mm.select_categories() == mm.CATEGORIES
    assert mm.select_categories("open_ended") == ("open_ended",)
    assert mm.select_categories([" open_ended", "instruction_following", "open_ended"]) == (
        "open_ended",
        "instruction_following",
    )
    for value in ("closed_form", "", [], "open"):
        with pytest.raises(ValueError, match="Empty or unknown"):
            mm.select_categories(value)


def test_mcq_fields_follow_the_source_construction() -> None:
    assert mm.mcq_fields("Why?\n", ["x", "y"]) == {
        "problem": "Why?\n\nA) x\nB) y",
        "options": "A) x\nB) y",
        "A": "x",
        "B": "y",
    }
    assert mm.mcq_fields("Follow it.", []) == {"problem": "Follow it.\n\n", "options": ""}


@pytest.mark.parametrize("path", ["../x.wav", "a/../../x.wav", "/abs.wav", "", None])
def test_audio_paths_must_be_safe_relative_paths(path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        mm._safe_relative_path(path)


def test_source_audio_paths_require_one_to_three_clips() -> None:
    with pytest.raises(ValueError, match="between one and three"):
        mm._source_audio_paths(_row("x", "open", []))
    with pytest.raises(ValueError, match="between one and three"):
        mm._source_audio_paths(_row("x", "open", ["a", "b", "c", "d"]))


def test_source_rows_keep_clip_order_and_measured_durations(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    for name, seconds in (("o1.wav", 0.5), ("o2a.wav", 1.0), ("o2b.wav", 2.0)):
        _wav(str(tmp_path / "data" / name), seconds)
    single = mm.format_source_row(_row("o1", "open", ["data/o1.wav"]), tmp_path, "/data/mm/audio")
    clip = {"path": "/data/mm/audio/data/o1.wav", "duration": 0.5}
    assert single["messages"] == [{"role": "user", "content": "What is said?\n", "audio": clip}]
    assert single["audio_path"] == clip["path"] and single["duration"] == 0.5
    assert single["expected_answer"] == "A pressure cooker." and "answer" not in single
    assert single["problem"] == "What is said?\n\nA) A pressure cooker." and single["A"] == "A pressure cooker."
    assert single["source_audio_path"] == ["data/o1.wav"] and single["dataset_revision"] == mm.HF_REVISION
    assert single["official_scorer_revision"] == mm.OFFICIAL_SCORER_REVISION
    assert "subset_for_metrics" not in single

    double = mm.format_source_row(_row("o2", "open", ["data/o2a.wav", "data/o2b.wav"]), tmp_path, "/p")
    clips = [{"path": "/p/data/o2a.wav", "duration": 1.0}, {"path": "/p/data/o2b.wav", "duration": 2.0}]
    assert double["messages"][0]["audios"] == clips and "audio" not in double["messages"][0]
    assert double["audio_path"] == ["/p/data/o2a.wav", "/p/data/o2b.wav"] and double["duration"] == 3.0

    instruction = mm.format_source_row(_row("o1", "instruction following", ["data/o1.wav"]), tmp_path, "/p")
    assert instruction["expected_answer"] is None and instruction["problem"] == "What is said?\n\n"


def test_duration_rejects_empty_audio(tmp_path: Path) -> None:
    _wav(str(tmp_path / "empty.wav"), 0)
    with pytest.raises(ValueError, match="no valid frames"):
        mm._duration_seconds(tmp_path / "empty.wav")


class _FakeHub:
    """Stands in for the Hugging Face access: serves test.parquet, the archive hash and the archive's bytes."""

    def __init__(self, tmp_path: Path, rows: list[dict]) -> None:
        self.parquet = tmp_path / "test.parquet"
        pq.write_table(pa.Table.from_pylist(rows), self.parquet)
        self.archive = tmp_path / "data.zip"
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr("data/", b"")
            for row in rows:
                for name in row["audio_path"]:
                    with archive.open(name, "w") as member:
                        _wav(member)
        self.opened = 0
        self.archive_sha256 = mm.ARCHIVE_SHA256

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision):
        assert (repo_id, filename, repo_type, revision) == (mm.HF_REPO_ID, "test.parquet", "dataset", mm.HF_REVISION)
        return str(self.parquet)

    def get_paths_info(self, repo_id, paths, *, repo_type, revision, expand):
        assert (repo_id, paths, repo_type, revision, expand) == (
            mm.HF_REPO_ID,
            ["data.zip"],
            "dataset",
            mm.HF_REVISION,
            True,
        )
        return [SimpleNamespace(lfs=SimpleNamespace(sha256=self.archive_sha256))]

    def open(self, path, mode, block_size):
        assert path == f"datasets/{mm.HF_REPO_ID}@{mm.HF_REVISION}/data.zip" and mode == "rb"
        self.opened += 1
        return self.archive.open("rb")


@pytest.fixture
def offline_prepare(tmp_path: Path, monkeypatch) -> tuple[Path, _FakeHub]:
    rows = _synthetic_rows()
    hub = _FakeHub(tmp_path, rows)
    monkeypatch.setattr(mm, "hf_hub_download", hub.hf_hub_download)
    monkeypatch.setattr(mm, "HfApi", lambda: SimpleNamespace(get_paths_info=hub.get_paths_info))
    monkeypatch.setattr(mm, "HfFileSystem", lambda: SimpleNamespace(open=hub.open))
    monkeypatch.setattr(mm, "PARQUET_SHA256", audio_manifest.sha256_file(hub.parquet))
    _install_census(monkeypatch, rows)
    data_dir = tmp_path / "data"
    monkeypatch.setattr(mm, "DATA_DIR", data_dir)
    monkeypatch.setattr(mm, "AUDIO_DIR", data_dir / "audio")
    monkeypatch.setattr(mm, "OUTPUT_FPATH", data_dir / f"{NAME}_benchmark.jsonl")
    return data_dir, hub


def test_load_rows_groups_the_prepared_categories_and_checks_the_hash(offline_prepare, monkeypatch) -> None:
    by_category = mm.load_rows()
    assert {name: [row["id"] for row in rows] for name, rows in by_category.items()} == {
        "instruction_following": ["AIF_0000", "AIF_0001"],
        "open_ended": ["o1", "o2"],
    }
    assert list(mm.load_rows("open_ended")) == ["open_ended"]
    monkeypatch.setattr(mm, "PARQUET_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="hash mismatch"):
        mm.load_rows()


def test_prepare_defaults_to_every_prepared_category(offline_prepare: tuple[Path, _FakeHub]) -> None:
    data_dir, hub = offline_prepare
    output = mm.prepare()
    assert output == data_dir / f"{NAME}_benchmark.jsonl"
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["sample_id"] for row in rows] == [
        "mmau-pro.instruction_following:1",
        "mmau-pro.instruction_following:2",
        "mmau-pro.open_ended:1",
        "mmau-pro.open_ended:2",
    ]
    assert [row["benchmark_profile"] for row in rows] == [row["sample_id"].split(":")[0] for row in rows]
    assert hub.opened == 1
    assert not (data_dir / "audio" / "data" / "m1.wav").exists(), "unprepared categories are not fetched"

    first = rows[0]
    request = first["responses_create_params"]
    assert request["input"][0]["role"] == "system" and "voice-controlled assistant" in request["input"][0]["content"]
    assert request["input"][1] == {"role": "user", "content": "What is said?\n"}
    assert request["metadata"]["audio_path"] == str((data_dir / "audio" / "data" / "AIF_0000.wav").resolve())
    assert Path(request["metadata"]["audio_path"]).is_file()
    assert first["ng_source_row_sha256"] == audio_manifest.source_hash(first["ng_source_row"])

    multi = rows[3]["responses_create_params"]["metadata"]
    assert "audio_path" not in multi and len(json.loads(multi["audio_paths"])) == 2
    assert rows[3]["duration"] == 1.0

    assert mm.is_prepared_data_current(output)
    assert not mm.is_prepared_data_current(data_dir / "other.jsonl")
    mm.prepare()
    assert hub.opened == 1, "existing audio must not be fetched again"


def test_prepare_narrows_by_category(offline_prepare: tuple[Path, _FakeHub]) -> None:
    data_dir, hub = offline_prepare
    output = mm.prepare(categories="open_ended")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row["benchmark_profile"] for row in rows} == {"mmau-pro.open_ended"} and len(rows) == 2
    assert not (data_dir / "audio" / "data" / "AIF_0000.wav").exists()
    assert not mm.is_prepared_data_current(output), "narrowed data must be prepared again by default"
    with pytest.raises(ValueError, match="Empty or unknown"):
        mm.prepare(categories="closed_form")


def test_prepare_with_every_category_listed_is_still_the_default(offline_prepare: tuple[Path, _FakeHub]) -> None:
    assert mm.is_prepared_data_current(mm.prepare(categories=list(mm.CATEGORIES)))


def test_prepare_audio_root_and_row_cap_override(offline_prepare: tuple[Path, _FakeHub]) -> None:
    data_dir, _ = offline_prepare
    output = mm.prepare(audio_root="/data/mm/audio/", max_samples_per_profile=1)
    rows = assert_capped_and_remapped_rows(mm, output, rows=2, audio_path="/data/mm/audio/data/AIF_0000.wav")
    assert [row["sample_id"] for row in rows] == ["mmau-pro.instruction_following:1", "mmau-pro.open_ended:1"]
    assert not (data_dir / "audio" / "data" / "AIF_0001.wav").exists(), "capped runs fetch only the kept rows"


def test_download_rejects_an_unpinned_archive_and_missing_members(offline_prepare, tmp_path: Path) -> None:
    _, hub = offline_prepare
    rows = _synthetic_rows()[:1]
    hub.archive_sha256 = "0" * 64
    with pytest.raises(ValueError, match="not the pinned archive"):
        mm.download_audio(rows, tmp_path / "audio")
    hub.archive_sha256 = mm.ARCHIVE_SHA256
    with pytest.raises(FileNotFoundError, match="missing 1 clips"):
        mm.download_audio([_row("x", "open", ["data/absent.wav"])], tmp_path / "audio")


def test_download_rejects_link_members_and_escaping_names(offline_prepare, tmp_path: Path) -> None:
    _, hub = offline_prepare
    link = zipfile.ZipInfo("data/link.wav")
    link.external_attr = 0o120777 << 16
    with zipfile.ZipFile(hub.archive, "a") as archive:
        archive.writestr(link, "target.wav")
    with pytest.raises(ValueError, match="Unsafe MMAU-Pro archive member"):
        mm.download_audio([_row("x", "open", ["data/link.wav"])], tmp_path / "audio")
    with pytest.raises(ValueError, match="Unsafe MMAU-Pro audio path"):
        mm.download_audio([_row("x", "open", ["../escape.wav"])], tmp_path / "audio")


@pytest.mark.parametrize("cap", [True, False, 1.5, 2.0, "2", 0, -1])
def test_prepare_rejects_a_row_cap_that_is_not_a_positive_integer(
    offline_prepare: tuple[Path, _FakeHub], monkeypatch: pytest.MonkeyPatch, cap: object
) -> None:
    _, hub = offline_prepare

    def no_dataset_access(*args: object, **kwargs: object) -> None:
        raise AssertionError("the dataset was read before the cap was validated")

    monkeypatch.setattr(mm, "hf_hub_download", no_dataset_access)
    with pytest.raises(ValueError, match="positive integer"):
        mm.prepare(max_samples_per_profile=cap)
    assert hub.opened == 0, "an invalid cap is rejected before any dataset access"


def test_no_profile_enables_loop_cleanup() -> None:
    """Primary scores read the original output; loop-cleaned scores belong to the server's auxiliary option."""
    profiles = json.loads(mm.PROFILES.read_text())["profiles"]
    assert set(profiles) == {"mmau-pro.instruction_following", "mmau-pro.open_ended"}
    for contract in profiles.values():
        assert "cleanup_generation_loops" not in json.dumps(contract)


# --- the profiles through the audio_eval server: name lookup, judge path, 422 and masking ---------------------------

JUDGE_SERVER = {"type": "responses_api_models", "name": "judge_model"}
RUBRIC = "CORRECTNESS: {c} - ok\nRELEVANCE: 5 - ok\nCOMPLETENESS: 4 - ok\nCLARITY: 5 - ok\nOVERALL: {o} - fine"


def _make_server(monkeypatch, **config) -> AudioEvalResourcesServer:
    monkeypatch.setattr("resources_servers.audio_eval.app.get_global_config_dict", lambda: {})
    server_client = MagicMock(spec=ServerClient)
    server_client.post = AsyncMock()
    return AudioEvalResourcesServer(
        config=AudioEvalConfig(
            name="audio_eval",
            host="127.0.0.1",
            port=1,
            entrypoint="app.py",
            profile_contracts=str(mm.PROFILES),
            **config,
        ),
        server_client=server_client,
    )


def _judge_reply(content: str, finish: str = "stop") -> MagicMock:
    payload = json.dumps(
        {
            "id": "j",
            "created": 0,
            "model": "judge-model",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        }
    ).encode()
    http = MagicMock()
    http.status = 200
    http.read = AsyncMock(return_value=payload)
    http.content.read = AsyncMock(return_value=payload)
    return http


def _model_response(text: str) -> dict:
    message = {
        "id": "m1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    return {
        "id": "r",
        "created_at": 0,
        "model": "m",
        "object": "response",
        "output": [message],
        "status": "completed",
        "metadata": None,
        "incomplete_details": None,
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


def _prepared_row(tmp_path: Path, category: str, audio: list[str], **overrides) -> dict:
    """A prepared row built from a source row shaped like the released metadata (unused ``kwargs`` keys are None)."""
    (tmp_path / "data").mkdir(exist_ok=True)
    for name in audio:
        _wav(str(tmp_path / "data" / Path(name).name))
    formatted = mm.format_source_row(_row("x", category, audio, **overrides), tmp_path, "/audio")
    name = "instruction_following" if category == "instruction following" else "open_ended"
    profile = dict(mm.CATEGORY_PROFILES.values())[name]
    return next(audio_manifest.profile_rows(mm.PROFILES, {profile: [formatted]}))


def _verify_request(row: dict, text: str) -> AudioEvalVerifyRequest:
    return AudioEvalVerifyRequest.model_validate({**row, "response": _model_response(text)})


def _verify(server: AudioEvalResourcesServer, row: dict, text: str) -> dict:
    return asyncio.run(server.verify(_verify_request(row, text))).model_dump(mode="json")


def test_metrics_names_resolve_through_the_variants_rule() -> None:
    for variant in ("instruction_following", "open_ended"):
        assert resolve("metrics", f"mmau_pro_{variant}") is MMAUProMetrics
    assert resolve("evaluators", "mmau-pro") is eval_mmau_pro
    with pytest.raises(KeyError, match="does not declare the variant"):
        locate("metrics", "mmau_pro_closed_form")


def test_the_server_needs_a_judge_because_one_profile_is_judged(monkeypatch) -> None:
    with pytest.raises(ValueError, match="set judge_model_server"):
        _make_server(monkeypatch)
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    assert {name: profile.judge for name, profile in server._profiles.items()} == {
        "mmau-pro.instruction_following": None,
        "mmau-pro.open_ended": "template",
    }


def test_open_ended_row_is_judged_with_the_question_reference_and_answer(tmp_path: Path, monkeypatch) -> None:
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    row = _prepared_row(tmp_path, "open", ["data/o2a.wav", "data/o2b.wav"])
    server.server_client.post.return_value = _judge_reply(RUBRIC.format(c=4, o=4.5))
    result = _verify(server, row, "A pressure cooker.")
    assert result["audio_judge"] == {"judgement": RUBRIC.format(c=4, o=4.5)} and not result["mask_sample"]
    call = server.server_client.post.call_args.kwargs
    assert call["server_name"] == "judge_model" and call["url_path"] == "/v1/chat/completions"
    body = call["json"].model_dump(exclude_unset=True)
    prompt = body["messages"][0]["content"]
    assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"
    assert "Question: What is said?" in prompt and "Reference answer: A pressure cooker." in prompt
    assert "Model answer: A pressure cooker." in prompt
    assert (body["seed"], body["temperature"]) == (0, 0.0)
    assert json.loads(row["responses_create_params"]["metadata"]["audio_paths"]) == [
        "/audio/data/o2a.wav",
        "/audio/data/o2b.wav",
    ]


def test_open_ended_metrics_are_computed_from_the_judge_reply(tmp_path: Path, monkeypatch) -> None:
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    results = []
    for correctness, overall in ((5, 5), (1, 2)):
        row = _prepared_row(tmp_path, "open", ["data/o1.wav"])
        row["sample_id"] = f"mmau-pro.open_ended:{correctness}"
        server.server_client.post.return_value = _judge_reply(RUBRIC.format(c=correctness, o=overall))
        results.append([_verify(server, row, "an answer")])
    metrics = server.compute_metrics(results)
    prefix = "audio/mmau-pro.open_ended/pass@1/"
    assert metrics[prefix + "avg_correctness"] == metrics[prefix + "success_rate"] == 60.0
    assert metrics[prefix + "avg_overall"] == 70.0
    assert (metrics[prefix + "good_response_rate"], metrics[prefix + "poor_response_rate"]) == (50.0, 50.0)
    assert metrics[prefix + "num_entries"] == 2
    assert not any("instruction_following" in key for key in metrics)


def test_a_source_row_without_a_judged_field_answers_422_and_never_calls_the_judge(tmp_path, monkeypatch) -> None:
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    row = _prepared_row(tmp_path, "open", ["data/o1.wav"])
    del row["ng_source_row"]["expected_answer"]
    row["ng_source_row_sha256"] = audio_manifest.source_hash(row["ng_source_row"])
    with pytest.raises(HTTPException, match="expected_answer") as missing:
        _verify(server, row, "an answer")
    assert missing.value.status_code == 422
    server.server_client.post.assert_not_called()


@pytest.mark.parametrize("reply", [_judge_reply("CORRECTNESS: 5", finish="length"), _judge_reply("")])
def test_an_unusable_judge_reply_masks_the_row_instead_of_scoring_it(tmp_path, monkeypatch, reply) -> None:
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    row = _prepared_row(tmp_path, "open", ["data/o1.wav"])
    server.server_client.post.return_value = reply
    request = _verify_request(row, "an answer")
    failed = json.loads(asyncio.run(judge_failsafe(server.verify)(body=request)).body)
    assert failed["mask_sample"] and failed["failure_kind"] == "judge_failed"
    assert server.compute_metrics([[failed]]) == {}


def test_instruction_following_row_is_scored_without_the_judge(tmp_path: Path, monkeypatch) -> None:
    server = _make_server(monkeypatch, judge_model_server=JUDGE_SERVER)
    kwargs = {"N": None, "N1": None, "N2": None, "keywords": None, "end_phrase": None, "start_phrase": None}
    results = []
    for index, text in enumerate(("no commas here", "a, b", "")):
        row = _prepared_row(
            tmp_path, "instruction following", ["data/AIF_0000.wav"], task_identifier="No Commas", kwargs=kwargs
        )
        row["sample_id"] = f"mmau-pro.instruction_following:{index}"
        results.append([_verify(server, row, text)])
        assert results[-1][0]["audio_judge"] == {}
    server.server_client.post.assert_not_called()
    metrics = server.compute_metrics(results)
    prefix = "audio/mmau-pro.instruction_following/pass@1/"
    assert metrics[prefix + "success_rate"] == pytest.approx(33.33)
    assert metrics[prefix + "num_entries"] == 3
    assert not any("open_ended" in key for key in metrics)
