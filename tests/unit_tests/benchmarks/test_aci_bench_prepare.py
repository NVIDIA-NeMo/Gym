# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from benchmarks.aci_bench import prepare as aci_prepare
from benchmarks.aci_bench.prepare import SOURCE_REVISION, TEST_SETS, prepare, to_gym_row
from nemo_gym.data.prompt import apply_prompt_to_row, load_prompt_config
from resources_servers.aci_bench.task_data import TaskData


BENCHMARK_DIR = Path(aci_prepare.__file__).parent
# How MedHELM's generation adapter assembles the ACI-Bench prompt: the instructions, a blank line, then the input
# and output prefixes around the scenario's input text.
MEDHELM_PROMPT = (
    "Summarize the conversation to generate a clinical note with four sections:\n"
    "1. HISTORY OF PRESENT ILLNESS\n"
    "2. PHYSICAL EXAM\n"
    "3. RESULTS\n"
    "4. ASSESSMENT AND PLAN\n\n"
    "The conversation is:\n"
    "\n"
    "Conversation: Doctor-patient dialogue:\n\n{dialogue}\n"
    "Clinical Note:"
)


def encounter(index=1, test_set="test1"):
    return {
        "file": f"SYN{index:03d}-{test_set}",
        "src": f"[doctor] synthetic dialogue {index} with {{braces}}",
        "tgt": f"Synthetic reference note {index}",
    }


def write_source(folder: Path, *, per_file=40) -> dict[str, str]:
    """Write three synthetic test-set files and return each file's SHA-256."""
    folder.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for file_index, (test_set, (filename, _)) in enumerate(TEST_SETS.items()):
        encounters = [encounter(file_index * 100 + index, test_set) for index in range(per_file)]
        content = json.dumps({"data": encounters}).encode()
        (folder / filename).write_bytes(content)
        checksums[filename] = hashlib.sha256(content).hexdigest()
    return checksums


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_row_carries_the_fields_the_prompt_and_the_verifier_read():
    row = to_gym_row(encounter(), "test1")
    assert row == {
        "uuid": row["uuid"],
        "task_id": "SYN001-test1",
        "encounter_id": "SYN001-test1",
        "test_set": "test1",
        "dialogue": "[doctor] synthetic dialogue 1 with {braces}",
        "reference_note": "Synthetic reference note 1",
    }
    assert row["uuid"] == to_gym_row(encounter(), "test2")["uuid"]
    assert row["uuid"] != to_gym_row(encounter(2), "test1")["uuid"]
    assert TaskData.model_validate(row).reference_note == "Synthetic reference note 1"
    assert "responses_create_params" not in row


@pytest.mark.parametrize("field", ["file", "src", "tgt"])
@pytest.mark.parametrize("value", [None, "", "  ", 7])
def test_encounter_without_a_usable_field_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        to_gym_row(encounter() | {field: value}, "test1")


def test_prompt_template_renders_the_medhelm_prompt():
    row = to_gym_row(encounter(), "test1")
    prompt_config = load_prompt_config(str(BENCHMARK_DIR / "prompt.yaml"))
    rendered = apply_prompt_to_row(row, prompt_config)["responses_create_params"]["input"]
    assert rendered == [{"role": "user", "content": MEDHELM_PROMPT.format(dialogue=row["dialogue"])}]
    assert row["reference_note"] not in rendered[0]["content"]


def test_prepare_reads_the_three_test_sets_in_the_reference_order(tmp_path):
    write_source(tmp_path / "source")
    output = prepare(tmp_path / "out" / "rows.jsonl", tmp_path / "source", revision="another-revision")
    rows = read_rows(output)
    assert len(rows) == 120
    assert [row["test_set"] for row in rows] == ["test1"] * 40 + ["test3"] * 40 + ["test2"] * 40
    assert len({row["encounter_id"] for row in rows}) == 120
    assert len({row["uuid"] for row in rows}) == 120
    assert not output.with_suffix(".jsonl.tmp").exists()
    for row in rows:
        TaskData.model_validate(row)


def test_another_revision_is_announced_and_not_checksummed(tmp_path, capsys):
    write_source(tmp_path)
    prepare(tmp_path / "rows.jsonl", tmp_path, revision="another-revision")
    assert "another-revision, not the pinned" in capsys.readouterr().out


def test_prepared_row_must_satisfy_the_verifier_task_contract():
    with pytest.raises(ValueError):
        TaskData.model_validate(to_gym_row(encounter(), "test1") | {"dialogue": ""})


def test_pinned_revision_checks_each_file(tmp_path):
    checksums = write_source(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path / "rows.jsonl", tmp_path)
    pinned = {test_set: (filename, checksums[filename]) for test_set, (filename, _) in TEST_SETS.items()}
    with patch.object(aci_prepare, "TEST_SETS", pinned):
        assert len(read_rows(prepare(tmp_path / "rows.jsonl", tmp_path))) == 120


def test_wrong_encounter_count_is_rejected(tmp_path):
    write_source(tmp_path, per_file=39)
    with pytest.raises(ValueError, match="39 encounters, expected 40"):
        prepare(tmp_path / "rows.jsonl", tmp_path, revision="another-revision")


def test_repeated_encounter_id_is_rejected(tmp_path):
    write_source(tmp_path)
    first, second = (filename for filename, _ in list(TEST_SETS.values())[:2])
    (tmp_path / second).write_bytes((tmp_path / first).read_bytes())
    with pytest.raises(ValueError, match="not unique"):
        prepare(tmp_path / "rows.jsonl", tmp_path, revision="another-revision")


def test_download_reads_each_file_at_the_requested_revision(tmp_path):
    write_source(tmp_path / "source")
    requested = []

    def urlopen(url, timeout):
        requested.append(url)
        return io.BytesIO((tmp_path / "source" / url.rsplit("/", 1)[1]).read_bytes())

    with patch.object(aci_prepare.urllib.request, "urlopen", urlopen):
        rows = read_rows(prepare(tmp_path / "rows.jsonl", revision="abc123"))
    assert len(rows) == 120
    assert requested == [
        f"https://raw.githubusercontent.com/wyim/aci-bench/abc123/data/challenge_data_json/{filename}"
        for filename, _ in TEST_SETS.values()
    ]


def test_command_line_defaults_to_the_pinned_revision_and_output(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prepare.py"])
    args = aci_prepare._parse_args()
    assert (args.output, args.source_dir, args.revision) == (aci_prepare.OUTPUT_PATH, None, SOURCE_REVISION)
    monkeypatch.setattr(sys, "argv", ["prepare.py", "-o", "rows.jsonl", "-d", "source", "--revision", "x"])
    args = aci_prepare._parse_args()
    assert (args.output, args.source_dir, args.revision) == (Path("rows.jsonl"), Path("source"), "x")


def test_manifest_and_config_state_the_same_protocol_as_the_script():
    manifest = yaml.safe_load((BENCHMARK_DIR / "manifest.yaml").read_text())
    config = yaml.safe_load((BENCHMARK_DIR / "config.yaml").read_text())
    assert manifest["adopted_from"] == {
        "source": aci_prepare.SOURCE_REPOSITORY,
        "ref": SOURCE_REVISION,
        "reconciled": manifest["adopted_from"]["reconciled"],
    }
    assert manifest["canonical_split"] == "test"
    [dataset] = config["aci_bench_resources_server"]["resources_servers"]["aci_bench"]["datasets"]
    assert BENCHMARK_DIR.parents[1] / dataset["jsonl_fpath"] == aci_prepare.OUTPUT_PATH
    assert dataset["prompt_config"] == manifest["standard_prompt_config"] == "benchmarks/aci_bench/prompt.yaml"
    assert config["responses_create_params"] == {"temperature": 0.0, "max_output_tokens": 768}
    assert all(re.fullmatch(r"[0-9a-f]{64}", sha256) for _, sha256 in TEST_SETS.values())
    assert manifest["prompt_source"] == "template"
    assert manifest["primary_metric"] == "mean/jury_score"


def test_benchmark_config_defaults_to_jury_b_and_supports_all_seat_overrides():
    from omegaconf import OmegaConf

    raw = OmegaConf.load(BENCHMARK_DIR / "config.yaml")

    def resolved_models(overrides=None):
        cfg = OmegaConf.merge(raw, overrides or {})
        return [
            OmegaConf.to_container(
                cfg[f"aci_bench_judge_{seat}"]["responses_api_models"]["openai_model"], resolve=True
            )["openai_model"]
            for seat in (1, 2, 3)
        ]

    assert resolved_models() == [
        "openai/openai/gpt-6.2-sol",
        "nvidia/deepseek-ai/deepseek-v4.1-flash-1017",
        "nvidia/zai-org/glm-5.3",
    ]
    assert resolved_models(
        {
            "judge_1_model_name": "openai/gpt-6.2-sol",
            "judge_2_model_name": "deepseek/deepseek-v4.1-flash-1017",
            "judge_3_model_name": "z-ai/glm-5.3",
        }
    ) == [
        "openai/gpt-6.2-sol",
        "deepseek/deepseek-v4.1-flash-1017",
        "z-ai/glm-5.3",
    ]
    assert resolved_models(
        {
            "judge_gpt_model_name": "openai/gpt-6.2-sol",
            "judge_deepseek_model_name": "deepseek/deepseek-v4.1-flash-1017",
            "judge_glm_model_name": "z-ai/glm-5.3",
        }
    ) == [
        "openai/gpt-6.2-sol",
        "deepseek/deepseek-v4.1-flash-1017",
        "z-ai/glm-5.3",
    ]
    # Backwards-compatible MedHELM-proxy override keys still select all three seats.
    assert resolved_models(
        {
            "judge_gpt_model_name": "azure/openai/gpt-4.1",
            "judge_llama_model_name": "nvidia/meta/llama-3.3-70b-instruct",
            "judge_claude_model_name": "azure/anthropic/claude-sonnet-4-6",
        }
    ) == [
        "azure/openai/gpt-4.1",
        "nvidia/meta/llama-3.3-70b-instruct",
        "azure/anthropic/claude-sonnet-4-6",
    ]
