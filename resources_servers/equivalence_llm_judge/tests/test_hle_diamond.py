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
"""HLE-Diamond benchmark: preparation, config composition and partition slices."""

import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from datasets import Dataset
from omegaconf import OmegaConf
from pydantic import TypeAdapter, ValidationError

import benchmarks.hle_diamond.prepare as prepare_module
import benchmarks.hle_diamond.prepare_opencode_legacy as prepare_opencode_legacy_module
import benchmarks.hle_diamond.prepare_text as prepare_text_module
from nemo_gym.client import ServerClient
from nemo_gym.config import (
    GlobalConfigDictParserConfig,
    ModelServerRef,
    get_first_server_config_dict,
    is_almost_server,
    maybe_get_server_instance_config,
)
from nemo_gym.config.config_types import AlmostServerError
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
)
from nemo_gym.data import build_image_input, fill_prompt, load_prompt_config
from nemo_gym.environment import BENCHMARKS_DIR, BenchmarkConfig, load_manifest, resolve_manifest_config_path
from nemo_gym.environment.benchmarks import _benchmark_config_name, _benchmark_config_paths
from nemo_gym.environment.discovery import _parse_no_environment_tolerating_unset_values
from nemo_gym.environment.validation import _mirror_differences, _resolve_manifest_composition
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.sandbox import resolve_provider_config
from resources_servers.equivalence_llm_judge.app import (
    JudgeEvaluation,
    LLMJudgeResourcesServer,
    LLMJudgeResourcesServerConfig,
    LLMJudgeVerifyRequest,
)
from responses_api_agents.simple_agent.app import SimpleAgentVerifyResponse


REPO_ROOT = Path(__file__).parents[3]
HLE_DIAMOND_DIR = REPO_ROOT / "benchmarks" / "hle_diamond"
HLE_JUDGE_PROMPT = REPO_ROOT / "benchmarks" / "hle" / "prompts" / "judge.txt"
HLE_DIAMOND_PROMPTS = HLE_DIAMOND_DIR / "prompts"
# SYSTEM_PROMPT of hle_eval/run_model_predictions.py in centerforaisafety/hle at the commit named in
# prompts/default.yaml: the string the published table was measured with, single braces included.
UPSTREAM_SYSTEM_PROMPT = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}"
)
IMAGE_DATA_URI = "data:image/png;base64,iVBORw0KGgo="
ROW_FIELDS = [
    "task_id",
    "question",
    "expected_answer",
    "answer_type",
    "uuid",
    "partition",
    "category",
    "raw_subject",
    "has_image",
]


def _source_rows() -> list[dict]:
    """Four rows shaped like cais/hle-diamond: both partitions, both answer types, one image question."""
    common = {"author_name": "A. Author", "rationale": "Because.", "canary": "BENCHMARK DATA SHOULD NEVER APPEAR"}
    return [
        {
            "id": "q-reasoning-text",
            "question": "What is 2+2?",
            "image": "",
            "answer": "4",
            "answer_type": "exactMatch",
            "partition": "reasoning",
            "category": "Math",
            "raw_subject": "Arithmetic",
            **common,
        },
        {
            "id": "q-knowledge-mc",
            "question": "Which is a noble gas? A. Neon B. Iron",
            "image": "",
            "answer": "A",
            "answer_type": "multipleChoice",
            "partition": "knowledge",
            "category": "Chemistry",
            "raw_subject": "Inorganic Chemistry",
            **common,
        },
        {
            "id": "q-reasoning-image",
            "question": "How many squares are in the picture?",
            "image": IMAGE_DATA_URI,
            "answer": "9",
            "answer_type": "exactMatch",
            "partition": "reasoning",
            "category": "Chess/Logic/Puzzle",
            "raw_subject": "Puzzles",
            **common,
        },
        {
            "id": "q-knowledge-text",
            "question": "Who wrote the Aeneid?",
            "image": "",
            "answer": "Virgil",
            "answer_type": "exactMatch",
            "partition": "knowledge",
            "category": "Humanities/Social Science",
            "raw_subject": "Classics",
            **common,
        },
    ]


FIXTURE_EXPECTATION = prepare_module.CorpusExpectation(
    rows=4, partition_counts={"reasoning": 2, "knowledge": 2}, image_rows=1
)


@pytest.fixture
def prepared_env(monkeypatch, tmp_path):
    """Serve an in-memory arrow dataset instead of downloading; redirect outputs to tmp_path."""
    state = {"rows": _source_rows()}
    calls: list[dict] = []

    def fake_load_dataset(path, split=None, revision=None, token=None, **kwargs):
        calls.append({"path": path, "split": split, "revision": revision, "token": token})
        rows = state["rows"]
        return Dataset.from_dict({column: [row[column] for row in rows] for column in rows[0]})

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        "nemo_gym.config.global_config.maybe_get_global_config_dict", lambda: {"hf_token": "hf-fixture"}
    )
    monkeypatch.setattr(prepare_module, "EXPECTED_CORPUS", FIXTURE_EXPECTATION)
    monkeypatch.setattr(prepare_module, "OUTPUT_FPATH", tmp_path / "hle_diamond_benchmark.jsonl")
    monkeypatch.setattr(prepare_module, "OUTPUT_TEXT_FPATH", tmp_path / "hle_diamond_benchmark_text.jsonl")
    monkeypatch.setattr(
        prepare_module, "OUTPUT_OPENCODE_FPATH", tmp_path / "hle_diamond_benchmark_opencode_full.jsonl"
    )
    return state, calls


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TestPrepare:
    def test_full_set_materializes_prompt_and_image_blocks(self, prepared_env, capsys):
        _, calls = prepared_env

        output = prepare_module.prepare()

        assert output == prepare_module.OUTPUT_FPATH
        assert calls == [
            {
                "path": "cais/hle-diamond",
                "split": "test",
                "revision": prepare_module.REVISION,
                "token": "hf-fixture",
            }
        ]
        rows = _read_rows(output)
        assert [list(row) for row in rows] == [ROW_FIELDS + ["responses_create_params"]] * 4
        assert all(row["task_id"] == row["uuid"] for row in rows)
        by_id = {row["uuid"]: row for row in rows}

        image_row = by_id["q-reasoning-image"]
        assert image_row["has_image"] is True
        system, user = image_row["responses_create_params"]["input"]
        assert system["role"] == "system" and "Explanation:" in system["content"]
        assert user == {
            "role": "user",
            "content": [
                {"type": "input_text", "text": image_row["question"]},
                {"type": "input_image", "image_url": IMAGE_DATA_URI, "detail": "high"},
            ],
        }

        text_row = by_id["q-knowledge-mc"]
        assert text_row["has_image"] is False
        assert text_row["responses_create_params"]["input"][1] == {"role": "user", "content": text_row["question"]}
        assert (text_row["answer_type"], text_row["partition"]) == ("multipleChoice", "knowledge")
        assert (text_row["expected_answer"], text_row["category"]) == ("A", "Chemistry")

        serialized = output.read_text(encoding="utf-8")
        for leaked in ("rationale", "author_name", "canary", "A. Author", "BENCHMARK DATA"):
            assert leaked not in serialized
        assert serialized.count(IMAGE_DATA_URI) == 1
        assert "Wrote 4 problems" in capsys.readouterr().out

    def test_opencode_prompt_keeps_every_row_in_one_user_turn_with_the_image_block(self, prepared_env, capsys):
        """The OpenCode adapter forwards only the user turn, so the full set for opencode_full.yaml
        folds the instruction after the question (prompts/opencode.yaml) and carries the image in that same turn."""
        output = prepare_opencode_legacy_module.prepare()

        assert output == prepare_module.OUTPUT_OPENCODE_FPATH
        rows = _read_rows(output)
        assert [row["uuid"] for row in rows] == [row["id"] for row in _source_rows()]
        assert [list(row) for row in rows] == [ROW_FIELDS + ["responses_create_params"]] * 4
        for row in rows:
            (user,) = row["responses_create_params"]["input"]
            assert user["role"] == "user"
        by_id = {row["uuid"]: row for row in rows}
        folded = by_id["q-reasoning-image"]["question"] + "\n\n" + UPSTREAM_SYSTEM_PROMPT
        assert by_id["q-reasoning-image"]["responses_create_params"]["input"] == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": folded},
                    {"type": "input_image", "image_url": IMAGE_DATA_URI, "detail": "high"},
                ],
            }
        ]
        assert by_id["q-knowledge-mc"]["responses_create_params"]["input"] == [
            {"role": "user", "content": by_id["q-knowledge-mc"]["question"] + "\n\n" + UPSTREAM_SYSTEM_PROMPT}
        ]
        written = capsys.readouterr().out
        assert "Wrote 4 problems" in written and "(1 with an image)" in written
        assert prepare_module.OUTPUT_FPATH.exists() is False  # the default file is not touched

        assert [row["uuid"] for row in _read_rows(prepare_opencode_legacy_module.main(["--limit", "1"]))] == [
            "q-reasoning-text"
        ]
        with pytest.raises(SystemExit):
            prepare_opencode_legacy_module.main(["--prompt", "opencode"])
        assert "unrecognized arguments: --prompt" in capsys.readouterr().err

    def test_text_only_drops_image_rows_and_keeps_raw_fields(self, prepared_env):
        output = prepare_text_module.prepare()

        assert output == prepare_module.OUTPUT_TEXT_FPATH
        rows = _read_rows(output)
        assert [row["uuid"] for row in rows] == ["q-reasoning-text", "q-knowledge-mc", "q-knowledge-text"]
        assert [list(row) for row in rows] == [ROW_FIELDS] * 3
        assert all(row["task_id"] == row["uuid"] for row in rows)
        assert all(row["has_image"] is False for row in rows)
        assert IMAGE_DATA_URI not in output.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda rows: rows[:-1], "3 rows loaded, expected 4"),
            (
                lambda rows: [{**r, "partition": "reasoning"} if r["id"] == "q-knowledge-text" else r for r in rows],
                "partition split",
            ),
            (lambda rows: [{**r, "image": ""} for r in rows], "0 image rows, expected 1"),
            (
                lambda rows: [{**r, "id": "q-reasoning-text"} if r["id"] == "q-knowledge-text" else r for r in rows],
                "3 unique ids across 4 rows",
            ),
        ],
        ids=["row_count", "partition_split", "image_count", "duplicate_ids"],
    )
    def test_incomplete_corpus_fails_closed_before_writing(self, prepared_env, mutate, message):
        state, _ = prepared_env
        state["rows"] = mutate(_source_rows())

        with pytest.raises(ValueError, match=message):
            prepare_module.prepare()
        with pytest.raises(ValueError, match=message):
            prepare_text_module.prepare()

        assert not prepare_module.OUTPUT_FPATH.exists()
        assert not prepare_module.OUTPUT_TEXT_FPATH.exists()

    def test_limit_is_the_only_subset_mechanism_and_bypasses_the_check_loudly(self, prepared_env, capsys):
        state, _ = prepared_env
        state["rows"] = _source_rows()[:-1]  # incomplete corpus (2 text + 1 image rows): only --limit may write it

        output = prepare_text_module.prepare(limit=1)

        # The limit applies after the text filter, so the two text rows truncate to the first one.
        assert [row["uuid"] for row in _read_rows(output)] == ["q-reasoning-text"]
        out = capsys.readouterr().out
        assert "skipping the corpus completeness check" in out
        # Skipped images are counted from the source rows, not inflated by the limit-trimmed text row.
        assert "Wrote 1 problems" in out and "(skipped 1 image questions, limited to 1)" in out

    def test_limit_truncates_the_full_set_and_a_limit_above_the_corpus_writes_every_row(self, prepared_env, capsys):
        full = _read_rows(prepare_module.prepare(limit=1))
        assert [row["uuid"] for row in full] == ["q-reasoning-text"]
        assert list(full[0]) == ROW_FIELDS + ["responses_create_params"]
        assert "(0 with an image, limited to 1)" in capsys.readouterr().out

        text = _read_rows(prepare_text_module.prepare(limit=10))
        assert [row["uuid"] for row in text] == ["q-reasoning-text", "q-knowledge-mc", "q-knowledge-text"]
        out = capsys.readouterr().out
        assert (
            "writing a SUBSET" in out
            and "Wrote 3 problems" in out
            and "(skipped 1 image questions, limited to 10)" in out
        )

    def test_prepare_text_script_parses_limit_and_refuses_other_arguments(self, prepared_env, capsys):
        output = prepare_text_module.main(["--limit", "1"])
        assert [row["uuid"] for row in _read_rows(output)] == ["q-reasoning-text"]

        with pytest.raises(SystemExit):
            prepare_text_module.main(["--text-only"])
        assert "unrecognized arguments: --text-only" in capsys.readouterr().err

    @pytest.mark.parametrize("limit", [0, -1, True, 2.5, "3"], ids=["zero", "negative", "bool", "float", "str"])
    def test_invalid_limit_is_rejected_before_any_download(self, monkeypatch, limit):
        def refuse(*args, **kwargs):
            raise AssertionError("load_dataset must not be called for invalid arguments")

        monkeypatch.setattr("datasets.load_dataset", refuse)
        with pytest.raises(ValueError, match="positive integer"):
            prepare_module.prepare(limit=limit)
        with pytest.raises(ValueError, match="prompt must be one of"):
            prepare_module.prepare(prompt="pi")

    @pytest.mark.parametrize("argv", [["--limit", "0"], ["--limit", "-1"], ["--limit", "abc"], ["--limit", "1.5"]])
    def test_cli_rejects_non_positive_limit_at_parse_time(self, argv, capsys):
        with pytest.raises(SystemExit):
            prepare_module.build_parser().parse_args(argv)
        assert "positive integer" in capsys.readouterr().err

    def test_cli_accepts_text_only_prompt_and_limit(self):
        args = prepare_module.build_parser().parse_args(["--text-only", "--limit", "3"])
        assert (args.text_only, args.limit, args.prompt) == (True, 3, "default")
        assert prepare_module.build_parser().parse_args(["--prompt", "opencode"]).prompt == "opencode"
        assert prepare_module.build_parser().parse_args([]).limit is None


class TestPrompts:
    def test_default_prompt_renders_the_upstream_system_prompt_verbatim(self):
        prompt = load_prompt_config(str(HLE_DIAMOND_PROMPTS / "default.yaml"))

        system, user = fill_prompt(prompt, {"question": "What is 2+2?"})

        assert system == {"role": "system", "content": UPSTREAM_SYSTEM_PROMPT}
        assert user == {"role": "user", "content": "What is 2+2?"}
        # The file holds nothing but the two templates; its braces are doubled only for str.format_map.
        shipped = yaml.safe_load((HLE_DIAMOND_PROMPTS / "default.yaml").read_text(encoding="utf-8"))
        assert shipped == {
            "system": UPSTREAM_SYSTEM_PROMPT.replace("{", "{{").replace("}", "}}"),
            "user": "{question}",
        }

    def test_opencode_prompt_folds_the_verbatim_instruction_after_the_question(self):
        prompt = load_prompt_config(str(HLE_DIAMOND_PROMPTS / "opencode.yaml"))

        assert prompt.system is None
        (user,) = fill_prompt(prompt, {"question": "What is 2+2?"})
        assert user == {"role": "user", "content": "What is 2+2?\n\n" + UPSTREAM_SYSTEM_PROMPT}

    def test_prepare_bakes_exactly_the_upstream_system_prompt(self, prepared_env):
        assert prepare_module.PROMPT_CONFIG_FPATH == HLE_DIAMOND_PROMPTS / "default.yaml"

        rows = _read_rows(prepare_module.prepare())

        assert [row["responses_create_params"]["input"][0] for row in rows] == [
            {"role": "system", "content": UPSTREAM_SYSTEM_PROMPT}
        ] * 4


# benchmark name -> (dataset name, agent, prompt_config)
LISTED_BENCHMARKS = {
    "hle_diamond": ("hle_diamond", "hle_diamond_equivalence_llm_judge_simple_agent", None),
    "hle_diamond/text": (
        "hle_diamond_text",
        "hle_diamond_text_equivalence_llm_judge_simple_agent",
        "benchmarks/hle_diamond/prompts/default.yaml",
    ),
    "hle_diamond/opencode": (
        "hle_diamond_text",
        "hle_diamond_opencode_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/pi": ("hle_diamond_text", "hle_diamond_pi_agent", "benchmarks/hle_diamond/prompts/opencode.yaml"),
    # The tool presets restate the dataset with their own taskset, so they are listed too.
    "hle_diamond/opencode_search": (
        "hle_diamond_text",
        "hle_diamond_opencode_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/pi_search": (
        "hle_diamond_text",
        "hle_diamond_pi_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/opencode_hle_tools": (
        "hle_diamond_text",
        "hle_diamond_opencode_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    # opencode_hle_tools on other harnesses: each restates the dataset under its renamed agent, so it is listed.
    "hle_diamond/pi_hle_tools": (
        "hle_diamond_text",
        "hle_diamond_pi_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/hermes_hle_tools": (
        "hle_diamond_text",
        "hle_diamond_hermes_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/codex_hle_tools": (
        "hle_diamond_text",
        "hle_diamond_codex_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/openclaw_hle_tools": (
        "hle_diamond_text",
        "hle_diamond_openclaw_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/opencode_reference": (
        "hle_diamond_text",
        "hle_diamond_opencode_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    # The deprecated relay presets keep their agent names.
    "hle_diamond/opencode_legacy_agent": (
        "hle_diamond_text",
        "hle_diamond_opencode_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/pi_legacy_agent": (
        "hle_diamond_text",
        "hle_diamond_pi_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    # The search copies restate the dataset with their search preset's taskset.
    "hle_diamond/opencode_search_legacy_agent": (
        "hle_diamond_text",
        "hle_diamond_opencode_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/pi_search_legacy_agent": (
        "hle_diamond_text",
        "hle_diamond_pi_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/opencode_reference_legacy_agent": (
        "hle_diamond_text",
        "hle_diamond_opencode_reference_agent",
        "benchmarks/hle_diamond/prompts/opencode.yaml",
    ),
    "hle_diamond/opencode_full": ("hle_diamond_opencode_full", "hle_diamond_opencode_full_agent", None),
    # It restates opencode_full's dataset with its own taskset, so it is listed too.
    "hle_diamond/opencode_search_full": ("hle_diamond_opencode_full", "hle_diamond_opencode_full_agent", None),
    "hle_diamond/opencode_hle_tools_full": (
        "hle_diamond_opencode_full",
        "hle_diamond_opencode_reference_agent",
        None,
    ),
}
# The full set's dataset entry; each preset over it names its own taskset.
FULL_OPENCODE_DATASET = {
    "name": "hle_diamond_opencode_full",
    "type": "benchmark",
    "jsonl_fpath": "benchmarks/hle_diamond/data/hle_diamond_benchmark_opencode_full.jsonl",
    "prompt_config": None,
    "prepare_script": "benchmarks/hle_diamond/prepare_opencode_legacy.py",
    "num_repeats": 1,
}
JUDGE_SERVER = "hle_diamond_equivalence_llm_judge_resources_server"
# Harnesses that give the model no tools of their own.
NO_TOOL_HARNESSES = frozenset({"simple_agent"})
REFERENCE_AGENT = "hle_diamond_opencode_reference_agent"
PI_REFERENCE_AGENT = "hle_diamond_pi_reference_agent"
HERMES_REFERENCE_AGENT = "hle_diamond_hermes_reference_agent"
CODEX_REFERENCE_AGENT = "hle_diamond_codex_reference_agent"
OPENCLAW_REFERENCE_AGENT = "hle_diamond_openclaw_reference_agent"
FULL_AGENT = "hle_diamond_opencode_full_agent"
# The six *_hle_tools presets on the text rows, each with the agent it starts.
HLE_TOOLS_PRESETS = {
    "opencode_hle_tools.yaml": REFERENCE_AGENT,
    "opencode2_hle_tools.yaml": REFERENCE_AGENT,
    "pi_hle_tools.yaml": PI_REFERENCE_AGENT,
    "hermes_hle_tools.yaml": HERMES_REFERENCE_AGENT,
    "codex_hle_tools.yaml": CODEX_REFERENCE_AGENT,
    "openclaw_hle_tools.yaml": OPENCLAW_REFERENCE_AGENT,
}
OPENCODE_SCIENCE_DOCKERFILE = (
    REPO_ROOT / "responses_api_agents" / "opencode_sandboxed_agent" / "offline_science_image" / "Dockerfile"
)
PI_SCIENCE_PACKAGE = (
    REPO_ROOT / "responses_api_agents" / "pi_sandboxed_agent" / "offline_science_image" / "package.json"
)
REFERENCE_IMAGE_DIR = REPO_ROOT / "responses_api_agents" / "opencode_sandboxed_agent" / "hle_reference_image"
ENVIRONMENT_NOTE = "/tmp/nemo-gym-environment.txt"
ACK_ENV = "HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS"


def _resolve_paths(config_paths: list[str]):
    """Compose config paths in the given order the way listing does (runtime-only values tolerated)."""
    initial = OmegaConf.merge(GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT, {"config_paths": config_paths})
    return _parse_no_environment_tolerating_unset_values(initial)


def _resolve(*config_files: str):
    """Resolve hle_diamond config files, in the given order, the way listing does."""
    return _resolve_paths([f"benchmarks/hle_diamond/{name}" for name in config_files])


class TestConfigs:
    def test_listed_benchmarks_resolve_and_the_judge_override_is_not_one(self):
        paths = [p for p in _benchmark_config_paths(BENCHMARKS_DIR) if p.is_relative_to(HLE_DIAMOND_DIR)]
        names = {_benchmark_config_name(p.relative_to(BENCHMARKS_DIR)): p for p in paths}

        # Every preset that declares or restates a dataset is listed (by path here; a manifest's config is listed
        # under its catalog name); judge_openai.yaml must never be listed.
        assert set(names) == set(LISTED_BENCHMARKS)
        for name, (dataset, agent, prompt_config) in LISTED_BENCHMARKS.items():
            benchmark = BenchmarkConfig.from_config_path(names[name], strict=False)
            resolved_prompt = benchmark.dataset.prompt_config and str(benchmark.dataset.prompt_config)
            assert (benchmark.name, benchmark.agent_name, resolved_prompt, benchmark.num_repeats) == (
                dataset,
                agent,
                prompt_config,
                1,
            )

    @pytest.mark.parametrize(
        ("variant", "agent"),
        [("opencode_search", "hle_diamond_opencode_agent"), ("pi_search", "hle_diamond_pi_agent")],
    )
    def test_search_presets_resolve_with_the_hle_diamond_exclusion_list(self, variant, agent):
        benchmark = BenchmarkConfig.from_config_path(HLE_DIAMOND_DIR / f"{variant}.yaml", strict=False)
        assert (benchmark.name, benchmark.agent_name, benchmark.num_repeats) == ("hle_diamond_text", agent, 1)

        tavily = get_first_server_config_dict(_resolve(f"{variant}.yaml"), "tavily")
        assert tavily["exclude_domains_file_path"] == "benchmarks/hle_diamond/search_exclusions.json"

    def test_hle_tools_preset_wires_exactly_the_upstream_tool_server(self, monkeypatch):
        """opencode_hle_tools: opencode_reference.yaml's agent session (the reference image under upstream's
        egress policy) with one tool server, the hle_web_tools instance over MCP, and no Tavily resource; the
        reference agent's knobs (egress, address exposure, MCP timeout, image) are the same, and only the tool
        server and the note differ. The note is the reference note with the two tools named as OpenCode shows
        them (<grant>_<tool>)."""
        monkeypatch.delenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", raising=False)
        benchmark = BenchmarkConfig.from_config_path(HLE_DIAMOND_DIR / "opencode_hle_tools.yaml", strict=False)
        assert (benchmark.name, benchmark.agent_name, benchmark.num_repeats) == (
            "hle_diamond_text",
            REFERENCE_AGENT,
            1,
        )

        resolved = _resolve("opencode_hle_tools.yaml")
        assert list(resolved[REFERENCE_AGENT]["responses_api_agents"]) == ["opencode_agent"]
        # Only the reference agent and the web_tools server are started: no search agent, no Tavily resource.
        assert resolved["hle_diamond_opencode_agent"] is None and resolved["tavily"] is None
        env_server = resolved["hle_diamond_equivalence_llm_judge_environment_server"]["environment_servers"]
        assert list(env_server) == ["single_agent_turn_legacy"]
        assert env_server["single_agent_turn_legacy"]["agent_server"]["name"] == REFERENCE_AGENT
        agent = get_first_server_config_dict(resolved, REFERENCE_AGENT)
        assert agent["tool_servers"] == [{"type": "resources_servers", "name": "web_tools"}]
        assert (agent["network_access"], agent["sandbox_provider"]) == ("model_and_tools", "sandbox")
        # The sandbox reaches the tool server by address, so the Resources servers leave loopback too.
        assert list(resolved["absolute_ip_server_types"]) == ["responses_api_models", "resources_servers"]
        assert agent["mcp_tool_timeout_seconds"] == 300  # web_fetch of a long page or PDF
        assert agent["sandbox_config"]["image"] == "gym-opencode-hle-reference:local"
        note = agent["system_prompt"]
        assert "disabled" in note and "no downloads and no package installation" in note and "Tavily" not in note
        assert "web_search" in note and "web_fetch" in note
        assert "web_tools_web_search" in note and "web_tools_web_fetch" in note  # the names the model sees
        assert "files" not in agent["sandbox_config"]  # the note is the prompt
        # The effort travels on the model server's extra_body (TestReasoningEffort), not on an OpenCode option.
        assert "provider" not in agent["opencode_config"]
        assert list(resolved["web_tools"]["resources_servers"]) == ["hle_web_tools"]
        tools = get_first_server_config_dict(resolved, "web_tools")
        assert tools["expose_tools_over_mcp"] is True
        assert "blocklist_file_path" not in tools  # the server's pinned upstream copy, not a per-preset list

        # Everything but the tool server and the note is opencode_reference.yaml's.
        reference = OmegaConf.to_container(
            get_first_server_config_dict(_resolve("opencode_reference.yaml"), REFERENCE_AGENT)
        )
        agent_dict = OmegaConf.to_container(agent)
        differing = {key for key in set(agent_dict) | set(reference) if agent_dict.get(key) != reference.get(key)}
        assert differing - {"port"} == {"tool_servers", "system_prompt", "datasets"}
        # The same rows, filed under the taskset of these tools: the restated dataset differs in its taskset alone.
        assert [dataset["taskset"] for dataset in agent_dict["datasets"]] == ["hle_diamond/text/with_tools"]
        assert [dataset | {"taskset": None} for dataset in agent_dict["datasets"]] == [
            dataset | {"taskset": None} for dataset in reference["datasets"]
        ]

    @pytest.mark.parametrize(
        ("preset", "default_host"),
        [("opencode_hle_tools.yaml", None), *((preset, "192.0.2.20") for preset in HLE_TOOLS_PRESETS)],
    )
    def test_hle_tools_sandbox_reaches_exactly_the_model_server_and_the_tool_server(
        self, monkeypatch, preset, default_host
    ):
        """`absolute_ip_server_types` moves every model and Resources server to the routable address, and an
        explicit `default_host` moves every server without a host of its own; the egress policy then opens that
        address on every port. The judge resources server (config.yaml), the judge model (judge_openai.yaml) and
        the Environment Server (preset) pin their own loopback host, and a server's own host wins either way, so
        the sandbox reaches exactly two servers: the model server and web_tools. Every *_hle_tools preset is
        parsed under an explicit `default_host`, the only case in which its Environment Server pin decides the
        address (the offline listing parse gives every server loopback, pinned or not)."""
        import nemo_gym.config.global_config as global_config
        from nemo_gym.config import GlobalConfigDictParser

        for name, value in {
            "TAVILY_API_KEY": "unused",
            "OPENSANDBOX_API_KEY": "unused",
            "OPENSANDBOX_DOMAIN": "unused.invalid",
        }.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_MODEL", raising=False)
        monkeypatch.setattr(global_config, "gethostbyname", MagicMock(return_value="192.0.2.20"))
        monkeypatch.setattr(global_config, "_find_open_port_using_range", MagicMock(side_effect=range(12000, 13000)))
        initial = OmegaConf.merge(
            GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
            {
                "config_paths": [
                    f"benchmarks/hle_diamond/{preset}",
                    "benchmarks/hle_diamond/judge_openai.yaml",
                ]
            },
            {"default_host": default_host} if default_host else {},
        )
        # The full parse (not the offline listing parse, which skips the use_absolute_ip host lookup).
        config = GlobalConfigDictParser().parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=initial,
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                dotenv_path=None,
            )
        )

        # Every started server, not a list of names: a server added to the composition must not take the routable
        # address unnoticed.
        hosts = {
            instance.name: instance.get_inner_run_server_config_dict()["host"]
            for instance in GlobalConfigDictParser().filter_for_server_instance_configs(config)
        }
        assert {name for name, host in hosts.items() if host != "127.0.0.1"} == {"policy_model", "web_tools"}
        assert hosts["policy_model"] == hosts["web_tools"] == "192.0.2.20"
        assert {JUDGE_SERVER, "hle_diamond_judge_model", HLE_TOOLS_PRESETS[preset]} <= set(hosts)
        assert config["head_server"]["host"] == "127.0.0.1"

    def test_hle_tools_judge_reads_the_bare_question_under_upstreams_output_cap(self):
        """Upstream's judge sees question['question'] and runs under max_completion_tokens=4096. The opencode
        prompt folds the answer-format instruction after the question in the one user message, so the preset's
        regex cuts it off; a bare question (the default prompt's user message) passes through unchanged."""
        from resources_servers.equivalence_llm_judge.app import _extract_question_text

        judge = get_first_server_config_dict(_resolve("opencode_hle_tools.yaml"), JUDGE_SERVER)
        assert OmegaConf.to_container(judge["judge_responses_create_params"]) == {
            "input": [],
            "max_output_tokens": 4096,
        }
        regex = judge["question_extract_regex"]
        question = "What is 2+2?\n\nAnswer in words: is it four?"
        for prompt_file in ("opencode.yaml", "default.yaml"):
            prompt = load_prompt_config(str(HLE_DIAMOND_PROMPTS / prompt_file))
            params = NeMoGymResponseCreateParamsNonStreaming(input=fill_prompt(prompt, {"question": question}))
            assert _extract_question_text(params, regex) == question, prompt_file
        # opencode_hle_tools_full inherits the regex over the materialized full set, whose image rows carry the
        # same user text as an input_text part next to the input_image block.
        materialized = build_image_input(load_prompt_config(str(HLE_DIAMOND_PROMPTS / "opencode.yaml")), question, "x")
        assert [part["type"] for part in materialized[0]["content"]] == ["input_text", "input_image"]
        assert _extract_question_text(NeMoGymResponseCreateParamsNonStreaming(input=materialized), regex) == question
        # The other presets keep the judge's defaults (the whole last user message, no output cap).
        reference = get_first_server_config_dict(_resolve("opencode_reference.yaml"), JUDGE_SERVER)
        assert reference["question_extract_regex"] is None
        assert OmegaConf.to_container(reference["judge_responses_create_params"]) == {"input": []}

    @pytest.mark.parametrize(
        ("config_file", "with_search", "taskset"),
        [
            ("opencode_full.yaml", False, "hle_diamond/code_execution"),
            ("opencode_search_full.yaml", True, "hle_diamond/tavily_search"),
        ],
    )
    def test_full_presets_swap_only_the_dataset_of_the_opencode_agent(self, config_file, with_search, taskset):
        """The deprecated 1000-row variants keep opencode_sandboxed_agent (the session preset over the full set is
        opencode_hle_tools_full, below) with the relay presets' effort, tools and network policy over the
        OpenCode-prompted full set with no rollout-time prompt; opencode_search_full restates opencode_full's dataset
        with its own taskset, because it gives the model search."""
        resolved = _resolve(config_file)
        agent = get_first_server_config_dict(resolved, FULL_AGENT)

        assert [dict(dataset) for dataset in agent["datasets"]] == [{**FULL_OPENCODE_DATASET, "taskset": taskset}]
        assert agent["opencode_config"]["provider"]["nemo_gym"]["models"]["dummy_model"]["options"] == {
            "reasoningEffort": "high"
        }
        if with_search:
            assert [server["name"] for server in agent["tool_servers"]] == ["tavily"]
            assert agent["network_access"] == "model_and_tools"
            assert "Tavily" in agent["sandbox_config"]["files"]["/tmp/nemo-gym-environment.txt"]
            tavily = get_first_server_config_dict(resolved, "tavily")
            assert tavily["exclude_domains_file_path"] == "benchmarks/hle_diamond/search_exclusions.json"
            # opencode_search_full restates the session preset's Tavily server and note; keep the
            # copies equal.
            search = _resolve("opencode_search.yaml")

            def settings(server):  # host and port are assigned per resolve
                return {key: value for key, value in server.items() if key not in ("host", "port")}

            assert settings(tavily) == settings(get_first_server_config_dict(search, "tavily"))
            assert (
                agent["sandbox_config"]["files"]["/tmp/nemo-gym-environment.txt"]
                == (get_first_server_config_dict(search, "hle_diamond_opencode_agent")["system_prompt"])
            )
        else:
            assert "tool_servers" not in agent and agent["network_access"] == "model_only"
        benchmark = BenchmarkConfig.from_config_path(HLE_DIAMOND_DIR / config_file, strict=False)
        assert (benchmark.name, benchmark.agent_name, benchmark.dataset.prompt_config) == (
            "hle_diamond_opencode_full",
            FULL_AGENT,
            None,
        )
        # Still behind the legacy_agent /run relay, and the session agent of the text presets is not composed.
        assert list(resolved[FULL_AGENT]["responses_api_agents"]) == ["opencode_sandboxed_agent"]
        env_server = resolved["hle_diamond_equivalence_llm_judge_environment_server"]["environment_servers"]
        assert (
            list(env_server) == ["legacy_agent"] and env_server["legacy_agent"]["agent_server"]["name"] == FULL_AGENT
        )
        assert "hle_diamond_opencode_agent" not in resolved

    def test_hle_tools_full_preset_swaps_only_the_dataset_of_the_reference_agent(self, monkeypatch):
        """opencode_hle_tools_full: opencode_hle_tools over the OpenCode-prompted full set (all 1000 rows, the image
        rows with their input_image block, no rollout-time prompt) on the same session agent, for the denominator
        of the published numbers. Everything but the dataset is opencode_hle_tools': the agent (image, egress,
        tools, note), the judge as upstream runs it, the tool server and the environment server; declaring the
        dataset makes the preset listed."""
        monkeypatch.delenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", raising=False)
        resolved, base = _resolve("opencode_hle_tools_full.yaml"), _resolve("opencode_hle_tools.yaml")
        agent = get_first_server_config_dict(resolved, REFERENCE_AGENT)
        assert [dict(dataset) for dataset in agent["datasets"]] == [
            {**FULL_OPENCODE_DATASET, "taskset": "hle_diamond/with_tools"}
        ]

        def settings(server):  # host and port are assigned per resolve
            return {key: value for key, value in OmegaConf.to_container(server).items() if key not in ("host", "port")}

        agent_dict, base_dict = settings(agent), settings(get_first_server_config_dict(base, REFERENCE_AGENT))
        differing = {key for key in set(agent_dict) | set(base_dict) if agent_dict.get(key) != base_dict.get(key)}
        assert differing == {"datasets"}
        for instance in (JUDGE_SERVER, "web_tools", "hle_diamond_equivalence_llm_judge_environment_server"):
            assert settings(get_first_server_config_dict(resolved, instance)) == settings(
                get_first_server_config_dict(base, instance)
            ), instance
        assert resolved["tavily"] is None and resolved["hle_diamond_opencode_agent"] is None
        # sandbox_docker_local.yaml addresses the agent by name, so the acknowledged Docker composition is the
        # same as opencode_hle_tools' apart from the dataset (the refusal without the acknowledgement is held by
        # TestReferencePreset over this preset too).
        monkeypatch.setenv(ACK_ENV, "egress-not-restricted")
        docker = get_first_server_config_dict(
            _resolve("opencode_hle_tools_full.yaml", "sandbox_docker_local.yaml"), REFERENCE_AGENT
        )
        docker_agent = settings(docker)
        docker_base = settings(
            get_first_server_config_dict(
                _resolve("opencode_hle_tools.yaml", "sandbox_docker_local.yaml"), REFERENCE_AGENT
            )
        )
        assert {
            key for key in set(docker_agent) | set(docker_base) if docker_agent.get(key) != docker_base.get(key)
        } == {"datasets"}
        assert (docker["sandbox_provider"], docker["network_access"]) == ("sandbox_docker", "inherit")
        benchmark = BenchmarkConfig.from_config_path(HLE_DIAMOND_DIR / "opencode_hle_tools_full.yaml", strict=False)
        assert (benchmark.name, benchmark.agent_name, benchmark.dataset.prompt_config, benchmark.num_repeats) == (
            "hle_diamond_opencode_full",
            REFERENCE_AGENT,
            None,
            1,
        )

    @pytest.mark.parametrize(
        "config_file",
        [
            "config.yaml",
            "text.yaml",
            "opencode.yaml",
            "opencode_search.yaml",
            "opencode_full.yaml",
            "opencode_search_full.yaml",
            "pi.yaml",
            "pi_search.yaml",
            "opencode_legacy_agent.yaml",
            "opencode_search_legacy_agent.yaml",
            "pi_legacy_agent.yaml",
            "pi_search_legacy_agent.yaml",
            "opencode_hle_tools.yaml",
            "opencode_hle_tools_full.yaml",
            "pi_hle_tools.yaml",
            "hermes_hle_tools.yaml",
            "codex_hle_tools.yaml",
            "openclaw_hle_tools.yaml",
        ],
    )
    def test_every_preset_shares_the_hle_judge_prompt_labels_and_partition_slices(self, config_file):
        judge = get_first_server_config_dict(_resolve(config_file), JUDGE_SERVER)

        # judge_prompt_template_fpath is read relative to the resources server directory.
        prompt = (
            REPO_ROOT / "resources_servers" / "equivalence_llm_judge" / judge["judge_prompt_template_fpath"]
        ).resolve()
        assert prompt == HLE_JUDGE_PROMPT.resolve() and prompt.is_file()
        assert (judge["judge_equal_label"], judge["judge_not_equal_label"]) == ("Judgement: yes", "Judgement: no")
        assert judge["judge_labels_case_insensitive"] is True  # D29: "Judgement: Yes" must not be no_verdict
        assert judge["judge_model_server"]["name"] == "policy_model"
        assert list(judge["report_slice_fields"]) == ["partition"]

    @pytest.mark.parametrize(
        ("config_file", "preset_request"),
        [
            ("config.yaml", {"input": []}),
            ("text.yaml", {"input": []}),
            ("opencode_search.yaml", {"input": []}),
            ("opencode_hle_tools.yaml", {"input": [], "max_output_tokens": 4096}),
        ],
    )
    def test_judge_openai_override_repoints_the_shared_judge_server(self, config_file, preset_request, monkeypatch):
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_MODEL", raising=False)
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_EFFORT", raising=False)

        def judge(*overrides: str) -> tuple[str, dict]:
            resolved = _resolve(config_file, *overrides)
            server = get_first_server_config_dict(resolved, JUDGE_SERVER)
            assert server["judge_model_server"]["name"] == "hle_diamond_judge_model"
            return (
                get_first_server_config_dict(resolved, "hle_diamond_judge_model")["openai_model"],
                OmegaConf.to_container(server["judge_responses_create_params"], resolve=True),
            )

        # The override adds the judge effort without dropping the preset's own judge request keys.
        assert judge("judge_openai.yaml") == (
            "openai/openai/gpt-5.6-luna",
            {**preset_request, "reasoning": {"effort": "medium"}},
        )

        monkeypatch.setenv("HLE_DIAMOND_JUDGE_MODEL", "vendor/other-judge")
        monkeypatch.setenv("HLE_DIAMOND_JUDGE_EFFORT", "high")
        assert judge("judge_openai.yaml") == (
            "vendor/other-judge",
            {**preset_request, "reasoning": {"effort": "high"}},
        )
        # For a judge model that rejects a reasoning parameter: no reasoning key, whatever the effort variable says.
        assert judge("judge_openai.yaml", "judge_openai_no_reasoning.yaml") == ("vendor/other-judge", preset_request)

    def test_judge_knobs_default_off_and_benchmarks_opt_in(self):
        """Benchmarks choose slice fields independently of verdict-label matching."""
        fields = LLMJudgeResourcesServerConfig.model_fields
        assert fields["report_slice_fields"].default_factory() == []
        assert fields["judge_labels_case_insensitive"].default is False
        base = yaml.safe_load(
            (REPO_ROOT / "resources_servers/equivalence_llm_judge/configs/equivalence_llm_judge.yaml").read_text()
        )["equivalence_llm_judge"]["resources_servers"]["equivalence_llm_judge"]
        assert not {"report_slice_fields", "judge_labels_case_insensitive"} & set(base)
        assert "judge_labels_case_insensitive" not in str(base)
        for sibling in ("hle", "hle_verified"):
            sibling_text = (REPO_ROOT / "benchmarks" / sibling / "config.yaml").read_text(encoding="utf-8")
            assert "judge_labels_case_insensitive: true" in sibling_text
            assert "report_slice_fields: [category, raw_subject, modality]" in sibling_text

        shipped = yaml.safe_load((HLE_DIAMOND_DIR / "config.yaml").read_text())[JUDGE_SERVER]["resources_servers"][
            "equivalence_llm_judge"
        ]
        assert shipped["report_slice_fields"] == ["partition"]
        assert shipped["judge_labels_case_insensitive"] is True

    @pytest.mark.parametrize(
        "manifest",
        [
            "manifest.yaml",
            "text/manifest.yaml",
            "code_execution/manifest.yaml",
            "tavily_search/manifest.yaml",
            "with_tools/manifest.yaml",
            "text/with_tools/manifest.yaml",
            "text/tavily_search/manifest.yaml",
            "text/code_execution/manifest.yaml",
        ],
    )
    def test_manifests_mirror_runtime_composition(self, manifest, monkeypatch):
        # The Tavily presets read their key from the environment when their config is composed.
        monkeypatch.setenv("TAVILY_API_KEY", "unused")
        path = HLE_DIAMOND_DIR / manifest
        loaded = load_manifest(path)
        composition = _resolve_manifest_composition(
            resolve_manifest_config_path(path, loaded), dataset_owner=loaded.dataset_owner
        )
        assert _mirror_differences(loaded, composition) == {}
        assert (loaded.licensing, loaded.authors) == ("MIT", ["rshahbazyan"])
        assert "1000" in loaded.description and "LLM-as-a-judge" in loaded.description

    # The taskset of every preset. A deprecated `*_legacy_agent` copy takes the taskset of the session preset it
    # copies. The full set splits by tools as the text subset does: `opencode_full` runs code only,
    # `opencode_search_full` adds Tavily search and `opencode_hle_tools_full` adds upstream's web tools. The
    # `*_hle_tools` presets on other harnesses run opencode_hle_tools' rows, tools and judge prompt, so they share
    # its taskset.
    TASKSETS = {
        "config.yaml": "hle_diamond",
        "text.yaml": "hle_diamond/text",
        "opencode.yaml": "hle_diamond/text/code_execution",
        "pi.yaml": "hle_diamond/text/code_execution",
        "opencode_search.yaml": "hle_diamond/text/tavily_search",
        "pi_search.yaml": "hle_diamond/text/tavily_search",
        "opencode_reference.yaml": "hle_diamond/text/tavily_search",
        "opencode_hle_tools.yaml": "hle_diamond/text/with_tools",
        "opencode2_hle_tools.yaml": "hle_diamond/text/with_tools",
        "pi_hle_tools.yaml": "hle_diamond/text/with_tools",
        "hermes_hle_tools.yaml": "hle_diamond/text/with_tools",
        "codex_hle_tools.yaml": "hle_diamond/text/with_tools",
        "openclaw_hle_tools.yaml": "hle_diamond/text/with_tools",
        "opencode_hle_tools_full.yaml": "hle_diamond/with_tools",
        "opencode_full.yaml": "hle_diamond/code_execution",
        "opencode_search_full.yaml": "hle_diamond/tavily_search",
        "opencode_legacy_agent.yaml": "hle_diamond/text/code_execution",
        "pi_legacy_agent.yaml": "hle_diamond/text/code_execution",
        "opencode_search_legacy_agent.yaml": "hle_diamond/text/tavily_search",
        "pi_search_legacy_agent.yaml": "hle_diamond/text/tavily_search",
        "opencode_reference_legacy_agent.yaml": "hle_diamond/text/tavily_search",
    }

    def test_presets_that_share_a_taskset_run_the_same_rows_and_protocol(self):
        """Results filed under one taskset are compared as one measurement: the same rows and the same tools for the
        model. Only the harness may differ, with its built-in tools (OpenCode's and Pi's); the judge model is a run
        setting the run's provenance records."""
        rows: dict[str, set[str]] = {}
        tools: dict[str, set[frozenset[str]]] = {}
        harnesses: dict[str, set[str]] = {}
        for config_file, taskset in self.TASKSETS.items():
            resolved = _resolve(config_file)
            agent_name = BenchmarkConfig.from_config_path(HLE_DIAMOND_DIR / config_file, strict=False).agent_name
            agent = get_first_server_config_dict(resolved, agent_name)
            harnesses.setdefault(taskset, set()).add(next(iter(resolved[agent_name]["responses_api_agents"])))
            assert [dataset["taskset"] for dataset in agent["datasets"]] == [taskset], config_file
            rows.setdefault(taskset, set()).add(agent["datasets"][0]["jsonl_fpath"])
            tools.setdefault(taskset, set()).add(
                frozenset(
                    next(iter(resolved[server["name"]]["resources_servers"]))
                    for server in agent.get("tool_servers") or ()
                )
            )

        assert {taskset: len(files) for taskset, files in rows.items()} == dict.fromkeys(rows, 1)
        assert tools == {
            "hle_diamond": {frozenset()},
            "hle_diamond/text": {frozenset()},
            "hle_diamond/text/code_execution": {frozenset()},
            "hle_diamond/text/tavily_search": {frozenset({"tavily_search"})},
            "hle_diamond/text/with_tools": {frozenset({"hle_web_tools"})},
            "hle_diamond/code_execution": {frozenset()},
            "hle_diamond/tavily_search": {frozenset({"tavily_search"})},
            "hle_diamond/with_tools": {frozenset({"hle_web_tools"})},
        }
        # HLE-Diamond gives the model no tools, so its no-tools tasksets run only the simple agent; every with-tools
        # preset runs a harness with a sandbox, so a no-tools and a with-tools run never share a taskset.
        assert all(harnesses[taskset] <= NO_TOOL_HARNESSES for taskset in ("hle_diamond", "hle_diamond/text")), (
            harnesses
        )
        assert harnesses["hle_diamond/with_tools"] == {"opencode_agent"}
        assert harnesses["hle_diamond/text/with_tools"] == {
            "opencode_agent",
            "pi_agent",
            "hermes_agent",
            "codex_agent",
            "openclaw_agent",
        }
        assert harnesses["hle_diamond/text/code_execution"] == {
            "opencode_agent",
            "pi_agent",
            "opencode_sandboxed_agent",
            "pi_sandboxed_agent",
        }


class TestReasoningEffort:
    """D4 on the sandboxed path: Gym's ++responses_create_params.reasoning.effort decorates only Gym's run
    request, and every session harness builds its own model calls inside the sandbox."""

    @pytest.mark.parametrize(
        ("config_file", "agent_name"),
        [
            ("opencode.yaml", "hle_diamond_opencode_agent"),
            ("opencode_search.yaml", "hle_diamond_opencode_agent"),
            ("opencode_hle_tools.yaml", REFERENCE_AGENT),
            ("opencode_reference.yaml", REFERENCE_AGENT),
            ("pi.yaml", "hle_diamond_pi_agent"),
            ("pi_search.yaml", "hle_diamond_pi_agent"),
            ("pi_hle_tools.yaml", PI_REFERENCE_AGENT),
            ("hermes_hle_tools.yaml", HERMES_REFERENCE_AGENT),
            ("codex_hle_tools.yaml", CODEX_REFERENCE_AGENT),
            ("openclaw_hle_tools.yaml", OPENCLAW_REFERENCE_AGENT),
        ],
    )
    def test_session_presets_leave_the_effort_to_the_model_server(self, config_file, agent_name):
        """No preset puts an effort on its harness's calls, so the README documents the model server's extra_body
        instead. OpenCode's session config takes no model options; Pi's generated provider declares no
        reasoning_effort support, so --thinking never leaves the sandbox; hermes_agent has no effort setting;
        codex_agent refuses reasoning_effort in a sandbox session unless the model server is declared to forward
        it; and OpenClaw's thinking stays at its default, off. A null value sets nothing (codex_agent.yaml
        carries reasoning_effort: null)."""
        agent = get_first_server_config_dict(_resolve(config_file), agent_name)

        assert not [key for key in ("reasoning_effort", "thinking", "provider_compat") if agent.get(key) is not None]
        readme = README.read_text(encoding="utf-8")
        for model_type in ("vllm_model", "litellm_model"):
            assert f"++policy_model.responses_api_models.{model_type}.extra_body.reasoning_effort=high" in readme

    @pytest.mark.parametrize(
        ("config_file", "agent_name"),
        [
            ("opencode.yaml", "hle_diamond_opencode_agent"),
            ("opencode_search.yaml", "hle_diamond_opencode_agent"),
            ("opencode_hle_tools.yaml", REFERENCE_AGENT),
            ("opencode_reference.yaml", REFERENCE_AGENT),
        ],
    )
    def test_opencode_session_presets_deny_subagents_and_web_tools(self, config_file, agent_name):
        agent = get_first_server_config_dict(_resolve(config_file), agent_name)

        # Subagents and web tools off, as in the sandboxed benchmark profile. OpenCode applies the last matching
        # rule, so the denies must follow the inherited "*": allow, and no `tools` map may precede them.
        assert set(agent["opencode_config"]) == {"permission"}
        permission = agent["opencode_config"]["permission"]
        rules = list(permission)
        for tool in ("task", "webfetch", "websearch"):
            assert permission[tool] == "deny" and rules.index(tool) > rules.index("*"), tool


SESSION_PRESETS = [
    # config file, agent, harness
    ("opencode.yaml", "hle_diamond_opencode_agent", "opencode_agent"),
    ("opencode_search.yaml", "hle_diamond_opencode_agent", "opencode_agent"),
    ("opencode_hle_tools.yaml", REFERENCE_AGENT, "opencode_agent"),
    ("opencode_hle_tools_full.yaml", REFERENCE_AGENT, "opencode_agent"),
    ("opencode_reference.yaml", REFERENCE_AGENT, "opencode_agent"),
    ("pi.yaml", "hle_diamond_pi_agent", "pi_agent"),
    ("pi_search.yaml", "hle_diamond_pi_agent", "pi_agent"),
    ("pi_hle_tools.yaml", PI_REFERENCE_AGENT, "pi_agent"),
    ("opencode2_hle_tools.yaml", REFERENCE_AGENT, "opencode_agent"),
    ("hermes_hle_tools.yaml", HERMES_REFERENCE_AGENT, "hermes_agent"),
    ("codex_hle_tools.yaml", CODEX_REFERENCE_AGENT, "codex_agent"),
    ("openclaw_hle_tools.yaml", OPENCLAW_REFERENCE_AGENT, "openclaw_agent"),
]


class TestAgentSessions:
    """The text presets run a session harness (opencode_agent, pi_agent, hermes_agent, codex_agent or
    openclaw_agent) in agent sessions through single_agent_turn_legacy, each session in a sandbox the agent
    creates under the egress policy of the sandboxed presets they replace."""

    @pytest.mark.parametrize(("config_file", "agent_name", "harness"), SESSION_PRESETS)
    def test_session_presets_route_episodes_through_the_environment_server(self, config_file, agent_name, harness):
        resolved = _resolve(config_file)
        assert list(resolved[agent_name]["responses_api_agents"]) == [harness]
        env_server = resolved["hle_diamond_equivalence_llm_judge_environment_server"]["environment_servers"]
        assert list(env_server) == ["single_agent_turn_legacy"]
        assert env_server["single_agent_turn_legacy"]["agent_server"]["name"] == agent_name
        assert env_server["single_agent_turn_legacy"]["resources_server"]["name"] == JUDGE_SERVER
        # The judge serves no tools, so the server grants none (a session harness refuses a direct_http grant).
        assert "direct_http" not in env_server["single_agent_turn_legacy"].get("resources_tool_transports", [])
        # No relay, no simple agent, and no unbound copy of the harness's own instance left to start.
        for absent in ("hle_diamond_equivalence_llm_judge_simple_agent", harness, "opencode_benchmark_agent"):
            assert absent not in resolved or resolved[absent] is None

        agent = get_first_server_config_dict(resolved, agent_name)
        assert agent["resources_server"]["name"] == JUDGE_SERVER

    @pytest.mark.parametrize(("config_file", "agent_name", "harness"), SESSION_PRESETS)
    def test_session_agents_validate_and_their_sandboxes_outlive_the_session(
        self, config_file, agent_name, harness, monkeypatch
    ):
        from responses_api_agents.codex_agent.app import CodexAgentConfig
        from responses_api_agents.hermes_agent.app import HermesAgentConfig
        from responses_api_agents.openclaw_agent.app import OpenClawAgentConfig
        from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
        from responses_api_agents.pi_agent.app import PiAgentConfig

        monkeypatch.setenv("OPENCODE_SANDBOX_IMAGE", "gym-opencode-science:local")
        monkeypatch.setenv("PI_SANDBOX_IMAGE", "gym-pi-science:local")
        agent = OmegaConf.to_container(get_first_server_config_dict(_resolve(config_file), agent_name), resolve=True)
        config_class = {
            "opencode_agent": OpenCodeAgentConfig,
            "pi_agent": PiAgentConfig,
            "hermes_agent": HermesAgentConfig,
            "codex_agent": CodexAgentConfig,
            "openclaw_agent": OpenClawAgentConfig,
        }[harness]
        config = config_class.model_validate(agent | {"name": agent_name})

        # The sandbox TTL starts when the seed creates the sandbox, so the ready wait, the setup in the started
        # sandbox (each harness's sandbox_install_timeout_seconds, read with its default) and the run budget all
        # count against it; a sandbox lost before the deadline would make the row an execution error instead of a
        # graded run. Every preset sets ttl_s: the TTL hermes_agent derives leaves 600 s for the ready wait.
        run_budget = config.sandbox_runner_timeout_seconds if harness == "hermes_agent" else config.timeout
        sandbox = config.sandbox_config
        assert sandbox["ttl_s"] >= sandbox["ready_timeout_s"] + config.sandbox_install_timeout_seconds + run_budget

    async def test_codex_sandbox_outlives_a_setup_that_uses_every_timeout_in_full(self, monkeypatch):
        """The sandbox's lifetime starts with the request that creates it. codex_agent's seed then waits for the
        sandbox and runs several commands in it, each with a timeout of its own, and the run budget starts only
        after the seed. The seed runs here as shipped, in a sandbox where each of those steps takes all the time
        it is allowed. What is then left of the preset's lifetime must hold the run budget and the steps that
        follow a run which uses all of it, up to collecting the transcript the row is graded on.

        Not covered: what the adapter sets no timeout on (its uploads, the hop to the activation, a wait for an
        agent slot), a provider that takes longer than ready_timeout_s to hand the sandbox over, and a setup
        command run a second time after it fails (the seed has no such retry; every command succeeds here)."""
        import responses_api_agents.codex_agent.app as codex_app
        from nemo_gym.agents import AgentSeedSessionRequest
        from nemo_gym.agents.utils.supervisor_client import supervision_timeouts

        resolved = _resolve("codex_hle_tools.yaml")
        settings = OmegaConf.to_container(get_first_server_config_dict(resolved, CODEX_REFERENCE_AGENT), resolve=True)
        config = codex_app.CodexAgentConfig.model_validate(settings | {"name": CODEX_REFERENCE_AGENT})

        class Sandbox:
            """Records how long each step may take, in place of running it."""

            async def start(self, spec):
                self.spec, self.allowed = spec, [spec.ready_timeout_s]

            async def exec(self, command, *, timeout_s=180, **_):
                # 180 s is AsyncSandbox.exec's default; the version line answers the runtime check and is
                # ignored by the other commands.
                self.allowed.append(timeout_s)
                version = f"codex-cli {config.codex_version}\n"
                return SimpleNamespace(error_type=None, return_code=0, stdout=version, stderr="")

            async def upload(self, source, destination):
                pass

        sandbox = Sandbox()
        client = MagicMock(spec=ServerClient, global_config_dict=resolved)
        client._build_server_base_url.return_value = "http://192.0.2.20:12000"
        monkeypatch.setattr(codex_app, "resolve_provider_config", MagicMock())
        monkeypatch.setattr(codex_app, "get_global_config_dict", MagicMock(return_value=resolved))
        # The policy the seed asks for needs a provider that enforces one; the lifetime does not depend on it.
        monkeypatch.setattr(
            codex_app,
            "create_provider",
            MagicMock(return_value=SimpleNamespace(name="opensandbox", aclose=AsyncMock())),
        )
        monkeypatch.setattr(codex_app, "AsyncSandbox", MagicMock(return_value=sandbox))
        seed = AgentSeedSessionRequest.model_validate(
            {
                "agent_session_id": "session",
                "episode_id": {"rollout_id": "rollout", "attempt": 0},
                "task_id": {"taskset": "hle_diamond_text", "task_id": "0"},
            }
        )
        await codex_app.CodexAgent(config=config, server_client=client)._seed_agent_session_state(seed)

        # After a run that uses its whole budget, the launch command may take this much longer, while the
        # supervisor stops Codex and writes its receipt. SandboxSession then confirms the stop, confirms a rollout
        # stop and collects the transcript, each within the close timeout.
        close = config.session_close_timeout_seconds
        _, launch_deadline = supervision_timeouts(timeout=config.timeout, close_timeout=close)
        after_run = launch_deadline - config.timeout + 3 * close
        left = sandbox.spec.ttl_s - sum(sandbox.allowed)
        assert left >= config.timeout + after_run, f"the seed's steps may take {sandbox.allowed} s"

    @pytest.mark.parametrize(
        ("config_file", "agent_name", "hle_agent_name"),
        [
            ("opencode.yaml", "hle_diamond_opencode_agent", "hle_opencode_agent"),
            ("opencode_search.yaml", "hle_diamond_opencode_agent", "hle_opencode_agent"),
            ("pi.yaml", "hle_diamond_pi_agent", "hle_pi_agent"),
            ("pi_search.yaml", "hle_diamond_pi_agent", "hle_pi_agent"),
        ],
    )
    def test_session_agents_are_the_hle_agents_on_the_hle_diamond_judge_and_dataset(
        self, config_file, agent_name, hle_agent_name
    ):
        """Both benchmarks compose the shared offline_science profile; HLE-Diamond restates only its judge and its
        dataset, so the harness settings cannot drift from benchmarks/hle's presets."""
        agent = OmegaConf.to_container(get_first_server_config_dict(_resolve(config_file), agent_name))
        hle = OmegaConf.to_container(
            get_first_server_config_dict(_resolve_paths([f"benchmarks/hle/{config_file}"]), hle_agent_name)
        )

        differing = {key for key in set(agent) | set(hle) if agent.get(key) != hle.get(key)}
        assert differing - {"port"} == {"resources_server", "datasets"}
        assert [dataset["name"] for dataset in agent["datasets"]] == ["hle_diamond_text"]

    @pytest.mark.parametrize("config_file", ["opencode.yaml", "opencode_reference.yaml"])
    def test_restricted_opencode_sandboxes_run_the_images_pinned_binary(self, config_file):
        """A sandbox limited to the model and tool servers cannot download OpenCode, so the presets run the
        binary that the science and reference images install, at the digest their Dockerfiles check."""
        agent_name = REFERENCE_AGENT if config_file == "opencode_reference.yaml" else "hle_diamond_opencode_agent"
        agent = get_first_server_config_dict(_resolve(config_file), agent_name)
        dockerfile = (
            REFERENCE_IMAGE_DIR / "Dockerfile"
            if config_file == "opencode_reference.yaml"
            else OPENCODE_SCIENCE_DOCKERFILE
        ).read_text(encoding="utf-8")
        # The one instruction that downloads the release and checks the binary at the preset's path, so the
        # version does not depend on where another OpenCode download stands in the file (the reference
        # Dockerfile has one for OpenCode 2).
        checked = r"echo '([0-9a-f]{64})  (/\S+/opencode)' \| sha256sum -c"
        (install,) = [i for i in dockerfile.replace("\\\n", " ").splitlines() if re.search(checked, i)]
        digest, path = re.search(checked, install).groups()
        assert (agent["sandbox_executable_path"], agent["sandbox_executable_sha256"]) == (path, digest)
        from responses_api_agents.opencode_agent.runtime import OPENCODE_VERSION

        version = re.search(r"releases/download/v([0-9.]+)/opencode-linux", install).group(1)
        assert agent.get("opencode_version", OPENCODE_VERSION) == version

    def test_restricted_pi_sandboxes_run_the_images_runtime(self):
        """The preset runs the Pi runtime that pi_sandboxed_agent's science image installs, at the version the
        image pins."""
        agent = get_first_server_config_dict(_resolve("pi.yaml"), "hle_diamond_pi_agent")
        pinned = json.loads(PI_SCIENCE_PACKAGE.read_text(encoding="utf-8"))["dependencies"]
        assert agent["pi_version"] == pinned["@earendil-works/pi-coding-agent"]


LEGACY_PRESETS = [
    "opencode_legacy_agent.yaml",
    "opencode_search_legacy_agent.yaml",
    "opencode_reference_legacy_agent.yaml",
    "pi_legacy_agent.yaml",
    "pi_search_legacy_agent.yaml",
]


class TestLegacyAgentPresets:
    """The deprecated sandboxed agents behind the legacy_agent relay stay selectable as *_legacy_agent until the
    relay is removed."""

    def test_reference_legacy_agent_is_the_search_legacy_agent_on_the_reference_image(self, monkeypatch):
        monkeypatch.delenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", raising=False)
        resolved = _resolve("opencode_reference_legacy_agent.yaml")
        reference = get_first_server_config_dict(resolved, REFERENCE_AGENT)
        search = get_first_server_config_dict(
            _resolve("opencode_search_legacy_agent.yaml"), "hle_diamond_opencode_agent"
        )

        # The restated block (see the preset header) must not drift from opencode_search_legacy_agent.yaml: the
        # two agents differ only in the image and the environment note (ports are per-instance placeholders).
        reference_dict, search_dict = OmegaConf.to_container(reference), OmegaConf.to_container(search)
        differing = {k for k in set(reference_dict) | set(search_dict) if reference_dict.get(k) != search_dict.get(k)}
        assert differing - {"port"} == {"sandbox_config"}
        differing_sandbox = {
            k
            for k in set(reference_dict["sandbox_config"]) | set(search_dict["sandbox_config"])
            if reference_dict["sandbox_config"].get(k) != search_dict["sandbox_config"].get(k)
        }
        assert differing_sandbox == {"image", "files"}
        assert reference["sandbox_config"]["image"] == "gym-opencode-hle-reference:local"
        assert resolved["hle_diamond_opencode_agent"] is None

    @pytest.mark.parametrize("config_file", LEGACY_PRESETS)
    def test_docker_override_does_not_compose_with_the_text_legacy_presets(self, config_file, monkeypatch):
        """They keep the session presets' agent names on a relay agent, so the override's session blocks would
        add a second harness to the agent; composing fails instead of starting a mixed agent."""
        monkeypatch.setenv(ACK_ENV, "egress-not-restricted")
        with pytest.raises(AlmostServerError):
            _resolve(config_file, "sandbox_docker_local.yaml")


def _network_access_type(harness: str):
    """The type of `network_access` on a harness's agent config, which decides what stops its server at start."""
    from importlib import import_module

    config_class = {
        "opencode_agent": "OpenCodeAgentConfig",
        "pi_agent": "PiAgentConfig",
        "hermes_agent": "HermesAgentConfig",
        "codex_agent": "CodexAgentConfig",
        "openclaw_agent": "OpenClawAgentConfig",
    }[harness]
    config = getattr(import_module(f"responses_api_agents.{harness}.app"), config_class)
    return TypeAdapter(config.model_fields["network_access"].annotation)


def _reference_image_stages() -> dict[str, list[str]]:
    """The reference image's Dockerfile as {stage: [parent, instruction, ...]} in file order, with comments
    dropped, continuation lines joined and whitespace collapsed, so a reformat does not change it."""
    text = (REFERENCE_IMAGE_DIR / "Dockerfile").read_text(encoding="utf-8")
    text = re.sub(r"^[ \t]*#.*\n", "", text, flags=re.M).replace("\\\n", " ")
    stages: dict[str, list[str]] = {}
    for instruction in (" ".join(line.split()) for line in text.splitlines() if line.strip()):
        if match := re.fullmatch(r"FROM (\S+) AS (\S+)", instruction):
            stages[match.group(2)] = [match.group(1)]
        else:
            stages[next(reversed(stages))].append(instruction)
    return stages


def _copies(instructions: list[str]) -> list[tuple[str | None, list[str], str]]:
    """A stage's COPY instructions as (source stage, or None for the build context; sources; destination)."""
    copies = []
    for arguments in (i.split()[1:] for i in instructions if i.startswith("COPY ")):
        source = next((a.removeprefix("--from=") for a in arguments if a.startswith("--from=")), None)
        *sources, destination = (a for a in arguments if not a.startswith("--"))
        copies.append((source, sources, destination))
    return copies


@pytest.mark.parametrize(
    ("target", "harness_stages", "packages"),
    [
        ("bare", set(), []),
        ("pi", {"pi-runtime"}, []),
        ("codex", {"codex-runtime"}, []),
        ("opencode2", {"opencode2-binary"}, ["ripgrep"]),
    ],
    ids=["bare", "pi", "codex", "opencode2"],
)
def test_reference_image_target_adds_at_most_its_own_harness_to_upstreams_python(target, harness_stages, packages):
    stages = _reference_image_stages()
    parent, *stage = stages[target]

    # A second harness, a build tool or Node on PATH could enter through the parent stage, an ENV, a copy from
    # another stage or the build context, a download or an install. The target has none: it starts from the
    # shared base, which sets no PATH, and sets no variable itself; it copies only the Python tools stage, the
    # provenance files and its own harness stage; it installs only the Debian packages listed here; and its
    # other commands only check and record what is installed.
    assert parent == "base"
    assert not [i for i in stages["base"] if re.match(r"ENV .*\bPATH=", i)]
    assert {instruction.split()[0] for instruction in stage} == {"COPY", "RUN", "USER", "WORKDIR", "CMD"}
    copies = _copies(stage)
    assert {source for source, _, _ in copies} == {"python-tools", None} | harness_stages
    assert {to for source, _, to in copies if source is None} == {"/opt/image-provenance/"}
    commands = [c.strip() for i in stage if i.startswith("RUN ") for c in i.removeprefix("RUN ").split("&&")]
    assert "test \"$(python --version)\" = 'Python 3.11.16'" in commands
    apt_words = [word for c in commands if c.startswith("apt-get ") for word in c.split()[1:]]
    assert [w for w in apt_words if not w.startswith("-") and w not in ("update", "install")] == packages
    allowed = ("test ", "pip freeze ", "dpkg-query ") + (("apt-get ", "rm ") if packages else ())
    assert all(command.startswith(allowed) for command in commands)


class TestLocalDockerOverride:
    """sandbox_docker_local.yaml: the sandboxed presets on the local Docker provider (comparison infrastructure)."""

    OVERRIDE = HLE_DIAMOND_DIR / "sandbox_docker_local.yaml"

    @pytest.mark.parametrize(
        ("config_file", "agent", "other_agent"),
        [
            ("opencode.yaml", "hle_diamond_opencode_agent", "hle_diamond_pi_agent"),
            ("opencode_search.yaml", "hle_diamond_opencode_agent", "hle_diamond_pi_agent"),
            ("opencode_full.yaml", FULL_AGENT, "hle_diamond_opencode_agent"),
            ("opencode_search_full.yaml", FULL_AGENT, "hle_diamond_opencode_agent"),
            ("pi.yaml", "hle_diamond_pi_agent", "hle_diamond_opencode_agent"),
            ("pi_search.yaml", "hle_diamond_pi_agent", "hle_diamond_opencode_agent"),
        ],
    )
    def test_override_resolves_to_exactly_the_docker_provider(self, config_file, agent, other_agent, monkeypatch):
        # These presets need no acknowledgement: it gates only the reference agents (see the refusal test below).
        monkeypatch.delenv(ACK_ENV, raising=False)
        resolved = _resolve(config_file, "sandbox_docker_local.yaml")
        agent_config = get_first_server_config_dict(resolved, agent)

        assert (agent_config["sandbox_provider"], agent_config["network_access"]) == ("sandbox_docker", "inherit")
        provider = resolve_provider_config(agent_config["sandbox_provider"], resolved)
        assert list(provider) == ["docker"]
        assert provider["docker"]["create"]["keepalive_shell"] == "/bin/sh"
        # The preset's OpenSandbox block is still composed, which is why the placeholder env vars exist.
        assert "opensandbox" in resolved["sandbox"]
        # The other harness's block is partial: not a server, not an almost-server, so never started.
        block = resolved[other_agent]
        instance, error = maybe_get_server_instance_config(name=other_agent, server_type_config_dict=block)
        assert instance is None and error is not None
        assert not is_almost_server(block)

    def test_override_tells_the_model_the_truth_about_egress_and_keeps_the_preset_knobs(self, monkeypatch):
        def agents(config_file, agent_name):
            return (
                get_first_server_config_dict(_resolve(config_file, "sandbox_docker_local.yaml"), agent_name),
                get_first_server_config_dict(_resolve(config_file), agent_name),
            )

        opencode, preset = agents("opencode_search.yaml", "hle_diamond_opencode_agent")
        note = opencode["system_prompt"]
        assert "NOT restricted" in note and "disabled" not in note
        # The rest of the inherited sandbox_config and the OpenCode config survive the override.
        assert opencode["sandbox_config"]["ttl_s"] == preset["sandbox_config"]["ttl_s"]
        assert opencode["opencode_config"] == preset["opencode_config"]

        # opencode_hle_tools runs on the reference agent, so it composes only once acknowledged (the refusal test);
        # the reference agent's note serves it and names no backend, and the tool grant and MCP timeout survive.
        monkeypatch.setenv(ACK_ENV, "egress-not-restricted")
        web_tools, preset = agents("opencode_hle_tools.yaml", REFERENCE_AGENT)
        reference, _ = agents("opencode_reference.yaml", REFERENCE_AGENT)
        assert web_tools["system_prompt"] == reference["system_prompt"] and "Tavily" not in web_tools["system_prompt"]
        assert "NOT restricted" in web_tools["system_prompt"] and "SageMath" not in web_tools["system_prompt"]
        assert (
            web_tools["tool_servers"] == preset["tool_servers"] == [{"type": "resources_servers", "name": "web_tools"}]
        )
        assert web_tools["mcp_tool_timeout_seconds"] == preset["mcp_tool_timeout_seconds"]

        full, preset = agents("opencode_search_full.yaml", FULL_AGENT)
        note = full["sandbox_config"]["files"]["/tmp/nemo-gym-environment.txt"]
        assert "NOT restricted" in note and "disabled" not in note
        assert full["sandbox_config"]["ttl_s"] == preset["sandbox_config"]["ttl_s"]
        assert full["opencode_config"] == preset["opencode_config"]

        pi, preset = agents("pi_search.yaml", "hle_diamond_pi_agent")
        assert "NOT restricted" in pi["system_prompt"] and "disabled" not in pi["system_prompt"]
        assert pi["output_token_policy"] == preset["output_token_policy"]

    def test_override_is_not_a_benchmark_and_documents_the_local_recipe(self):
        text = self.OVERRIDE.read_text(encoding="utf-8")
        for documented in (
            "OPENSANDBOX_API_KEY",
            "OPENSANDBOX_DOMAIN",
            "# network: host",
            "ttl_s",
            "LABEL EVERY RESULT",
        ):
            assert documented in text
        assert "datasets" not in json.dumps(yaml.safe_load(text))

        discovered = {p.name for p in _benchmark_config_paths(BENCHMARKS_DIR) if p.is_relative_to(HLE_DIAMOND_DIR)}
        assert discovered == {
            "config.yaml",
            "text.yaml",
            "opencode.yaml",
            "pi.yaml",
            "opencode_search.yaml",
            "pi_search.yaml",
            "opencode_reference.yaml",
            "opencode_hle_tools.yaml",
            "opencode_legacy_agent.yaml",
            "pi_legacy_agent.yaml",
            "opencode_search_legacy_agent.yaml",
            "pi_search_legacy_agent.yaml",
            "opencode_reference_legacy_agent.yaml",
            "opencode_full.yaml",
            "opencode_search_full.yaml",
            "opencode_hle_tools_full.yaml",
            "pi_hle_tools.yaml",
            "hermes_hle_tools.yaml",
            "codex_hle_tools.yaml",
            "openclaw_hle_tools.yaml",
        }

    # Every preset whose egress policy is the measurement: preset, its agent, the harness, its default image.
    REFERENCE_PRESETS = [
        ("opencode_reference.yaml", REFERENCE_AGENT, "opencode_agent", "gym-opencode-hle-reference:local"),
        ("opencode_hle_tools.yaml", REFERENCE_AGENT, "opencode_agent", "gym-opencode-hle-reference:local"),
        ("opencode_hle_tools_full.yaml", REFERENCE_AGENT, "opencode_agent", "gym-opencode-hle-reference:local"),
        ("opencode2_hle_tools.yaml", REFERENCE_AGENT, "opencode_agent", "gym-opencode2-hle-reference:local"),
        ("pi_hle_tools.yaml", PI_REFERENCE_AGENT, "pi_agent", "gym-pi-hle-reference:local"),
        ("hermes_hle_tools.yaml", HERMES_REFERENCE_AGENT, "hermes_agent", "gym-hle-reference-bare:local"),
        ("codex_hle_tools.yaml", CODEX_REFERENCE_AGENT, "codex_agent", "gym-codex-hle-reference:local"),
        ("openclaw_hle_tools.yaml", OPENCLAW_REFERENCE_AGENT, "openclaw_agent", "gym-hle-reference-bare:local"),
    ]

    @pytest.mark.parametrize(
        ("preset", "agent_name", "harness", "image"), REFERENCE_PRESETS, ids=[row[0] for row in REFERENCE_PRESETS]
    )
    def test_override_refuses_the_reference_presets_unless_egress_is_acknowledged(
        self, preset, agent_name, harness, image, monkeypatch
    ):
        for prefix in ("OPENCODE", "OPENCODE2", "PI", "HERMES", "CODEX", "OPENCLAW"):
            monkeypatch.delenv(f"{prefix}_REFERENCE_SANDBOX_IMAGE", raising=False)
        monkeypatch.setenv("PI_SANDBOX_IMAGE", "gym-pi-science:local")
        network_access = _network_access_type(harness)

        def agent(*overrides: str, preset: str = preset, agent_name: str = agent_name):
            resolved = _resolve(preset, *overrides)
            return resolved, get_first_server_config_dict(resolved, agent_name)

        # Composed onto the Docker provider, but with a network_access the harness's config rejects at start.
        monkeypatch.delenv(ACK_ENV, raising=False)
        resolved, refused = agent("sandbox_docker_local.yaml")
        assert list(resolve_provider_config(refused["sandbox_provider"], resolved)) == ["docker"]
        assert refused["network_access"].startswith("refused") and ACK_ENV in refused["network_access"]
        with pytest.raises(ValidationError):
            network_access.validate_python(refused["network_access"])
        monkeypatch.setenv(ACK_ENV, "yes")  # only the exact label counts
        with pytest.raises(ValidationError):
            network_access.validate_python(agent("sandbox_docker_local.yaml")[1]["network_access"])

        monkeypatch.setenv(ACK_ENV, "egress-not-restricted")
        _, acknowledged = agent("sandbox_docker_local.yaml")
        assert network_access.validate_python(acknowledged["network_access"]) == "inherit"
        assert acknowledged["sandbox_provider"] == "sandbox_docker"
        # The preset's sandbox survives the override, its image and lifetime included.
        assert acknowledged["sandbox_config"]["image"] == image
        assert OmegaConf.to_container(acknowledged["sandbox_config"], resolve=True) == OmegaConf.to_container(
            agent()[1]["sandbox_config"], resolve=True
        )
        # The note tells the truth about the network and claims nothing the reference image lacks. It names no
        # tool, so it is one text on every harness.
        note = acknowledged["system_prompt"]
        assert "NOT restricted" in note and "disabled" not in note
        assert "Python 3.11" in note and "SageMath" not in note and "Lean" not in note
        _, opencode = agent("sandbox_docker_local.yaml", preset="opencode_hle_tools.yaml", agent_name=REFERENCE_AGENT)
        assert note == opencode["system_prompt"]


class TestReferencePreset:
    """opencode_reference.yaml: opencode_search.yaml on the reference image under upstream's egress policy
    (docs/evaluation-with-tools.md). TestLocalDockerOverride checks that sandbox_docker_local.yaml lifts that
    policy only when acknowledged."""

    # The presets on the reference agent: the Tavily tools, upstream's web_tools, and web_tools over the full set.
    PRESETS = ["opencode_reference.yaml", "opencode_hle_tools.yaml", "opencode_hle_tools_full.yaml"]

    @staticmethod
    def _agents(monkeypatch, *, preset: str = "opencode_reference.yaml"):
        monkeypatch.delenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", raising=False)
        resolved = _resolve(preset)
        return resolved, get_first_server_config_dict(resolved, REFERENCE_AGENT)

    def test_reference_agent_is_the_search_agent_on_the_reference_image_with_enforced_egress(self, monkeypatch):
        resolved, reference = self._agents(monkeypatch)
        search = get_first_server_config_dict(_resolve("opencode_search.yaml"), "hle_diamond_opencode_agent")

        # The restated block (see the preset header) must not drift from opencode_search.yaml: the two agents
        # differ only in the image and the environment note (ports are per-instance placeholders).
        reference_dict, search_dict = OmegaConf.to_container(reference), OmegaConf.to_container(search)
        differing = {k for k in set(reference_dict) | set(search_dict) if reference_dict.get(k) != search_dict.get(k)}
        assert differing - {"port"} == {"sandbox_config", "system_prompt"}
        differing_sandbox = {
            k
            for k in set(reference_dict["sandbox_config"]) | set(search_dict["sandbox_config"])
            if reference_dict["sandbox_config"].get(k) != search_dict["sandbox_config"].get(k)
        }
        assert differing_sandbox == {"image"}
        assert (reference["network_access"], reference["sandbox_provider"]) == ("model_and_tools", "sandbox")
        assert [t["name"] for t in reference["tool_servers"]] == ["tavily"]
        assert reference["sandbox_config"]["image"] == "gym-opencode-hle-reference:local"
        # The search presets' image variable never selects the reference image.
        monkeypatch.setenv("OPENCODE_SANDBOX_IMAGE", "gym-opencode-science:local")
        monkeypatch.setenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", "registry/reference@sha256:abc")
        assert (
            get_first_server_config_dict(_resolve("opencode_reference.yaml"), REFERENCE_AGENT)["sandbox_config"][
                "image"
            ]
            == "registry/reference@sha256:abc"
        )
        # Only the reference agent is started: the search preset's agent is removed, the environment server retargeted.
        assert resolved["hle_diamond_opencode_agent"] is None
        env_server = resolved["hle_diamond_equivalence_llm_judge_environment_server"]
        assert env_server["environment_servers"]["single_agent_turn_legacy"]["agent_server"]["name"] == REFERENCE_AGENT

    @pytest.mark.parametrize("preset", PRESETS)
    def test_reference_note_states_only_what_the_reference_image_provides(self, monkeypatch, preset):
        _, reference = self._agents(monkeypatch, preset=preset)
        note = reference["system_prompt"]

        assert "disabled" in note and "Python 3.11" in note
        # The packages named are exactly upstream's pinned list, read from the image's verbatim copy.
        pinned = re.findall(r"^([A-Za-z0-9_-]+)==", (REFERENCE_IMAGE_DIR / "requirements-tools.txt").read_text(), re.M)
        named = note.split("these packages: ")[1].split(".")[0].split(", ")
        assert sorted(named) == sorted(name.lower() for name in pinned) and len(named) == 12
        for absent in ("SageMath", "Lean", "Mathlib", "/opt/science", "Tavily"):
            assert absent not in note


class TestPiHleToolsPreset:
    """pi_hle_tools.yaml: opencode_hle_tools' tool server, egress policy, judge settings and note on Pi, in the
    Pi target of the reference image. It restates blocks of pi_search.yaml and opencode_hle_tools.yaml, so these
    tests hold the copies equal to their sources."""

    PRESET = "pi_hle_tools.yaml"

    @staticmethod
    def _agent(monkeypatch):
        monkeypatch.delenv("PI_REFERENCE_SANDBOX_IMAGE", raising=False)
        monkeypatch.setenv("PI_SANDBOX_IMAGE", "gym-pi-science:local")
        resolved = _resolve(TestPiHleToolsPreset.PRESET)
        return resolved, get_first_server_config_dict(resolved, PI_REFERENCE_AGENT)

    def test_agent_is_the_pi_search_agent_on_the_reference_image_with_the_upstream_tools(self, monkeypatch):
        resolved, agent = self._agent(monkeypatch)
        search = get_first_server_config_dict(_resolve("pi_search.yaml"), "hle_diamond_pi_agent")

        # The restated block must not drift from pi_search.yaml: the agents differ only in the tool server, the
        # note, the image and the taskset of those tools (ports are per-instance placeholders).
        agent_dict, search_dict = OmegaConf.to_container(agent), OmegaConf.to_container(search)
        differing = {k for k in set(agent_dict) | set(search_dict) if agent_dict.get(k) != search_dict.get(k)}
        assert differing - {"port"} == {"sandbox_config", "system_prompt", "tool_servers", "datasets"}
        assert [dataset["taskset"] for dataset in agent_dict["datasets"]] == ["hle_diamond/text/with_tools"]
        assert [dataset | {"taskset": None} for dataset in agent_dict["datasets"]] == [
            dataset | {"taskset": None} for dataset in search_dict["datasets"]
        ]
        differing_sandbox = {
            k
            for k in set(agent_dict["sandbox_config"]) | set(search_dict["sandbox_config"])
            if agent_dict["sandbox_config"].get(k) != search_dict["sandbox_config"].get(k)
        }
        assert differing_sandbox == {"image"}
        assert (agent["network_access"], agent["sandbox_provider"]) == ("model_and_tools", "sandbox")
        assert [(t["type"], t["name"]) for t in agent["tool_servers"]] == [("resources_servers", "web_tools")]
        assert agent["sandbox_config"]["image"] == "gym-pi-hle-reference:local"
        # The science image's variable never selects the reference image.
        monkeypatch.setenv("PI_REFERENCE_SANDBOX_IMAGE", "registry/reference@sha256:abc")
        assert (
            get_first_server_config_dict(_resolve(self.PRESET), PI_REFERENCE_AGENT)["sandbox_config"]["image"]
            == "registry/reference@sha256:abc"
        )
        # Only the renamed agent and the one tool server are started.
        assert resolved["hle_diamond_pi_agent"] is None and resolved["tavily"] is None
        env_server = resolved["hle_diamond_equivalence_llm_judge_environment_server"]["environment_servers"]
        assert env_server["single_agent_turn_legacy"]["agent_server"]["name"] == PI_REFERENCE_AGENT

    def test_tool_server_judge_note_and_hosts_are_opencode_hle_tools(self, monkeypatch):
        """Everything that is not the harness is opencode_hle_tools': the two presets are one setup on two
        harnesses. Pi shows granted MCP tools as <grant>_<tool>, as OpenCode does, so the note is the same text."""
        resolved, agent = self._agent(monkeypatch)
        opencode = _resolve("opencode_hle_tools.yaml")

        for instance in ("web_tools", JUDGE_SERVER):
            mine, theirs = OmegaConf.to_container(resolved[instance]), OmegaConf.to_container(opencode[instance])
            assert mine == theirs, instance
        assert agent["system_prompt"] == get_first_server_config_dict(opencode, REFERENCE_AGENT)["system_prompt"]
        for name in ("web_tools_web_search", "web_tools_web_fetch"):
            assert name in agent["system_prompt"]
        # Which servers take the routable address; TestConfigs checks the resulting hosts under the full parse.
        assert list(resolved["absolute_ip_server_types"]) == list(opencode["absolute_ip_server_types"])

    def test_reference_image_pi_target_carries_the_presets_pi_release_at_its_runtime_dir(self, monkeypatch):
        """A sandbox limited to the model and tool servers cannot download Pi, so the image carries it: the
        science image's lock byte for byte, checked at build time against the release the preset runs, under
        the directory the preset names."""
        _, agent = self._agent(monkeypatch)
        stages = _reference_image_stages()

        for name in ("package.json", "package-lock.json"):
            assert (REFERENCE_IMAGE_DIR / "pi" / name).read_bytes() == (PI_SCIENCE_PACKAGE.parent / name).read_bytes()
        pinned = json.loads(PI_SCIENCE_PACKAGE.read_text(encoding="utf-8"))["dependencies"]
        assert agent["pi_version"] == pinned["@earendil-works/pi-coding-agent"]
        runtime = agent["sandbox_runtime_dir"]
        # The lock is installed in a build stage and copied, with Node, to where the preset looks for them.
        (lock,) = [(sources, to) for source, sources, to in _copies(stages["pi-runtime"]) if source is None]
        assert (sorted(lock[0]), lock[1]) == (["pi/package-lock.json", "pi/package.json"], f"{runtime}/pi/")
        for path in (f"{runtime}/node", f"{runtime}/pi"):
            assert ("pi-runtime", [path], path) in _copies(stages["pi"])
        cli = f"{runtime}/node/bin/node {runtime}/pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js"
        assert any(f"$({cli} --version)\" = '{agent['pi_version']}'" in instruction for instruction in stages["pi"])
        # The Pi target is not the default: a build without --target still produces the OpenCode image.
        assert list(stages)[-1] == "runtime"


class TestOpenCode2HleToolsPreset:
    """opencode2_hle_tools.yaml: opencode_hle_tools on the OpenCode 2 release opencode_agent pins, in the
    opencode2 target of the reference image."""

    def test_preset_changes_only_the_opencode_release_and_its_image(self, monkeypatch):
        from responses_api_agents.opencode_agent.runtime import OPENCODE_RELEASE_SHA256, OPENCODE_V2_VERSION

        for variable in ("OPENCODE_REFERENCE_SANDBOX_IMAGE", "OPENCODE2_REFERENCE_SANDBOX_IMAGE"):
            monkeypatch.delenv(variable, raising=False)
        resolved, base = _resolve("opencode2_hle_tools.yaml"), _resolve("opencode_hle_tools.yaml")
        agent = OmegaConf.to_container(get_first_server_config_dict(resolved, REFERENCE_AGENT), resolve=True)
        v1 = OmegaConf.to_container(get_first_server_config_dict(base, REFERENCE_AGENT), resolve=True)

        differing = {key for key in set(agent) | set(v1) if agent.get(key) != v1.get(key)}
        assert differing - {"port"} == {
            "opencode_version",
            "sandbox_executable_path",
            "sandbox_executable_sha256",
            "sandbox_config",
        }
        sandbox = {k for k in agent["sandbox_config"] if agent["sandbox_config"][k] != v1["sandbox_config"].get(k)}
        assert sandbox == {"image"} and agent["sandbox_config"]["image"] == "gym-opencode2-hle-reference:local"
        # Everything else (tool server, judge, hosts, note) is opencode_hle_tools' own.
        for instance in ("web_tools", JUDGE_SERVER, "hle_diamond_equivalence_llm_judge_environment_server"):
            assert OmegaConf.to_container(resolved[instance]) == OmegaConf.to_container(base[instance]), instance

        # The release is the one opencode_agent pins. The image target downloads exactly that tarball, checks
        # the installed binary against the digest the preset has the agent check in the sandbox, carries it at
        # the preset's path and checks the version it reports.
        assert agent["opencode_version"] == OPENCODE_V2_VERSION
        stages = _reference_image_stages()
        path = agent["sandbox_executable_path"]
        assert path == f"/usr/local/bin/opencode-{OPENCODE_V2_VERSION}"
        (download,) = [i for i in stages["opencode2-binary"] if i.startswith("RUN ")]
        assert f"releases/download/v{OPENCODE_V2_VERSION}/opencode-linux-x64-baseline.tar.gz" in download
        checked = {
            file: digest for digest, file in re.findall(r"echo '([0-9a-f]{64}) (\S+)' \| sha256sum -c", download)
        }
        assert OPENCODE_RELEASE_SHA256[OPENCODE_V2_VERSION]["x64-baseline"] in checked.values()
        assert checked[path] == agent["sandbox_executable_sha256"]
        assert ("opencode2-binary", [path], path) in _copies(stages["opencode2"])
        reports = f"$(opencode-{OPENCODE_V2_VERSION} --version)\" = 'opencode v{OPENCODE_V2_VERSION}'"
        assert any(reports in instruction for instruction in stages["opencode2"])


class TestHermesHleToolsPreset:
    """hermes_hle_tools.yaml: opencode_hle_tools' tool server, egress policy, judge settings and note on Hermes,
    in the harness-free target of the reference image. TestAgentSessions checks the session wiring, the config
    class and the sandbox lifetime; TestReasoningEffort that the preset sets no effort."""

    PRESET = "hermes_hle_tools.yaml"

    @staticmethod
    def _agent(monkeypatch):
        monkeypatch.delenv("HERMES_REFERENCE_SANDBOX_IMAGE", raising=False)
        resolved = _resolve(TestHermesHleToolsPreset.PRESET)
        return resolved, get_first_server_config_dict(resolved, HERMES_REFERENCE_AGENT)

    def test_agent_is_a_hermes_session_bound_to_the_judge_with_the_upstream_tools_only(self, monkeypatch):
        resolved, agent = self._agent(monkeypatch)

        assert [dataset["name"] for dataset in agent["datasets"]] == ["hle_diamond_text"]
        assert (agent["network_access"], agent["sandbox_provider"]) == ("model_and_tools", "sandbox")
        assert [(t["type"], t["name"]) for t in agent["tool_servers"]] == [("resources_servers", "web_tools")]
        # Hermes's own web, browser, code-execution and delegation toolsets stay off: web_tools is the only
        # route to the web (a granted MCP server is added to this list by the agent).
        assert list(agent["enabled_toolsets"]) == ["terminal", "file"]
        # Gym sends no temperature of its own, as on the other presets.
        assert agent["temperature"] is None
        # The run budget and window of the OpenCode preset.
        opencode = get_first_server_config_dict(_resolve("opencode_hle_tools.yaml"), REFERENCE_AGENT)
        assert agent["sandbox_runner_timeout_seconds"] == opencode["timeout"]
        assert agent["sandbox_config"]["image"] == "gym-hle-reference-bare:local"
        for key in ("workdir", "entrypoint", "resources", "env", "ready_timeout_s"):
            assert agent["sandbox_config"][key] == opencode["sandbox_config"][key], key
        monkeypatch.setenv("HERMES_REFERENCE_SANDBOX_IMAGE", "registry/reference@sha256:abc")
        assert (
            get_first_server_config_dict(_resolve(self.PRESET), HERMES_REFERENCE_AGENT)["sandbox_config"]["image"]
            == "registry/reference@sha256:abc"
        )

    def test_tool_server_judge_and_hosts_are_opencode_hle_tools_and_the_note_differs_only_in_tool_names(
        self, monkeypatch
    ):
        resolved, agent = self._agent(monkeypatch)
        opencode = _resolve("opencode_hle_tools.yaml")

        for instance in ("web_tools", JUDGE_SERVER):
            mine, theirs = OmegaConf.to_container(resolved[instance]), OmegaConf.to_container(opencode[instance])
            assert mine == theirs, instance
        # Hermes shows granted MCP tools as mcp__<grant>__<tool>; OpenCode as <grant>_<tool>.
        theirs = get_first_server_config_dict(opencode, REFERENCE_AGENT)["system_prompt"]
        assert agent["system_prompt"] == theirs.replace(
            "web_tools_web_search and web_tools_web_fetch", "mcp__web_tools__web_search and mcp__web_tools__web_fetch"
        )
        assert "mcp__web_tools__web_search" in agent["system_prompt"]
        # Which servers take the routable address; TestConfigs checks the resulting hosts under the full parse.
        assert list(resolved["absolute_ip_server_types"]) == list(opencode["absolute_ip_server_types"])


class TestCodexAndOpenClawHleToolsPresets:
    """codex_hle_tools.yaml and openclaw_hle_tools.yaml: opencode_hle_tools' tool server, egress policy, judge
    settings and note on Codex (in the codex target of the reference image) and on OpenClaw (in the
    harness-free target, with the runtime uploaded from the Gym host). TestAgentSessions checks the session
    wiring, the config class and the sandbox lifetime; TestReasoningEffort that the presets set no effort."""

    CASES = [
        # preset, agent, image env var, default image, tool names as the harness shows them
        (
            "codex_hle_tools.yaml",
            CODEX_REFERENCE_AGENT,
            "CODEX_REFERENCE_SANDBOX_IMAGE",
            "gym-codex-hle-reference:local",
            "mcp__web_tools__web_search and mcp__web_tools__web_fetch",
        ),
        (
            "openclaw_hle_tools.yaml",
            OPENCLAW_REFERENCE_AGENT,
            "OPENCLAW_REFERENCE_SANDBOX_IMAGE",
            "gym-hle-reference-bare:local",
            "web_tools__web_search and web_tools__web_fetch",
        ),
    ]

    @pytest.mark.parametrize(("preset", "agent_name", "image_env", "image", "tool_names"), CASES)
    def test_agent_is_bound_to_the_judge_with_opencode_hle_tools_settings(
        self, preset, agent_name, image_env, image, tool_names, monkeypatch
    ):
        monkeypatch.delenv(image_env, raising=False)
        resolved, opencode = _resolve(preset), _resolve("opencode_hle_tools.yaml")
        agent = get_first_server_config_dict(resolved, agent_name)
        theirs = get_first_server_config_dict(opencode, REFERENCE_AGENT)

        assert [dataset["name"] for dataset in agent["datasets"]] == ["hle_diamond_text"]
        assert (agent["network_access"], agent["sandbox_provider"]) == ("model_and_tools", "sandbox")
        assert [(t["type"], t["name"]) for t in agent["tool_servers"]] == [("resources_servers", "web_tools")]
        # The tool server and judge are the OpenCode preset's; the note differs only in the tool names.
        for instance in ("web_tools", JUDGE_SERVER):
            assert OmegaConf.to_container(resolved[instance]) == OmegaConf.to_container(opencode[instance]), instance
        assert agent["system_prompt"] == theirs["system_prompt"].replace(
            "web_tools_web_search and web_tools_web_fetch", tool_names
        )
        assert tool_names in agent["system_prompt"]
        # Which servers take the routable address; TestConfigs checks the resulting hosts under the full parse.
        assert list(resolved["absolute_ip_server_types"]) == list(opencode["absolute_ip_server_types"])
        # The run budget and sandbox of the OpenCode preset, in this harness's image.
        assert agent["timeout"] == theirs["timeout"]
        if preset == "codex_hle_tools.yaml":
            # Its tool-call timeout too. OpenClaw's is unset as a workaround, which the last test of this class holds.
            assert agent["mcp_tool_timeout_seconds"] == theirs["mcp_tool_timeout_seconds"]
        assert agent["sandbox_config"]["image"] == image
        for key in ("workdir", "entrypoint", "resources", "env"):
            assert agent["sandbox_config"][key] == theirs["sandbox_config"][key], key
        monkeypatch.setenv(image_env, "registry/reference@sha256:abc")
        assert (
            get_first_server_config_dict(_resolve(preset), agent_name)["sandbox_config"]["image"]
            == "registry/reference@sha256:abc"
        )

    def test_codex_runs_the_pinned_release_from_the_image(self, monkeypatch):
        monkeypatch.delenv("CODEX_REFERENCE_SANDBOX_IMAGE", raising=False)
        agent = get_first_server_config_dict(_resolve("codex_hle_tools.yaml"), CODEX_REFERENCE_AGENT)

        # A sandbox limited to the model and tool servers cannot download Codex: the image carries the release
        # the preset names, at the path the preset names.
        runtime = agent["sandbox_runtime_dir"]
        assert runtime == "/opt/codex-runtime"
        codex = _reference_image_stages()["codex"]
        assert ("codex-runtime", [runtime], runtime) in _copies(codex)
        assert any(f"= 'codex-cli {agent['codex_version']}'" in instruction for instruction in codex)
        package = json.loads((REFERENCE_IMAGE_DIR / "codex" / "package.json").read_text(encoding="utf-8"))
        assert package["dependencies"] == {"@openai/codex": agent["codex_version"]}
        lock = json.loads((REFERENCE_IMAGE_DIR / "codex" / "package-lock.json").read_text(encoding="utf-8"))
        assert lock["packages"]["node_modules/@openai/codex"]["version"] == agent["codex_version"]

    def test_openclaw_uploads_its_runtime_and_sets_no_mcp_tool_timeout(self, monkeypatch):
        monkeypatch.delenv("OPENCLAW_REFERENCE_SANDBOX_IMAGE", raising=False)
        agent = get_first_server_config_dict(_resolve("openclaw_hle_tools.yaml"), OPENCLAW_REFERENCE_AGENT)

        # The harness-free image holds no OpenClaw, so the runtime comes from the Gym host.
        assert agent["sandbox_runtime_upload"] is True and agent["sandbox_runtime_dir"] is None
        # A model call may run as long as the whole budget.
        assert agent["model_timeout_seconds"] == agent["timeout"]
        # A workaround, to delete once openclaw_agent is fixed: the adapter writes mcp_tool_timeout_seconds as a
        # `timeout` key, which OpenClaw 2026.11.5 rejects (its key is requestTimeoutMs), so every granted tool
        # server fails to start. With the fix, the preset sets 300 as the other presets do and this line goes.
        assert agent.get("mcp_tool_timeout_seconds") is None


README = HLE_DIAMOND_DIR / "README.md"
OVERRIDE_FILES = ("judge_openai.yaml", "judge_openai_no_reasoning.yaml", "sandbox_docker_local.yaml")
CONFIG_PATHS_PREFIX = "+config_paths=["


def _documented_command_lines() -> list[str]:
    """Every documented `gym eval run` line (full commands and `...` fragments) in the README and in the
    override headers, with backslash continuations joined and comment markers stripped."""
    lines: list[str] = []
    for path in (README, *(HLE_DIAMOND_DIR / name for name in OVERRIDE_FILES)):
        text = re.sub(r"\\\n#?[ \t]*", " ", path.read_text(encoding="utf-8"))
        stripped = (line.strip().lstrip("# ") for line in text.splitlines())
        lines += [line for line in stripped if line.startswith("gym eval run ")]
    return lines


def _documented_bash_commands(prefix: str) -> list[list[str]]:
    """The README's complete commands starting with ``prefix`` (fenced bash blocks, continuations joined,
    no `...` elision) as argv lists without the leading `gym`; placeholders become parseable tokens."""
    commands: list[list[str]] = []
    for block in re.findall(r"```bash\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            line = line.strip()
            if line.startswith(prefix) and not line.endswith("..."):
                commands.append(shlex.split(line.replace("<gateway model id>", "policy"))[1:])
    return commands


def _documented_run_commands() -> dict[str, list[str]]:
    """The README's complete `gym eval run --benchmark` commands keyed by their --benchmark value."""
    return {
        argv[argv.index("--benchmark") + 1]: argv
        for argv in _documented_bash_commands("gym eval run ")
        if "--benchmark" in argv
    }


def _parse_cli(subcommand: list[str], argv: list[str]):
    """The argparse namespace, the Hydra tokens the CLI's flags translate to, and the raw Hydra overrides
    (including one argparse captured as the optional TARGET positional, which main() restores)."""
    from nemo_gym.cli.main import _is_positional_hydra_override, build_parser

    args, overrides = build_parser().parse_known_args([*subcommand, *argv])
    translated = [token for flag in args._command.flags for token in flag.translate_to_hydra(args)]
    target = getattr(args, "target", None)
    if target and _is_positional_hydra_override(target):
        overrides = [target, *overrides]
    return args, translated, overrides


def _cli_config_paths(argv: list[str], subcommand: tuple[str, ...] = ("eval", "run")) -> tuple[list[str], object]:
    """The config_paths `gym <subcommand> <argv>` composes, produced by the CLI's own flag translation and
    coalescing (nemo_gym.cli.main.main), plus the parsed namespace."""
    from nemo_gym.cli.main import _merge_config_paths

    args, translated, overrides = _parse_cli(list(subcommand), argv)
    (token,) = [t for t in _merge_config_paths(translated + overrides) if t.startswith(CONFIG_PATHS_PREFIX)]
    return token[len(CONFIG_PATHS_PREFIX) : -1].split(","), args


class TestDocumentedCommands:
    """The README's run commands, composed exactly as `gym eval run` composes them (D31).

    The presets set `judge_model_server` (and the search presets `network_access` and the environment
    note) directly, and a later sibling in config_paths wins, so the overrides must merge after the
    preset. The raw `+config_paths=[...]` token is appended after every translated flag (--benchmark,
    --model-type) wherever it stands on the command line; `--config` is translated before --benchmark
    in this Gym version, so a `--config` override merges first and loses those keys.
    """

    COMMANDS = _documented_run_commands()

    @pytest.mark.parametrize("benchmark", sorted(COMMANDS))
    def test_readme_commands_compose_the_overrides_after_the_preset_so_they_win(self, benchmark, monkeypatch):
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_MODEL", raising=False)
        monkeypatch.delenv(ACK_ENV, raising=False)
        paths, args = _cli_config_paths(self.COMMANDS[benchmark])

        assert args.split == "benchmark"
        names = [Path(p).name for p in paths]
        (preset,) = [
            p
            for p in paths
            if Path(p).resolve().parent == HLE_DIAMOND_DIR.resolve() and Path(p).name not in OVERRIDE_FILES
        ]
        assert names.index(Path(preset).name) < names.index("judge_openai.yaml")

        resolved = _resolve_paths(paths)
        assert (
            get_first_server_config_dict(resolved, JUDGE_SERVER)["judge_model_server"]["name"]
            == "hle_diamond_judge_model"
        )
        if "sandbox_docker_local.yaml" in names:
            assert names.index(Path(preset).name) < names.index("sandbox_docker_local.yaml")
            agent_name = BenchmarkConfig.from_config_path(Path(preset), strict=False).agent_name
            if agent_name == REFERENCE_AGENT:
                # The documented Docker pilot of the reference preset exports the acknowledgement; without
                # it the same command is refused (TestLocalDockerOverride).
                assert get_first_server_config_dict(resolved, agent_name)["network_access"].startswith("refused")
                monkeypatch.setenv(ACK_ENV, "egress-not-restricted")
                resolved = _resolve_paths(paths)
            agent = get_first_server_config_dict(resolved, agent_name)
            assert (agent["sandbox_provider"], agent["network_access"]) == ("sandbox_docker", "inherit")
            assert list(resolve_provider_config(agent["sandbox_provider"], resolved)) == ["docker"]
            note = agent["sandbox_config"].get("files", {}).get(ENVIRONMENT_NOTE) or agent["system_prompt"]
            assert "NOT restricted" in note and "disabled" not in note

    @pytest.mark.parametrize(
        ("benchmark", "override"),
        [("hle_diamond", "judge_openai.yaml"), ("hle_diamond/opencode_search", "sandbox_docker_local.yaml")],
    )
    def test_config_flag_merges_before_the_preset_so_the_overrides_lose(self, benchmark, override, monkeypatch):
        """Why no documented command passes these files with --config. If this fails, the CLI's flag order
        changed: re-check the README's composition-order paragraph before deleting this case."""
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_MODEL", raising=False)
        # --config placed last on the command line still lands first in config_paths.
        paths, _ = _cli_config_paths(
            ["--benchmark", benchmark, "--split", "benchmark", "--config", f"benchmarks/hle_diamond/{override}"]
        )
        assert Path(paths[0]).name == override

        resolved = _resolve_paths(paths)
        if override == "judge_openai.yaml":
            assert get_first_server_config_dict(resolved, JUDGE_SERVER)["judge_model_server"]["name"] == "policy_model"
        else:
            agent = get_first_server_config_dict(resolved, "hle_diamond_opencode_agent")
            assert agent["network_access"] == "model_and_tools"
            assert "disabled" in agent["system_prompt"]

    def test_documented_no_reasoning_lines_remove_the_judge_reasoning_block(self):
        """The lines users copy (README and the judge_openai.yaml header), through the CLI's flag translation."""
        lines = [line for line in _documented_command_lines() if "judge_openai_no_reasoning.yaml" in line]
        assert len(lines) >= 2

        for line in lines:
            paths, _ = _cli_config_paths([token for token in shlex.split(line)[3:] if token != "..."])
            judge = get_first_server_config_dict(_resolve_paths(paths), JUDGE_SERVER)
            assert judge["judge_model_server"]["name"] == "hle_diamond_judge_model", line
            assert "reasoning" not in judge["judge_responses_create_params"], line

    def test_every_documented_run_line_carries_split_and_the_raw_override_token(self):
        lines = _documented_command_lines()
        assert len(lines) >= 5  # the README's full commands, fragment and --no-serve run, and both override headers

        for line in lines:
            if "--no-serve" in line:
                # Running the full set: the dataset is --input and --split is not read; the servers (and the
                # judge override, via `gym env start --config`) are already up.
                assert "--split" not in line and "--benchmark" not in line, line
                assert "--agent hle_diamond_equivalence_llm_judge_simple_agent" in line, line
                assert "++route_failures_to_sidecar=true" in line, line
                continue
            assert "--split benchmark" in line, line
            assert "--config " not in line, line  # merges before the preset: never for these overrides
            if any(name in line for name in OVERRIDE_FILES):
                assert f"'{CONFIG_PATHS_PREFIX}" in line, line
            if "sandbox_docker_local.yaml" in line:
                assert "judge_openai.yaml" in line, line  # otherwise a copied command self-judges

    def test_full_set_servers_compose_the_judge_override_after_the_preset(self, monkeypatch):
        """Running the full set: under `gym env start` every --config lands in command-line order."""
        monkeypatch.delenv("HLE_DIAMOND_JUDGE_MODEL", raising=False)
        (argv,) = _documented_bash_commands("gym env start ")

        paths, _ = _cli_config_paths(argv, subcommand=("env", "start"))
        _, _, overrides = _parse_cli(["env", "start"], argv)

        assert [Path(p).name for p in paths] == ["litellm_model.yaml", "config.yaml", "judge_openai.yaml"]
        assert "++policy_model_name=policy" in overrides and "++observability_enabled=true" in overrides
        resolved = _resolve_paths(paths)
        judge = get_first_server_config_dict(resolved, JUDGE_SERVER)
        assert judge["judge_model_server"]["name"] == "hle_diamond_judge_model"
        assert judge["judge_labels_case_insensitive"] is True
        assert (
            get_first_server_config_dict(resolved, "hle_diamond_judge_model")["openai_model"]
            == "openai/openai/gpt-5.6-luna"
        )
        assert get_first_server_config_dict(resolved, "policy_model")["entrypoint"] == "app.py"

    def test_full_set_collection_runs_no_serve_with_sidecar_routing_and_only_the_effort_setting(self):
        (argv,) = [argv for argv in _documented_bash_commands("gym eval run ") if "--no-serve" in argv]

        args, translated, overrides = _parse_cli(["eval", "run"], argv)

        assert args.no_serve is True and args.split is None and args.limit is None
        assert (args.agent, args.input) == (
            "hle_diamond_equivalence_llm_judge_simple_agent",
            "benchmarks/hle_diamond/data/hle_diamond_benchmark.jsonl",
        )
        assert "+num_repeats=1" in translated
        # D4: the one sampling setting; D33: failures go to the sidecar instead of ending the run.
        assert {"++responses_create_params.reasoning.effort=high", "++route_failures_to_sidecar=true"} <= set(
            overrides
        )
        assert (args.temperature, args.top_p, args.max_output_tokens) == (None, None, None)


def _judge_server(report_slice_fields: list[str]) -> LLMJudgeResourcesServer:
    config = LLMJudgeResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
        judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        judge_prompt_template_fpath=str(HLE_JUDGE_PROMPT),
        judge_equal_label="Judgement: yes",
        judge_not_equal_label="Judgement: no",
        report_slice_fields=report_slice_fields,
    )
    return LLMJudgeResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _rollout(task: int, repeat: int, reward: float, partition, issues=()) -> dict:
    row = {
        "_ng_task_index": task,
        "_ng_rollout_index": repeat,
        "reward": reward,
        "judge_evaluations": [{"judgement_parsing_issues": list(issues)}],
    }
    if partition is not None:
        row["partition"] = partition
    return row


class TestPartitionSlices:
    def test_partition_slices_reach_key_metrics_through_the_aggregate_path(self):
        server = _judge_server(["partition"])
        rows = [
            _rollout(0, 0, 1.0, "reasoning"),
            _rollout(1, 0, 0.0, "reasoning"),
            _rollout(2, 0, 1.0, "reasoning"),
            _rollout(3, 0, 0.0, "knowledge"),
            _rollout(4, 0, 1.0, "knowledge", issues=["no_verdict"]),
            _rollout(5, 0, 1.0, None),  # missing label: counted, never assumed
            {**_rollout(6, 0, 1.0, "knowledge"), "mask_sample": True},  # masked: excluded upstream of the hook
        ]

        result = compute_aggregate_metrics(
            rows, compute_metrics_fn=server.compute_metrics, get_key_metrics_fn=server.get_key_metrics
        )

        agent = result.agent_metrics
        assert agent["slices/partition/reasoning/mean/reward"] == pytest.approx(2 / 3)
        assert (
            agent["slices/partition/reasoning/question_count"],
            agent["slices/partition/reasoning/rollout_count"],
        ) == (3, 3)
        assert agent["slices/partition/knowledge/mean/reward"] == 0.5
        assert agent["slices/partition/knowledge/question_count"] == 2
        assert agent["slices/partition/missing_label_rollouts"] == 1

        assert result.key_metrics["mean/reward"] == pytest.approx(4 / 6)
        assert result.key_metrics["slices/partition/reasoning/mean/reward"] == pytest.approx(2 / 3)
        assert result.key_metrics["slices/partition/knowledge/mean/reward"] == 0.5
        assert result.key_metrics["judgement_parsing_issue_rate"] == pytest.approx(1 / 6)
        assert not any(key.endswith("_count") for key in result.key_metrics)

    def test_repeats_count_each_question_once(self):
        server = _judge_server(["partition"])
        rows = [_rollout(0, repeat, float(repeat == 0), "reasoning") for repeat in range(2)]
        rows += [_rollout(1, repeat, 1.0, "knowledge") for repeat in range(2)]

        agent = compute_aggregate_metrics(rows, compute_metrics_fn=server.compute_metrics).agent_metrics

        assert (
            agent["slices/partition/reasoning/question_count"],
            agent["slices/partition/reasoning/rollout_count"],
        ) == (1, 2)
        assert agent["slices/partition/reasoning/mean/reward"] == 0.5
        assert agent["slices/partition/knowledge/mean/reward"] == 1.0

    def test_empty_slice_fields_leave_metrics_unchanged(self):
        server = _judge_server([])
        rows = [_rollout(0, 0, 1.0, "reasoning"), _rollout(1, 0, 0.0, "knowledge")]

        result = compute_aggregate_metrics(
            rows, compute_metrics_fn=server.compute_metrics, get_key_metrics_fn=server.get_key_metrics
        )

        assert not any(key.startswith("slices/") for key in result.agent_metrics)
        assert result.key_metrics["mean/reward"] == 0.5
        assert result.key_metrics["judgement_parsing_issue_rate"] == 0.0
        # Unjudged rows still produce no custom metrics at all, exactly as before the hook, whether or
        # not slices are configured: the hook runs after the early return, so it never fights the
        # `if not judged` block that other metric hooks (PR #4658) also edit.
        assert server.compute_metrics([[{"reward": 1.0, "partition": "reasoning"}]]) == {}
        assert _judge_server(["partition"]).compute_metrics([[{"reward": 1.0, "partition": "reasoning"}]]) == {}


def _response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="resp",
        created_at=0,
        model="m",
        object="response",
        output=[
            NeMoGymResponseOutputMessage(
                id="msg",
                type="message",
                role="assistant",
                status="completed",
                content=[NeMoGymResponseOutputText(type="output_text", text=text, annotations=[])],
            )
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


class TestVerifyResponseWireFormat:
    def test_partition_survives_the_verify_response_and_reaches_the_slices(self, prepared_env):
        """Production row shape: /verify reply -> SimpleAgentVerifyResponse -> saved rollout -> /aggregate_metrics."""
        prepared = _read_rows(prepare_text_module.prepare())[0]  # q-reasoning-text, as the collector materializes it
        server = _judge_server(["partition"])
        request = LLMJudgeVerifyRequest(
            **prepared,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=_response("Explanation: trivial.\nAnswer: 4\nConfidence: 100%"),
        )
        evaluation = JudgeEvaluation(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=_response("Reasoning: same.\nJudgement: yes\nConfidence: 100"),
            verdict_label="Judgement: yes",
        )

        wire = server._make_response(request, prepared["expected_answer"], 1.0, [evaluation]).model_dump(mode="json")
        row = SimpleAgentVerifyResponse.model_validate(wire).model_dump()

        assert (row["uuid"], row["partition"], row["has_image"]) == ("q-reasoning-text", "reasoning", False)
        assert (row["expected_answer"], row["reward"]) == ("4", 1.0)
        row.update({"_ng_task_index": 0, "_ng_rollout_index": 0})
        result = compute_aggregate_metrics(
            [row], compute_metrics_fn=server.compute_metrics, get_key_metrics_fn=server.get_key_metrics
        )
        assert result.key_metrics["slices/partition/reasoning/mean/reward"] == 1.0
        assert result.agent_metrics["slices/partition/missing_label_rollouts"] == 0
