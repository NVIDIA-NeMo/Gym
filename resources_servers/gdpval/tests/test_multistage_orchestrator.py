# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the standard-flow multi-stage ELO orchestrator (no servers)."""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientResponseError, ClientSession, web
from aiohttp.test_utils import TestServer
from omegaconf import OmegaConf

import nemo_gym.rollouts.rollout_collection as rollout_collection_module
import resources_servers.gdpval.multistage_orchestrator as multistage_module
from nemo_gym.artifacts import NG_DISPATCH_DRAINED_KEY, NG_FAILURE_CLASS_KEY, NG_NO_PERSIST_KEY
from nemo_gym.config import (
    AGENT_REF_KEY_NAME,
    ATTEMPT_INDEX_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
    ConfigError,
)
from nemo_gym.core import AGENT_TIMEOUT, maybe_rollout_id_from_run_body
from nemo_gym.models import CaptureStore
from nemo_gym.rollouts import (
    ENVIRONMENT_SERVER_FAILURE_CLASS,
    NG_ENVIRONMENT_SERVER_KEY,
    NG_RESULT_TYPE_KEY,
    NG_TERMINAL_KEY,
    SharedRolloutCollectionConfig,
    is_terminal_failure,
)
from nemo_gym.server_runtime import lost_session_verification
from nemo_gym.utils import aggregation_sources_path_for, failures_path_for
from resources_servers.gdpval.multistage_elo import PartialStagePolicy
from resources_servers.gdpval.multistage_orchestrator import (
    ACCEPTED_STAGE_OMISSION_KEY,
    ACCEPTED_STAGE_ROW_COUNT_KEY,
    MultiStageRunConfig,
    StageResume,
    _cached_partial_snapshot_is_valid,
    _is_retryable_failure,
    _partial_stage_outcome,
    _prepare_resume,
    _prune_downstream_files,
    _require_final_stage_rows,
    aggregate_metrics_path_for,
    append_journal_record,
    build_file_resume,
    build_stage_rows,
    cached_deliverable_verify_body,
    compute_fingerprint,
    find_gdpval_reference_elos,
    index_rows_by_task,
    journal_path_for,
    load_failure_attempts,
    load_failure_timings,
    load_gated_keys,
    load_latest_attempt_dispositions,
    load_latest_failures,
    load_persisted_rows,
    load_retryable_failure_stages,
    load_reuse_cached_keys,
    parse_multistage_config,
    read_journal,
    resources_server_for_row,
    route_stage_rows,
    row_task_id,
    run_e2e_multistage,
    run_multistage_stages,
    tag_results,
    write_materialized_inputs,
    write_rollouts,
)


REF_ELOS = {"a": 1000.0, "b": 1200.0, "c": 1400.0, "d": 1600.0}


def _runtime_components_with_bind_addresses(host_prefix: str, port_offset: int) -> Dict[str, Any]:
    return {
        "agent": {
            "responses_api_agents": {
                "stirrup": {
                    "host": f"{host_prefix}-agent",
                    "port": 8001 + port_offset,
                    "task": "gdpval",
                    "worker_target": {"host": "sandbox.internal", "port": 9000},
                }
            }
        },
        "policy": {
            "responses_api_models": {
                "vllm": {
                    "host": f"{host_prefix}-policy",
                    "port": 8002 + port_offset,
                    "model": "/checkpoints/policy-a",
                }
            }
        },
        "resources": {
            "resources_servers": {
                "gdpval": {
                    "host": f"{host_prefix}-resources",
                    "port": 8003 + port_offset,
                    "num_comparison_trials": 2,
                }
            }
        },
    }


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


class TestParseConfig:
    def test_parses_mapping_stages(self) -> None:
        cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 5}, {"num_tasks": 88, "num_models": 4, "seed": 7}],
                "nested_tasks": True,
                "column": "sector",
            }
        )
        assert cfg.enabled is True
        assert [(s.num_tasks, s.num_models, s.seed) for s in cfg.stages] == [(5, None, None), (88, 4, 7)]
        assert cfg.nested_tasks is True
        assert cfg.column == ["sector"]
        # Deliverable reuse across stages is on by default.
        assert cfg.reuse_cached_deliverables is True

    def test_reuse_cached_deliverables_can_be_disabled(self) -> None:
        cfg = parse_multistage_config({"enabled": True, "stages": ["5"], "reuse_cached_deliverables": False})
        assert cfg.reuse_cached_deliverables is False

    def test_transport_replacement_is_opt_in(self) -> None:
        default = parse_multistage_config({"enabled": True, "stages": ["5"]})
        enabled = parse_multistage_config(
            {"enabled": True, "stages": ["5"], "replace_transport_ineligible_tasks": True}
        )

        assert default.replace_transport_ineligible_tasks is False
        assert enabled.replace_transport_ineligible_tasks is True

    def test_parses_string_stages(self) -> None:
        cfg = parse_multistage_config({"enabled": True, "stages": ["5", "88:4", "100:2:9"]})
        assert [(s.num_tasks, s.num_models, s.seed) for s in cfg.stages] == [
            (5, None, None),
            (88, 4, None),
            (100, 2, 9),
        ]

    def test_empty_stages_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_multistage_config({"enabled": True, "stages": []})

    def test_parses_partial_completion_policy(self) -> None:
        cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 45,
                        "partial_completion": {
                            "min_success_fraction": 0.9,
                            "min_per_reference_success_fraction": 0.5,
                            "min_successful_rows_per_reference": 1,
                        },
                    },
                    {"num_tasks": 220, "num_models": 4},
                ],
            }
        )

        policy = cfg.stages[0].partial_completion
        assert policy is not None
        assert policy.min_success_fraction == 0.9
        assert policy.min_per_reference_success_fraction == 0.5
        assert policy.min_successful_rows_per_reference == 1
        assert cfg.stages[1].partial_completion is None

    @pytest.mark.parametrize(
        "partial_completion",
        [
            {"min_success_fraction": 0},
            {"min_success_fraction": True},
            {"min_per_reference_success_fraction": 1.1},
            {"min_successful_rows_per_reference": 0},
            {"min_successful_rows_per_reference": True},
            {"allowed_failure_classes": ["transient"]},
        ],
    )
    def test_rejects_unsafe_partial_completion_policy(self, partial_completion: Dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [
                        {"num_tasks": 5, "partial_completion": partial_completion},
                        {"num_tasks": 10, "num_models": 2},
                    ],
                }
            )

    def test_accepts_partial_completion_on_final_stage(self) -> None:
        cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {"num_tasks": 5},
                    {"num_tasks": 10, "partial_completion": {"min_success_fraction": 0.9}},
                ],
            }
        )
        assert cfg.stages[0].partial_completion is None
        assert cfg.stages[-1].partial_completion == PartialStagePolicy(min_success_fraction=0.9)


class TestFindReferenceElos:
    def test_extracts_from_nel_style_config(self) -> None:
        global_config = {
            "some_model_server": {"responses_api_models": {"vllm_model": {"model": "x"}}},
            "gdpval_resources_server": {
                "resources_servers": {
                    "gdpval": {
                        "reward_mode": "comparison",
                        "reference_models": {
                            "glm51": {"deliverables_dir": "/d/glm", "elo": 1535},
                            "kimi_k25": {"deliverables_dir": "/d/kimi", "elo": 1284},
                        },
                    }
                }
            },
        }
        assert find_gdpval_reference_elos(global_config) == {"glm51": 1535.0, "kimi_k25": 1284.0}

    def test_returns_empty_when_absent(self) -> None:
        assert find_gdpval_reference_elos({"foo": {"bar": 1}}) == {}


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _materialized_rows(task_ids: List[str], repeats: int = 1) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for t_idx, tid in enumerate(task_ids):
        for r_idx in range(repeats):
            rows.append(
                {
                    TASK_INDEX_KEY_NAME: t_idx,
                    ROLLOUT_INDEX_KEY_NAME: r_idx,
                    AGENT_REF_KEY_NAME: {"name": "gdpval_stirrup_agent"},
                    "task_id": tid,
                    "responses_create_params": {"input": [], "metadata": {"task_id": tid}},
                }
            )
    return rows


class TestRowHelpers:
    def test_row_task_id_top_level_and_metadata(self) -> None:
        assert row_task_id({"task_id": "x"}) == "x"
        assert row_task_id({"responses_create_params": {"metadata": {"task_id": "y"}}}) == "y"
        assert row_task_id({"responses_create_params": {}}) is None

    def test_index_rows_by_task_groups_repeats(self) -> None:
        rows = _materialized_rows(["t0", "t1"], repeats=2)
        by_task = index_rows_by_task(rows)
        assert set(by_task) == {"t0", "t1"}
        assert len(by_task["t0"]) == 2

    def test_build_stage_rows_tags_and_offsets_task_indices(self) -> None:
        by_task = index_rows_by_task(_materialized_rows(["t0", "t1"], repeats=2))
        # Each task is judged against a single assigned reference.
        rows = build_stage_rows(by_task, {"t0": "b", "t1": "c"}, stage_index=2)
        assert len(rows) == 4  # 2 tasks x 2 repeats
        ref_by_task = {r["task_id"]: r["reference_ids"] for r in rows}
        assert ref_by_task["t0"] == ["b"]
        assert ref_by_task["t1"] == ["c"]
        for row in rows:
            assert row["stage_index"] == 2
        # The task index is offset by stage_index * stride (2 base tasks); the rollout
        # index keeps matching the on-disk deliverable repeat dir.
        assert {(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in rows} == {
            (4, 0),
            (4, 1),
            (5, 0),
            (5, 1),
        }

    def test_build_stage_rows_skips_unknown_tasks(self) -> None:
        by_task = index_rows_by_task(_materialized_rows(["t0"]))
        rows = build_stage_rows(by_task, {"t0": "a", "missing": "a"}, stage_index=0)
        assert len(rows) == 1

    def test_build_stage_rows_tags_reuse_for_produced(self) -> None:
        by_task = index_rows_by_task(_materialized_rows(["t0", "t1"], repeats=2))
        # t0's two repeats were already produced; t1 is new this stage.
        produced = {("t0", 0), ("t0", 1)}
        rows = build_stage_rows(by_task, {"t0": "a", "t1": "a"}, stage_index=1, produced=produced)
        reuse = {(r["task_id"], r.get("reuse_cached_deliverable", False)) for r in rows}
        assert ("t0", True) in reuse
        assert ("t1", False) in reuse

    def test_build_stage_rows_no_reuse_without_produced(self) -> None:
        by_task = index_rows_by_task(_materialized_rows(["t0"]))
        rows = build_stage_rows(by_task, {"t0": "a"}, stage_index=0)
        assert all("reuse_cached_deliverable" not in r for r in rows)

    def test_tag_results_stamps_identity(self) -> None:
        row = {
            TASK_INDEX_KEY_NAME: 3,
            ROLLOUT_INDEX_KEY_NAME: 7,
            AGENT_REF_KEY_NAME: {"name": "ag"},
            "task_id": "t3",
        }
        result = {"per_reference": {}, "reward": 1.0}
        tagged = tag_results(
            [(row, result)],
            stage_index=1,
            expected_final_stage_index=2,
            expected_stage_row_count=17,
        )
        assert tagged[0][TASK_INDEX_KEY_NAME] == 3
        assert tagged[0][ROLLOUT_INDEX_KEY_NAME] == 7
        assert tagged[0]["stage_index"] == 1
        assert tagged[0]["expected_final_stage_index"] == 2
        assert tagged[0]["expected_stage_row_count"] == 17
        assert tagged[0]["task_id"] == "t3"

    def test_tag_results_keeps_a_lost_session_a_terminal_verification_failure(self, tmp_path: Path) -> None:
        row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, AGENT_REF_KEY_NAME: {"name": "ag"}, "task_id": "t0"}

        tagged = tag_results([(row, lost_session_verification("server restarted"))], stage_index=0)

        # A masked lost session holds no measurement, so it must not count as a judged success.
        assert tagged[0][NG_FAILURE_CLASS_KEY] == ENVIRONMENT_SERVER_FAILURE_CLASS
        assert tagged[0]["_ng_failure_stage"] == "verification"
        assert is_terminal_failure(tagged[0])
        assert not _is_retryable_failure(tagged[0])
        output = tmp_path / "rollouts.jsonl"
        route_stage_rows(output, tagged)
        assert load_persisted_rows(output) == {}


# ---------------------------------------------------------------------------
# Staged loop
# ---------------------------------------------------------------------------


def _distribution(task_ids: List[str]) -> Dict[str, Dict[str, object]]:
    return {"grp": {"percentage": 1.0, "task_ids": list(task_ids)}}


def _fake_run_rollouts_factory(target_elo: float = 1300.0):
    """Eval beats refs below ``target_elo`` and loses to those above ⇒ MLE lands
    near ``target_elo``, so stage-2 reference selection zooms in around it."""

    async def fake_run_rollouts(rows: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for row in rows:
            per_ref: Dict[str, Any] = {}
            for rid in row["reference_ids"]:
                elo = REF_ELOS[rid]
                if elo < target_elo:
                    per_ref[rid] = {"wins": 9, "losses": 1, "ties": 0, "reference_elo": elo}
                else:
                    per_ref[rid] = {"wins": 1, "losses": 9, "ties": 0, "reference_elo": elo}
            result = {
                "task_id": row["task_id"],
                "per_reference": per_ref,
                "total_wins": sum(p["wins"] for p in per_ref.values()),
                "total_losses": sum(p["losses"] for p in per_ref.values()),
                "total_ties": 0,
            }
            pairs.append((row, result))
        return pairs

    return fake_run_rollouts


class TestFinalStageIsTerminal:
    """A coverage-rejected run that never reached its final stage must fail."""

    @staticmethod
    def _summary(stage_index: int, **extra: Any) -> Dict[str, Any]:
        return {"stage_index": stage_index, **extra}

    def test_coverage_rejected_empty_final_stage_raises(self) -> None:
        # Stage 0 was rejected on coverage with nothing left to retry, so stage 1
        # was never planned and the declared final stage has no rows.
        with pytest.raises(RuntimeError, match="produced no rows for it"):
            _require_final_stage_rows(
                [{"stage_index": 0}],
                2,
                [self._summary(0, incomplete=True, coverage_blocked=True)],
            )

    def test_retryable_stop_does_not_raise(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Rows still retryable: a resume continues the run, so this is not terminal."""
        _require_final_stage_rows(
            [{"stage_index": 0}],
            2,
            [self._summary(0, incomplete=True, coverage_blocked=False)],
        )

        message = capsys.readouterr().err
        assert "stopped after stage 1/2" in message
        assert "--resume" in message

    def test_final_stage_with_some_rows_does_not_raise(self) -> None:
        """A partial final stage is left to aggregation (reported degraded), not fatal."""
        _require_final_stage_rows(
            [{"stage_index": 0}, {"stage_index": 1}],
            2,
            [self._summary(0), self._summary(1, incomplete=True, coverage_blocked=True)],
        )

    def test_complete_run_does_not_raise(self, capsys: pytest.CaptureFixture[str]) -> None:
        _require_final_stage_rows(
            [{"stage_index": 0}, {"stage_index": 1}],
            2,
            [self._summary(0), self._summary(1)],
        )

        assert capsys.readouterr().err == ""

    async def test_coverage_rejection_marks_the_stage_summary(self) -> None:
        """The loop itself still returns; it only records why it stopped."""
        task_ids = [f"t{i}" for i in range(4)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": [{"num_models": 4}, {"num_models": 2}]}).stages,
            seed=0,
        )

        async def no_battle_evidence(rows_in: List[Dict[str, Any]]):
            return [(row, {"task_id": row["task_id"], "per_reference": {}}) for row in rows_in]

        all_results, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, no_battle_evidence
        )

        assert not any(row.get("stage_index") == 1 for row in all_results)
        assert summaries[-1]["coverage_blocked"] is True
        with pytest.raises(RuntimeError, match="produced no rows for it"):
            _require_final_stage_rows(all_results, len(cfg.stages), summaries)


class TestRunStages:
    async def test_sample_only_materialized_tasks_and_cap_first_stage(self) -> None:
        selected = ["t2", "t4", "t8"]
        config = parse_multistage_config({"enabled": True, "stages": [{"num_tasks": 3, "num_models": 1, "seed": 3}]})
        results, summaries = await run_multistage_stages(
            config,
            REF_ELOS,
            _distribution([f"t{i}" for i in range(10)]),
            _materialized_rows(selected),
            _fake_run_rollouts_factory(),
        )
        assert sorted(row["task_id"] for row in results) == selected
        assert summaries[0]["reference_ids"] == ["b"]
        assert all(set(row["per_reference"]) == {"b"} for row in results)

    async def test_threads_elo_and_shrinks_references(self) -> None:
        task_ids = [f"t{i}" for i in range(20)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            # Full task set each stage (robust ELO); stage 1 narrows to 2 refs.
            stages=parse_multistage_config({"enabled": True, "stages": [{"num_models": 4}, {"num_models": 2}]}).stages,
            seed=0,
        )
        all_results, summaries = await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            rows,
            _fake_run_rollouts_factory(),
        )

        assert all(row["expected_final_stage_index"] == 1 for row in all_results)
        assert all(row["expected_stage_row_count"] == 20 for row in all_results)

        # Stage 0 uses all references; stage 1 shrinks to the 2 closest to the
        # stage-0 estimate (~1300 ⇒ b=1200, c=1400).
        assert summaries[0]["reference_ids"] == ["a", "b", "c", "d"]
        assert summaries[1]["reference_ids"] == ["b", "c"]
        assert summaries[0]["eval_elo"] is not None
        assert summaries[1]["eval_elo"] is not None

        # All rollouts accumulated and tagged with their stage.
        assert len(all_results) == summaries[0]["num_rollouts"] + summaries[1]["num_rollouts"]
        assert {r["stage_index"] for r in all_results} == {0, 1}

        # Rows are identified by (stage_index, task_index, rollout_index): the
        # raw (task_index, rollout_index) may recur across stages (same rollout
        # judged against a different reference subset), but adding stage_index
        # makes every row unique. Indices are never offset.
        keys = [(r["stage_index"], r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in all_results]
        assert len(keys) == len(set(keys))

    async def test_default_full_dataset_and_single_reference_per_task(self) -> None:
        # With num_tasks omitted, every stage judges the FULL task set, and each
        # task's row carries a single reference drawn from the stage's included set.
        task_ids = [f"t{i}" for i in range(40)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            # No num_tasks ⇒ full dataset; stage 1 narrows to 2 references.
            stages=parse_multistage_config({"enabled": True, "stages": [{"num_models": 4}, {"num_models": 2}]}).stages,
            seed=0,
        )

        seen: List[Tuple[int, str, List[str]]] = []
        base_run = _fake_run_rollouts_factory()

        async def recording_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                seen.append((r["stage_index"], r["task_id"], list(r["reference_ids"])))
            return await base_run(rows_in)

        _, summaries = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, recording_run)

        for stage_index, pool in ((0, {"a", "b", "c", "d"}), (1, {"b", "c"})):
            stage_seen = [(t, refs) for s, t, refs in seen if s == stage_index]
            # Full dataset: every task appears exactly once this stage.
            assert {t for t, _ in stage_seen} == set(task_ids)
            # Exactly one reference per task, always from the included pool.
            assert all(len(refs) == 1 for _, refs in stage_seen)
            assert {refs[0] for _, refs in stage_seen}.issubset(pool)
            # With 40 tasks over the pool, every included reference is used.
            assert {refs[0] for _, refs in stage_seen} == pool
            assert summaries[stage_index]["num_tasks"] == len(task_ids)

    async def test_num_tasks_limits_sampled_task_count(self) -> None:
        # An explicit num_tasks samples exactly that many tasks for the stage.
        task_ids = [f"t{i}" for i in range(40)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            # Stage 0 samples 6 tasks; stage 1 defaults to the full 40.
            stages=parse_multistage_config({"enabled": True, "stages": [{"num_tasks": 6}, {"num_models": 2}]}).stages,
            seed=0,
        )

        seen: Dict[int, set] = {0: set(), 1: set()}
        base_run = _fake_run_rollouts_factory()

        async def recording_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                seen[r["stage_index"]].add(r["task_id"])
            return await base_run(rows_in)

        _, summaries = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, recording_run)

        assert len(seen[0]) == 6
        assert summaries[0]["num_tasks"] == 6
        assert len(seen[1]) == 40
        assert summaries[1]["num_tasks"] == 40

    async def test_reuses_deliverables_across_stages(self) -> None:
        # Nested tasks ⇒ stage 1 ⊇ stage 0, so every stage-0 task recurs in
        # stage 1 and must be reused (not re-run) there.
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3", "6:2"]}).stages,
            seed=0,
            nested_tasks=True,
        )

        seen_reuse: List[Tuple[int, str, bool]] = []
        base_run = _fake_run_rollouts_factory()

        async def recording_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                seen_reuse.append((r["stage_index"], r["task_id"], bool(r.get("reuse_cached_deliverable"))))
            return await base_run(rows_in)

        _, summaries = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, recording_run)

        stage0_tasks = {t for s, t, _ in seen_reuse if s == 0}
        # No reuse in stage 0 (nothing produced yet).
        assert all(not reused for s, _, reused in seen_reuse if s == 0)
        # Every stage-1 row for a stage-0 task is flagged for reuse; brand-new
        # stage-1 tasks are produced fresh.
        for stage, task, reused in seen_reuse:
            if stage == 1:
                assert reused == (task in stage0_tasks)
        assert summaries[1]["num_reused"] == len(stage0_tasks)

    async def test_reuse_disabled_reruns_every_stage(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3", "6:2"]}).stages,
            seed=0,
            nested_tasks=True,
            reuse_cached_deliverables=False,
        )
        _, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, _fake_run_rollouts_factory()
        )
        assert summaries[0]["num_reused"] == 0
        assert summaries[1]["num_reused"] == 0

    async def test_emits_lifecycle_events(self) -> None:
        task_ids = [f"t{i}" for i in range(6)]
        events: List[str] = []
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["2", "3:2"]}).stages,
            seed=1,
        )
        await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            _materialized_rows(task_ids),
            _fake_run_rollouts_factory(),
            on_event=lambda name, data: events.append(name),
        )
        assert events[0] == "planned"
        assert events.count("stage_start") == 2
        assert events.count("stage_end") == 2


class TestAssignmentRepairSeam:
    """The planner dispatches the repair callback's mapping and records its receipt."""

    @staticmethod
    def _cfg() -> MultiStageRunConfig:
        return MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": [{"num_tasks": 4}]}).stages,
            seed=0,
        )

    async def test_repaired_assignment_is_dispatched_and_recorded(self) -> None:
        task_ids = [f"t{i}" for i in range(4)]
        calls: List[Tuple[int, List[str], Dict[str, str]]] = []

        def repair(stage_index, reference_ids, original):
            calls.append((stage_index, list(reference_ids), dict(original)))
            target = sorted(reference_ids)[0]
            return {task_id: target for task_id in original}, {"schema": "test", "changes": []}

        resume = RecordingResume()
        results, _ = await run_multistage_stages(
            self._cfg(),
            REF_ELOS,
            _distribution(task_ids),
            _materialized_rows(task_ids),
            _fake_run_rollouts_factory(),
            resume=resume,
            assignment_repair=repair,
        )

        assert [call[0] for call in calls] == [0]
        # The uniform draw spread the tasks; only the repair collapsed them onto "a".
        assert set(calls[0][2].values()) != {"a"}
        assert {reference_id for row in results for reference_id in row["per_reference"]} == {"a"}
        plan = resume.planned[0][1]
        assert set(plan["task_reference_ids"].values()) == {"a"}
        assert plan["transport_assignment_repair"] == {"schema": "test", "changes": []}

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda mapping: dict(list(mapping.items())[1:]), "changed the stage task set"),
            (lambda mapping: {task_id: "not_a_reference" for task_id in mapping}, "outside the stage"),
        ],
        ids=["drops-a-task", "unknown-reference"],
    )
    async def test_contract_violations_raise(self, mutate, message: str) -> None:
        task_ids = [f"t{i}" for i in range(4)]

        with pytest.raises(ValueError, match=message):
            await run_multistage_stages(
                self._cfg(),
                REF_ELOS,
                _distribution(task_ids),
                _materialized_rows(task_ids),
                _fake_run_rollouts_factory(),
                assignment_repair=lambda stage_index, reference_ids, original: (mutate(dict(original)), {}),
            )


class TestTransportIneligibleTaskReplacement:
    @staticmethod
    def _cfg(*, enabled: bool) -> MultiStageRunConfig:
        return parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 3}, {"num_tasks": 6, "num_models": 1}],
                "seed": 7,
                "replace_transport_ineligible_tasks": enabled,
            }
        )

    async def test_replaces_strict_calibration_task_and_preserves_reference_slot(self) -> None:
        task_ids = [f"t{i}" for i in range(6)]
        successful_run = _fake_run_rollouts_factory()
        stage_zero_calls: List[List[str]] = []
        blocked_task_id: Optional[str] = None

        async def run(rows: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            nonlocal blocked_task_id
            pairs = await successful_run(rows)
            if rows and rows[0]["stage_index"] == 0:
                stage_zero_calls.append([row["task_id"] for row in rows])
                if blocked_task_id is None:
                    blocked_task_id = rows[0]["task_id"]
                return [
                    (
                        row,
                        {
                            NG_FAILURE_CLASS_KEY: "transport_ineligible",
                            NG_TERMINAL_KEY: True,
                            "task_id": row["task_id"],
                        },
                    )
                    if row["task_id"] == blocked_task_id
                    else (row, result)
                    for row, result in pairs
                ]
            return pairs

        resume = RecordingResume()
        results, summaries = await run_multistage_stages(
            self._cfg(enabled=True),
            REF_ELOS,
            _distribution(task_ids),
            _materialized_rows(task_ids),
            run,
            resume=resume,
        )

        assert blocked_task_id is not None
        stage_zero_results = [row for row in results if row["stage_index"] == 0]
        assert len(stage_zero_results) == 3
        assert blocked_task_id not in {row["task_id"] for row in stage_zero_results}
        assert [len(call) for call in stage_zero_calls] == [3, 1]
        replacement = summaries[0]["transport_replacements"][0]
        assert replacement["before"] == blocked_task_id
        latest_plan = [plan for index, plan in resume.planned if index == 0][-1]
        assert replacement["after"] in latest_plan["task_ids"]
        assert blocked_task_id not in latest_plan["task_ids"]
        assert latest_plan["task_reference_ids"][replacement["after"]] == replacement["reference_id"]
        assert len([row for row in results if row["stage_index"] == 1]) == 6

    async def test_opt_in_is_a_noop_without_transport_failures(self) -> None:
        task_ids = [f"t{i}" for i in range(6)]
        args = (REF_ELOS, _distribution(task_ids), _materialized_rows(task_ids), _fake_run_rollouts_factory())

        baseline = await run_multistage_stages(self._cfg(enabled=False), *args)
        enabled = await run_multistage_stages(self._cfg(enabled=True), *args)

        assert enabled == baseline


class TestWriteRollouts:
    def test_writes_sorted_jsonl(self, tmp_path: Path) -> None:
        results = [
            {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t1"},
            {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 5, "task_id": "t0"},
        ]
        out = write_rollouts(results, tmp_path / "rollouts.jsonl")
        lines = [json.loads(line) for line in out.read_text().splitlines()]
        assert [line["task_id"] for line in lines] == ["t0", "t1"]

    def test_fresh_file_uses_normal_umask_permissions(self, tmp_path: Path) -> None:
        control = tmp_path / "normal.jsonl"
        control.write_bytes(b"normal\n")

        out = write_rollouts(
            [{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}],
            tmp_path / "rollouts.jsonl",
        )

        assert out.stat().st_mode & 0o777 == control.stat().st_mode & 0o777

    def test_dedupes_by_stage_task_rollout(self, tmp_path: Path) -> None:
        results = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "old"},
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "new"},
            {"stage_index": 1, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "other"},
        ]
        out = write_rollouts(results, tmp_path / "rollouts.jsonl")
        lines = [json.loads(line) for line in out.read_text().splitlines()]
        # Dedup keeps the last write per (stage, task, rollout); stage 1 is distinct.
        assert [line["task_id"] for line in lines] == ["new", "other"]

    def test_failed_rewrite_preserves_previous_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        out = tmp_path / "rollouts.jsonl"
        original = b'{"previous":true}\n'
        out.write_bytes(original)
        real_dumps = multistage_module.orjson.dumps
        calls = 0

        def fail_on_second_row(value, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected serialization failure")
            return real_dumps(value, *args, **kwargs)

        monkeypatch.setattr(multistage_module.orjson, "dumps", fail_on_second_row)
        rows = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0},
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0},
        ]

        with pytest.raises(RuntimeError, match="injected serialization failure"):
            write_rollouts(rows, out)

        assert out.read_bytes() == original
        assert list(tmp_path.glob(".rollouts.jsonl.merge-*")) == []


# ---------------------------------------------------------------------------
# Resume seam (pure, in-memory)
# ---------------------------------------------------------------------------


class TestMaterializedInputs:
    """A multistage run's stage rows pair with its rollouts for ``gym eval reverify``."""

    def test_reverify_pairs_every_stage_and_forwards_its_identity(self, tmp_path: Path) -> None:
        from nemo_gym.eval.rollout_reverification import _build_verify_payload, _yield_inputs_and_rollouts_paired
        from resources_servers.gdpval.app import GDPValVerifyRequest

        rows = _materialized_rows(["t0", "t1"])
        assignment = {"t0": "a", "t1": "a"}
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        for index in range(2):
            plan = {"stage_index": index, "status": "planned", "reference_ids": ["a"], "task_ids": ["t0", "t1"]}
            append_journal_record(journal, {**plan, "task_reference_ids": assignment}, "FP")
        append_journal_record(
            journal, {"stage_index": 1, "status": "partial_complete", "included_keys": [[2, 0]]}, "FP"
        )
        stage_rows = [
            row for index in range(2) for row in build_stage_rows(index_rows_by_task(rows), assignment, index)
        ]
        write_rollouts([{**row, **cached_deliverable_verify_body(row), "reward": 0.5} for row in stage_rows], out)

        inputs = write_materialized_inputs(out, journal, rows, total_stages=2)
        requests = [
            GDPValVerifyRequest.model_validate(_build_verify_payload(pair))
            for pair in _yield_inputs_and_rollouts_paired(inputs, out)
        ]

        assert sorted((request.stage_index, request.ng_task_index) for request in requests) == [
            (0, 0),
            (0, 1),
            (1, 2),
            (1, 3),
        ]
        assert {request.expected_final_stage_index for request in requests} == {1}
        assert {request.expected_stage_row_count for request in requests} == {2}
        accepted = {(request.stage_index, request.accepted_stage_row_count) for request in requests}
        assert accepted == {(0, None), (1, 1)}


class RecordingResume(StageResume):
    """In-memory StageResume that records callback invocations.

    ``gated_keys`` defaults to the successes in ``rows_by_stage``; pass it
    explicitly to model terminal / max-attempt gating from the sidecar.
    """

    def __init__(
        self,
        plans=None,
        outcomes=None,
        rows_by_stage=None,
        gated_keys=None,
        elapsed_by_stage=None,
        reuse_cached_keys=None,
        attempts_by_stage=None,
        latest_failures_by_stage=None,
        latest_attempt_dispositions_by_stage=None,
    ) -> None:
        self.planned: List[Tuple[int, dict]] = []
        self.completed: List[Tuple[int, dict]] = []
        self.appended: Dict[int, List[Dict[str, Any]]] = {}
        self.restarted: List[int] = []
        rows_by_stage = dict(rows_by_stage or {})
        if gated_keys is None:
            gated_keys = {
                i: {(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in rows}
                for i, rows in rows_by_stage.items()
            }
        super().__init__(
            plans=dict(plans or {}),
            outcomes=dict(outcomes or {}),
            rows_by_stage=rows_by_stage,
            gated_keys=dict(gated_keys),
            on_plan=lambda i, p: self.planned.append((i, p)),
            on_outcome=lambda i, o: self.completed.append((i, o)),
            on_rows=lambda i, r: self.appended.setdefault(i, []).extend(r),
            on_restart=self.restarted.append,
            elapsed_by_stage=dict(elapsed_by_stage or {}),
            reuse_cached_keys=dict(reuse_cached_keys or {}),
            attempts_by_stage=dict(attempts_by_stage or {}),
            latest_failures_by_stage=dict(latest_failures_by_stage or {}),
            latest_attempt_dispositions_by_stage=dict(latest_attempt_dispositions_by_stage or {}),
        )


def _two_stage_cfg(seed=0, nested=False) -> MultiStageRunConfig:
    return MultiStageRunConfig(
        enabled=True,
        stages=parse_multistage_config({"enabled": True, "stages": ["3", "5:2"]}).stages,
        seed=seed,
        nested_tasks=nested,
    )


class TestResumeSeam:
    async def test_resume_none_is_backward_compatible(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = _two_stage_cfg()
        run = _fake_run_rollouts_factory()
        base = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, run)
        again = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, run, resume=None)
        # Byte-for-byte identical result rows and summaries.
        assert base[0] == again[0]
        assert base[1] == again[1]

    @pytest.mark.parametrize("incomplete", [False, True])
    async def test_complete_stage_skips_dispatch_and_threads_elo(self, incomplete) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids, repeats=2)
        cfg = _two_stage_cfg()

        # First pass with no resume produces stage-0 tagged rows we can cache.
        full_run = _fake_run_rollouts_factory()
        all_results, base_summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, full_run
        )
        stage0_rows = [r for r in all_results if r["stage_index"] == 0]
        if incomplete:
            stage0_rows.pop()
        stage0_plan = {
            "stage_index": 0,
            "reference_ids": base_summaries[0]["reference_ids"],
            "task_ids": list(dict.fromkeys(row["task_id"] for row in stage0_rows)),
        }
        resume = RecordingResume(
            plans={0: stage0_plan},
            outcomes={0: {"stage_index": 0, "status": "complete", "eval_elo": base_summaries[0]["eval_elo"]}},
            rows_by_stage={0: stage0_rows},
        )

        dispatched: List[int] = []

        async def counting_run(rows_in: List[Dict[str, Any]]):
            dispatched.append(len(rows_in))
            return await full_run(rows_in)

        results, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, counting_run, resume=resume
        )

        if incomplete:
            # A stage recorded complete but missing a planned row is stale: it is
            # re-dispatched rather than reused, so the run still ends complete.
            assert len(dispatched) == 2
            assert not summaries[0].get("cached")
        else:
            # Stage 0 was not dispatched; only stage 1 ran. Its ELO was re-fit from
            # the cached rows and threaded into stage 1's reference selection.
            assert len(dispatched) == 1
            assert summaries[0]["cached"] is True
            assert summaries[1]["reference_ids"] == base_summaries[1]["reference_ids"]
        assert summaries[0]["num_rollouts"] == 6
        config = SharedRolloutCollectionConfig(output_jsonl_fpath="rollouts.jsonl", require_complete=True)
        config.check_completion(
            expected=sum(s["num_rollouts"] for s in summaries), results=results, retryable=False, made_progress=True
        )
        with pytest.raises(RuntimeError, match="15/16 samples completed"):
            config.check_completion(
                expected=sum(s["num_rollouts"] for s in summaries),
                results=results[:-1],
                retryable=True,
                made_progress=True,
            )

    async def test_interrupted_stage_redispatches_only_missing(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = _two_stage_cfg()
        full_run = _fake_run_rollouts_factory()

        all_results, base_summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, full_run
        )
        # Cache all but one of stage 0's successful rows: the missing one must be
        # re-dispatched; the rest must not.
        stage0_rows = [r for r in all_results if r["stage_index"] == 0]
        stage0_task_ids = list(dict.fromkeys(r["task_id"] for r in stage0_rows))
        cached_stage0 = stage0_rows[:-1]
        missing_key = (stage0_rows[-1][TASK_INDEX_KEY_NAME], stage0_rows[-1][ROLLOUT_INDEX_KEY_NAME])

        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "reference_ids": base_summaries[0]["reference_ids"],
                    "task_ids": stage0_task_ids,
                }
            },
            rows_by_stage={0: cached_stage0},
        )

        dispatched_keys: List[Tuple[int, int]] = []

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                if r["stage_index"] == 0:
                    dispatched_keys.append((r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
            return await full_run(rows_in)

        _, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, capturing_run, resume=resume
        )

        assert dispatched_keys == [missing_key]
        # Only the newly dispatched row is passed to on_rows.
        assert len(resume.appended[0]) == 1
        # Final stage-0 result count equals the full run (cached + re-dispatched).
        assert summaries[0]["num_rollouts"] == base_summaries[0]["num_rollouts"]

    async def test_completed_cached_stage_stamps_full_expected_row_count(self) -> None:
        task_ids = ["t0", "t1"]
        rows = _materialized_rows(task_ids, repeats=2)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["2"]}).stages,
            seed=0,
        )
        full_results, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, _fake_run_rollouts_factory()
        )
        # Model a completed stage with one persisted success and the other rows
        # accounted for by terminal/max-attempt sidecars. The success must still
        # declare the full planned cardinality, not the cached success count.
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "reference_ids": summaries[0]["reference_ids"],
                    "task_ids": task_ids,
                }
            },
            outcomes={0: {"stage_index": 0, "status": "complete"}},
            rows_by_stage={0: [full_results[0]]},
            gated_keys={0: {(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in full_results}},
        )

        async def no_dispatch(rows_in: List[Dict[str, Any]]):
            raise AssertionError("completed cached stage must not dispatch")

        cached_results, _ = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, no_dispatch, resume=resume
        )

        assert len(cached_results) == 1
        assert cached_results[0]["expected_stage_row_count"] == 4
        assert cached_results[0]["expected_final_stage_index"] == 0

    async def test_completed_stage_with_missing_cached_key_is_reopened(self) -> None:
        task_ids = ["t0", "t1"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["2"]}).stages,
            seed=0,
        )
        full_run = _fake_run_rollouts_factory()
        full_results, summaries = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, full_run)
        missing = full_results[-1]
        missing_key = (missing[TASK_INDEX_KEY_NAME], missing[ROLLOUT_INDEX_KEY_NAME])
        cached = full_results[:-1]
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "reference_ids": summaries[0]["reference_ids"],
                    "task_ids": task_ids,
                }
            },
            outcomes={0: {"stage_index": 0, "status": "complete"}},
            rows_by_stage={0: cached},
        )
        dispatched: List[Tuple[int, int]] = []

        async def capture(rows_in: List[Dict[str, Any]]):
            dispatched.extend((row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in rows_in)
            return await full_run(rows_in)

        results, result_summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, capture, resume=resume
        )

        assert dispatched == [missing_key]
        assert len(results) == len(full_results)
        assert result_summaries[0].get("cached") is not True

    async def test_reopened_calibration_invalidates_dependent_stage(self) -> None:
        task_ids = ["t0", "t1", "t2"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3", "3:2"]}).stages,
            seed=0,
        )
        baseline_resume = RecordingResume()
        successful_run = _fake_run_rollouts_factory()
        baseline_results, _ = await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            rows,
            successful_run,
            resume=baseline_resume,
        )
        rows_by_stage = {
            stage_index: [row for row in baseline_results if row["stage_index"] == stage_index]
            for stage_index in (0, 1)
        }
        missing = rows_by_stage[0].pop()
        missing_key = (missing[TASK_INDEX_KEY_NAME], missing[ROLLOUT_INDEX_KEY_NAME])
        resumed = RecordingResume(
            plans=dict(baseline_resume.planned),
            outcomes=dict(baseline_resume.completed),
            rows_by_stage=rows_by_stage,
        )
        dispatched: List[Tuple[int, Tuple[int, int]]] = []

        async def capture(rows_in: List[Dict[str, Any]]):
            dispatched.extend(
                (
                    row["stage_index"],
                    (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]),
                )
                for row in rows_in
            )
            return await successful_run(rows_in)

        await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            rows,
            capture,
            resume=resumed,
        )

        assert resumed.restarted == [0]
        assert [key for stage, key in dispatched if stage == 0] == [missing_key]
        assert len([key for stage, key in dispatched if stage == 1]) == 3

    async def test_resumed_empty_fit_blocks_adaptive_next_stage(self) -> None:
        task_ids = [f"t{i}" for i in range(6)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["2:4", "2:2", "2:1"]}).stages,
            seed=0,
            reuse_cached_deliverables=False,
        )
        baseline_resume = RecordingResume()
        successful_run = _fake_run_rollouts_factory()

        async def terminal_middle_stage(rows_in: List[Dict[str, Any]]):
            if rows_in and rows_in[0]["stage_index"] == 1:
                return [
                    (
                        row,
                        {
                            NG_FAILURE_CLASS_KEY: "skipped",
                            NG_TERMINAL_KEY: True,
                        },
                    )
                    for row in rows_in
                ]
            return await successful_run(rows_in)

        baseline_results, baseline_summaries = await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            rows,
            terminal_middle_stage,
            resume=baseline_resume,
        )
        assert baseline_summaries[0]["eval_elo"] is not None
        assert baseline_summaries[1]["eval_elo"] is None

        stage0_rows = [row for row in baseline_results if row["stage_index"] == 0]
        stage0_keys = {(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in stage0_rows}
        stage1_keys = {(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in baseline_resume.appended[1]}
        resumed = RecordingResume(
            plans=dict(baseline_resume.planned[:2]),
            outcomes=dict(baseline_resume.completed[:2]),
            rows_by_stage={0: stage0_rows},
            gated_keys={0: stage0_keys, 1: stage1_keys},
        )

        dispatched_stages: List[int] = []

        async def capture_stage(rows_in: List[Dict[str, Any]]):
            dispatched_stages.extend(row["stage_index"] for row in rows_in)
            return await successful_run(rows_in)

        _, resumed_summaries = await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            _materialized_rows(task_ids),
            capture_stage,
            resume=resumed,
        )

        assert dispatched_stages == []
        assert len(resumed_summaries) == 2
        assert resumed_summaries[0]["cached"] is True
        assert resumed_summaries[1]["eval_elo"] is None

    async def test_plan_replay_is_deterministic_without_seed(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3", "5:2"]}).stages,
            seed=None,
        )
        # A recorded plan pins task_ids/reference_ids regardless of the seedless RNG.
        pinned_tasks = ["t9", "t8", "t7"]
        resume = RecordingResume(plans={0: {"stage_index": 0, "reference_ids": ["a", "b"], "task_ids": pinned_tasks}})
        seen_tasks: List[str] = []
        base = _fake_run_rollouts_factory()

        async def recording_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                if r["stage_index"] == 0:
                    seen_tasks.append(r["task_id"])
            return await base(rows_in)

        _, summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, recording_run, resume=resume
        )
        assert set(seen_tasks) == set(pinned_tasks)
        assert summaries[0]["reference_ids"] == ["a", "b"]
        # No new plan was recorded for the replayed stage.
        assert all(i != 0 for i, _ in resume.planned)

    async def test_failure_rows_are_redispatched(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = _two_stage_cfg()
        full_run = _fake_run_rollouts_factory()

        all_results, base_summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, full_run
        )
        stage0_rows = [r for r in all_results if r["stage_index"] == 0]
        stage0_task_ids = list(dict.fromkeys(r["task_id"] for r in stage0_rows))
        # Mark one cached row as a failure: load_persisted_rows drops it, so it is
        # not in rows_by_stage and must be re-dispatched.
        good = stage0_rows[:-1]
        failed = dict(stage0_rows[-1])
        failed[NG_FAILURE_CLASS_KEY] = "some_error"
        failed_key = (failed[TASK_INDEX_KEY_NAME], failed[ROLLOUT_INDEX_KEY_NAME])

        # Simulate what build_file_resume does: successes only.
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "reference_ids": base_summaries[0]["reference_ids"],
                    "task_ids": stage0_task_ids,
                }
            },
            rows_by_stage={0: good},
        )
        dispatched_keys: List[Tuple[int, int]] = []

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                if r["stage_index"] == 0:
                    dispatched_keys.append((r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
            return await full_run(rows_in)

        await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, capturing_run, resume=resume)
        assert dispatched_keys == [failed_key]

    async def test_resume_longest_first_uses_stage_aware_failure_timings(self) -> None:
        task_ids = [f"t{i}" for i in range(4)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["4"]}).stages,
            seed=0,
        )
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "reference_ids": ["a"],
                    "task_ids": task_ids,
                    "task_reference_ids": {task_id: "a" for task_id in task_ids},
                }
            },
            elapsed_by_stage={0: {(0, 0): 60.0, (2, 0): 9000.0}},
        )
        dispatched: List[int] = []
        run = _fake_run_rollouts_factory()

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            dispatched.extend(row[TASK_INDEX_KEY_NAME] for row in rows_in)
            return await run(rows_in)

        await run_multistage_stages(
            cfg,
            REF_ELOS,
            _distribution(task_ids),
            rows,
            capturing_run,
            resume=resume,
            dispatch_longest_first=True,
        )

        assert dispatched == [2, 0, 1, 3]

    async def test_resume_reuses_failed_judge_deliverable_for_matching_stage_only(self) -> None:
        task_ids = ["t0"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["1", "1"]}).stages,
            seed=0,
            # Isolate sidecar propagation from normal cross-stage reuse.
            reuse_cached_deliverables=False,
        )
        resume = RecordingResume(reuse_cached_keys={1: {(1, 0)}})
        seen: List[Tuple[int, bool]] = []
        run = _fake_run_rollouts_factory()

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            seen.extend((row["stage_index"], bool(row.get("reuse_cached_deliverable"))) for row in rows_in)
            return await run(rows_in)

        await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, capturing_run, resume=resume)

        assert seen == [(0, False), (1, True)]

    async def test_gated_sidecar_artifact_is_produced_for_later_stages(self) -> None:
        task_ids = ["t0", "t1"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [
                        {
                            "num_tasks": 2,
                            "partial_completion": {
                                "min_success_fraction": 0.5,
                                "min_per_reference_success_fraction": 0.5,
                            },
                        },
                        {"num_tasks": 2},
                    ],
                }
            ).stages,
            seed=0,
        )
        cached_success = {
            **rows[1],
            "stage_index": 0,
            "reference_ids": ["a"],
            "per_reference": {"a": {"wins": 1, "losses": 0, "ties": 0, "reference_elo": REF_ELOS["a"]}},
        }
        # Stage 0's judge-invalid row exhausted its attempts, but its sidecar
        # flag proves that the reference-independent policy artifact exists.
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "status": "planned",
                    "reference_ids": ["a"],
                    "task_ids": task_ids,
                    "task_reference_ids": {task_id: "a" for task_id in task_ids},
                }
            },
            rows_by_stage={0: [cached_success]},
            gated_keys={0: {(0, 0), (1, 0)}},
            reuse_cached_keys={0: {(0, 0)}},
            attempts_by_stage={0: {(0, 0): 3}},
        )
        seen: List[Tuple[int, int, bool]] = []
        run = _fake_run_rollouts_factory()

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            seen.extend(
                (row["stage_index"], row[TASK_INDEX_KEY_NAME], bool(row.get("reuse_cached_deliverable")))
                for row in rows_in
            )
            return await run(rows_in)

        await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, capturing_run, resume=resume)

        assert sorted(seen) == [(1, 2, True), (1, 3, True)]

    async def test_new_terminal_judge_failure_reuses_artifact_in_next_stage(self) -> None:
        task_ids = ["t0", "t1"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [
                        {
                            "num_tasks": 2,
                            "partial_completion": {
                                "min_success_fraction": 0.5,
                                "min_per_reference_success_fraction": 0.5,
                            },
                        },
                        {"num_tasks": 2},
                    ],
                }
            ).stages,
            seed=0,
        )
        seen: List[Tuple[int, int, bool]] = []
        success_run = _fake_run_rollouts_factory()

        async def terminal_then_success(rows_in: List[Dict[str, Any]]):
            seen.extend(
                (row["stage_index"], row[TASK_INDEX_KEY_NAME], bool(row.get("reuse_cached_deliverable")))
                for row in rows_in
            )
            if rows_in and rows_in[0]["stage_index"] == 0:
                pairs = await success_run(rows_in)
                row, _ = pairs[0]
                pairs[0] = (
                    row,
                    {
                        NG_FAILURE_CLASS_KEY: "permanent",
                        NG_TERMINAL_KEY: True,
                        "reuse_cached_deliverable": True,
                        "deliverables_dir": "/cached/task_t0/repeat_0",
                    },
                )
                return pairs
            return await success_run(rows_in)

        await run_multistage_stages(
            cfg,
            {"a": REF_ELOS["a"]},
            _distribution(task_ids),
            rows,
            terminal_then_success,
        )

        assert sorted(seen) == [
            (0, 0, False),
            (0, 1, False),
            (1, 2, True),
            (1, 3, True),
        ]

    async def test_third_failure_stops_adaptive_stage_without_fourth_invocation(self) -> None:
        task_ids = ["t0"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["1", "1"]}).stages,
            seed=0,
            reuse_cached_deliverables=False,
        )
        resume = RecordingResume(attempts_by_stage={0: {(0, 0): 2}})
        seen_attempts: List[Tuple[int, Any]] = []
        run = _fake_run_rollouts_factory()

        async def fail_third_then_succeed(rows_in: List[Dict[str, Any]]):
            stage_index = rows_in[0]["stage_index"]
            seen_attempts.append((stage_index, rows_in[0].get(ATTEMPT_INDEX_KEY_NAME)))
            if stage_index == 0:
                return [(rows_in[0], {NG_FAILURE_CLASS_KEY: "judge_failed"})]
            return await run(rows_in)

        await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, fail_third_then_succeed, resume=resume
        )

        assert seen_attempts == [(0, 2)]
        assert resume.completed == []
        assert resume.appended[0][0][ATTEMPT_INDEX_KEY_NAME] == 2

    async def test_drained_stage_is_not_marked_complete(self) -> None:
        task_ids = ["t0"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["1", "1"]}).stages,
            seed=0,
        )
        resume = RecordingResume()
        dispatches = 0

        async def drain(rows_in: List[Dict[str, Any]]):
            nonlocal dispatches
            dispatches += 1
            return [
                (
                    row,
                    {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True},
                )
                for row in rows_in
            ]

        results, _ = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, drain, resume=resume)

        assert results == []
        assert resume.completed == []
        assert dispatches == 1

    async def test_partial_final_stage_declares_full_expected_row_count(self) -> None:
        task_ids = ["t0", "t1"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["2", "2"]}).stages,
            seed=0,
        )
        resume = RecordingResume()
        base_run = _fake_run_rollouts_factory()
        calls = 0

        async def partial_final(rows_in: List[Dict[str, Any]]):
            nonlocal calls
            calls += 1
            pairs = await base_run(rows_in)
            if calls == 2:
                row, _ = pairs[-1]
                pairs[-1] = (row, {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True})
            return pairs

        results, _ = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, partial_final, resume=resume
        )

        final_rows = [row for row in results if row["stage_index"] == 1]
        assert len(final_rows) == 1
        assert final_rows[0]["expected_final_stage_index"] == 1
        assert final_rows[0]["expected_stage_row_count"] == 2
        assert [index for index, _ in resume.completed] == [0]


class TestPartialStageCompletion:
    @staticmethod
    def _config(
        *,
        enabled: bool,
        min_success_fraction: float = 0.6,
        min_per_reference_success_fraction: float = 0.6,
        min_successful_rows_per_reference: int = 1,
    ) -> MultiStageRunConfig:
        first_stage: Dict[str, Any] = {"num_tasks": 10}
        if enabled:
            first_stage["partial_completion"] = {
                "min_success_fraction": min_success_fraction,
                "min_per_reference_success_fraction": min_per_reference_success_fraction,
                "min_successful_rows_per_reference": min_successful_rows_per_reference,
            }
        return MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [first_stage, {"num_tasks": 10, "num_models": 1}],
                }
            ).stages,
            seed=0,
        )

    @staticmethod
    def _balanced_resume(task_ids: List[str]) -> RecordingResume:
        return RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "status": "planned",
                    "reference_ids": ["a", "b"],
                    "task_ids": task_ids,
                    "task_reference_ids": {
                        task_id: ("a" if index % 2 == 0 else "b") for index, task_id in enumerate(task_ids)
                    },
                    "seed": None,
                    "prior_eval_elo": None,
                }
            }
        )

    @staticmethod
    def _runner(
        failed_indices: set[int],
        *,
        failure_class: str = ENVIRONMENT_SERVER_FAILURE_CLASS,
        no_persist: bool = False,
        terminal: bool = False,
        empty_successes: bool = False,
        failure_fields: Optional[Dict[str, Any]] = None,
        dispatched_stages: Optional[List[int]] = None,
    ):
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            if dispatched_stages is not None:
                dispatched_stages.extend(row["stage_index"] for row in rows_in)
            pairs = await successful_run(rows_in)
            if not rows_in or rows_in[0]["stage_index"] != 0:
                return pairs

            rewritten: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for row, result in pairs:
                if row[TASK_INDEX_KEY_NAME] in failed_indices:
                    failure = {NG_FAILURE_CLASS_KEY: failure_class, **(failure_fields or {})}
                    if no_persist:
                        failure[NG_NO_PERSIST_KEY] = True
                    if terminal:
                        failure[NG_TERMINAL_KEY] = True
                    rewritten.append((row, failure))
                elif empty_successes:
                    rewritten.append((row, {"task_id": row["task_id"], "per_reference": {}}))
                else:
                    rewritten.append((row, result))
            return rewritten

        return run

    @pytest.mark.parametrize("fail_one", [False, True])
    async def test_full_calibration_floor_requires_45_judgments(self, fail_one: bool) -> None:
        task_ids = [f"t{i}" for i in range(45)]
        config = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 45,
                        "partial_completion": {
                            "min_success_fraction": 1.0,
                            "min_per_reference_success_fraction": 0.8,
                            "min_successful_rows_per_reference": 1,
                            "tolerate_unresolved": True,
                        },
                    },
                    {"num_tasks": 45, "num_models": 1},
                ],
                "seed": 0,
            }
        )
        dispatched: List[int] = []
        results, _ = await run_multistage_stages(
            config,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner(
                {0} if fail_one else set(),
                failure_class="transport_ineligible",
                terminal=True,
                dispatched_stages=dispatched,
            ),
            resume=self._balanced_resume(task_ids),
        )
        assert sum(row["stage_index"] == 0 for row in results) == 45 - int(fail_one)
        assert set(dispatched) == ({0} if fail_one else {0, 1})

    async def test_four_retryable_timeouts_keep_default_retry_stage_open(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        dispatched_stages: List[int] = []

        results, summaries = await run_multistage_stages(
            self._config(enabled=False),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}, dispatched_stages=dispatched_stages),
            resume=resume,
        )

        assert set(dispatched_stages) == {0}
        assert len([row for row in results if row["stage_index"] == 0]) == 6
        assert len(summaries) == 1
        assert resume.completed == []

    async def test_existing_41_of_45_timeout_stage_advances_without_redispatch(self, tmp_path: Path) -> None:
        task_ids = [f"t{i}" for i in range(45)]
        rows = _materialized_rows(task_ids)
        reference_elos = {f"ref_{index}": 600.0 + 100.0 * index for index in range(9)}
        reference_ids = list(reference_elos)
        strict_cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 45}, {"num_tasks": 45, "num_models": 4}],
                "seed": 0,
            }
        )
        partial_cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 45,
                        "partial_completion": {
                            "min_success_fraction": 0.9,
                            "min_per_reference_success_fraction": 0.8,
                            "min_successful_rows_per_reference": 1,
                        },
                    },
                    {"num_tasks": 45, "num_models": 4},
                ],
                "seed": 0,
            }
        )
        distribution = _distribution(task_ids)
        strict_fingerprint = compute_fingerprint(strict_cfg, reference_elos, distribution)
        partial_fingerprint = compute_fingerprint(partial_cfg, reference_elos, distribution)
        assert partial_fingerprint == strict_fingerprint

        output = tmp_path / "rollouts.jsonl"
        output.write_bytes(b"")
        journal = journal_path_for(output)
        task_reference_ids = {task_id: reference_ids[index // 5] for index, task_id in enumerate(task_ids)}
        append_journal_record(
            journal,
            {
                "stage_index": 0,
                "status": "planned",
                "reference_ids": reference_ids,
                "task_ids": task_ids,
                "task_reference_ids": task_reference_ids,
                "seed": None,
                "prior_eval_elo": None,
            },
            strict_fingerprint,
        )

        async def successful(rows_in: List[Dict[str, Any]]):
            pairs = []
            for row in rows_in:
                reference_id = row["reference_ids"][0]
                reference_elo = reference_elos[reference_id]
                wins = 6 if reference_elo < 1000 else 4
                pairs.append(
                    (
                        row,
                        {
                            "task_id": row["task_id"],
                            "per_reference": {
                                reference_id: {
                                    "wins": wins,
                                    "losses": 10 - wins,
                                    "ties": 0,
                                    "reference_elo": reference_elo,
                                }
                            },
                        },
                    )
                )
            return pairs

        timeout_indices = {0, 5, 10, 15}

        async def first_allocation(rows_in: List[Dict[str, Any]]):
            assert {row["stage_index"] for row in rows_in} == {0}
            pairs = await successful(rows_in)
            return [
                (row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS})
                if row[TASK_INDEX_KEY_NAME] in timeout_indices
                else (row, result)
                for row, result in pairs
            ]

        first_results, first_summaries = await run_multistage_stages(
            strict_cfg,
            reference_elos,
            distribution,
            rows,
            first_allocation,
            resume=build_file_resume(output, journal, strict_fingerprint),
        )
        assert len(first_results) == 41
        assert len(first_summaries) == 1
        assert read_journal(journal)[1] == {}
        assert set(load_latest_failures(output)[0]) == {(index, 0) for index in timeout_indices}

        dispatched_stages: List[int] = []

        async def resumed_allocation(rows_in: List[Dict[str, Any]]):
            dispatched_stages.extend(row["stage_index"] for row in rows_in)
            if any(row["stage_index"] == 0 for row in rows_in):
                pytest.fail("persisted Stage-0 timeouts were unexpectedly redispatched")
            pairs = await successful(rows_in)
            row, _ = pairs[-1]
            pairs[-1] = (row, {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True})
            return pairs

        resumed_results, resumed_summaries = await run_multistage_stages(
            partial_cfg,
            reference_elos,
            distribution,
            rows,
            resumed_allocation,
            resume=build_file_resume(output, journal, partial_fingerprint),
        )

        assert set(dispatched_stages) == {1}
        assert len([row for row in resumed_results if row["stage_index"] == 0]) == 41
        assert len([row for row in resumed_results if row["stage_index"] == 1]) == 44
        assert resumed_summaries[0]["partial"] is True
        assert resumed_summaries[0]["success_fraction"] == pytest.approx(41 / 45)
        plans, outcomes, fingerprint = read_journal(journal)
        assert fingerprint == partial_fingerprint
        assert 1 in plans
        assert outcomes[0]["status"] == "partial_complete"
        assert len(outcomes[0]["omitted_keys"]) == 4
        assert 1 not in outcomes
        assert all(record["success_fraction"] >= 0.8 for record in outcomes[0]["per_reference"].values())

        final_dispatches: List[Tuple[int, int]] = []

        async def finish_final_stage(rows_in: List[Dict[str, Any]]):
            final_dispatches.extend((row["stage_index"], row[TASK_INDEX_KEY_NAME]) for row in rows_in)
            return await successful(rows_in)

        final_results, final_summaries = await run_multistage_stages(
            partial_cfg,
            reference_elos,
            distribution,
            rows,
            finish_final_stage,
            resume=build_file_resume(output, journal, partial_fingerprint),
        )

        assert len(final_dispatches) == 1
        assert final_dispatches[0][0] == 1
        assert len([row for row in final_results if row["stage_index"] == 0]) == 41
        assert len([row for row in final_results if row["stage_index"] == 1]) == 45
        assert len(final_summaries) == 2
        assert read_journal(journal)[1][1]["status"] == "complete"

    async def test_no_persist_retry_overrides_older_timeout_on_resume(self, tmp_path: Path) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 10,
                        "partial_completion": {
                            "min_success_fraction": 0.8,
                            "min_per_reference_success_fraction": 0.8,
                        },
                    },
                    {"num_tasks": 10, "num_models": 1},
                ],
                "seed": 0,
            }
        )
        reference_elos = {"a": 1000.0}
        distribution = _distribution(task_ids)
        output = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(output)
        fingerprint = compute_fingerprint(cfg, reference_elos, distribution)
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def first_attempt(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            return [
                (row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS})
                if row["stage_index"] == 0 and row[TASK_INDEX_KEY_NAME] >= 6
                else (row, result)
                for row, result in pairs
            ]

        _, first_summaries = await run_multistage_stages(
            cfg,
            reference_elos,
            distribution,
            rows,
            first_attempt,
            resume=build_file_resume(output, journal, fingerprint),
        )
        assert len(first_summaries) == 1

        async def drained_retry(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            return [
                (
                    row,
                    {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True},
                )
                if row[TASK_INDEX_KEY_NAME] >= 8
                else (row, result)
                for row, result in pairs
            ]

        _, second_summaries = await run_multistage_stages(
            cfg,
            reference_elos,
            distribution,
            rows,
            drained_retry,
            resume=build_file_resume(output, journal, fingerprint),
        )
        assert len(second_summaries) == 1
        dispositions = load_latest_attempt_dispositions(journal)[0]
        assert dispositions[(8, 0)][NG_NO_PERSIST_KEY] is True
        assert dispositions[(9, 0)][NG_NO_PERSIST_KEY] is True

        dispatched: List[Tuple[int, int]] = []

        async def final_retry(rows_in: List[Dict[str, Any]]):
            dispatched.extend((row["stage_index"], row[TASK_INDEX_KEY_NAME]) for row in rows_in)
            return await successful_run(rows_in)

        _, final_summaries = await run_multistage_stages(
            cfg,
            reference_elos,
            distribution,
            rows,
            final_retry,
            resume=build_file_resume(output, journal, fingerprint),
        )

        assert sorted(index for stage, index in dispatched if stage == 0) == [8, 9]
        assert {stage for stage, _ in dispatched} == {0, 1}
        assert len(final_summaries) == 2

    async def test_newer_sidecar_failure_overrides_older_timeout_disposition(self, tmp_path: Path) -> None:
        task_ids = [f"t{i}" for i in range(5)]
        rows = _materialized_rows(task_ids)
        strict_cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 5}, {"num_tasks": 5, "num_models": 1}],
                "seed": 0,
            }
        )
        partial_cfg = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 5,
                        "partial_completion": {
                            "min_success_fraction": 0.8,
                            "min_per_reference_success_fraction": 0.8,
                        },
                    },
                    {"num_tasks": 5, "num_models": 1},
                ],
                "seed": 0,
            }
        )
        reference_elos = {"a": 1000.0}
        distribution = _distribution(task_ids)
        output = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(output)
        fingerprint = compute_fingerprint(strict_cfg, reference_elos, distribution)
        assert compute_fingerprint(partial_cfg, reference_elos, distribution) == fingerprint
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def initial_timeout(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            return [
                (row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS})
                if row[TASK_INDEX_KEY_NAME] == 4
                else (row, result)
                for row, result in pairs
            ]

        _, first_summaries = await run_multistage_stages(
            strict_cfg,
            reference_elos,
            distribution,
            rows,
            initial_timeout,
            resume=build_file_resume(output, journal, fingerprint),
        )
        assert len(first_summaries) == 1
        timeout = load_latest_failures(output)[0][(4, 0)]
        assert (
            load_latest_attempt_dispositions(journal)[0][(4, 0)][NG_FAILURE_CLASS_KEY]
            == ENVIRONMENT_SERVER_FAILURE_CLASS
        )

        # Simulate a crash after the newer sidecar row is fsynced but before its
        # disposition is appended to the journal.
        route_stage_rows(output, [{**timeout, NG_FAILURE_CLASS_KEY: "reference_missing"}])
        assert load_latest_failures(output)[0][(4, 0)][NG_FAILURE_CLASS_KEY] == "reference_missing"
        assert (
            load_latest_attempt_dispositions(journal)[0][(4, 0)][NG_FAILURE_CLASS_KEY]
            == ENVIRONMENT_SERVER_FAILURE_CLASS
        )

        dispatched: List[Tuple[int, int]] = []

        async def capture(rows_in: List[Dict[str, Any]]):
            dispatched.extend((row["stage_index"], row[TASK_INDEX_KEY_NAME]) for row in rows_in)
            return await successful_run(rows_in)

        _, summaries = await run_multistage_stages(
            partial_cfg,
            reference_elos,
            distribution,
            rows,
            capture,
            resume=build_file_resume(output, journal, fingerprint),
        )

        assert [task_index for stage, task_index in dispatched if stage == 0] == [4]
        assert {stage for stage, _ in dispatched} == {0, 1}
        assert len(summaries) == 2

    async def test_explicit_timeout_only_policy_advances_with_balanced_coverage(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        dispatched_stages: List[int] = []

        results, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}, dispatched_stages=dispatched_stages),
            resume=resume,
        )

        assert set(dispatched_stages) == {0, 1}
        assert len(summaries) == 2
        assert summaries[0]["partial"] is True
        assert summaries[0]["success_fraction"] == pytest.approx(0.6)
        assert summaries[0]["num_omitted"] == 4
        assert len([row for row in results if row["stage_index"] == 1]) == 10
        assert [index for index, _ in resume.completed] == [0, 1]
        outcome = resume.completed[0][1]
        assert outcome["status"] == "partial_complete"
        assert len(outcome["included_keys"]) == 6
        assert len(outcome["omitted_keys"]) == 4
        assert outcome["per_reference"]["a"]["success_fraction"] == pytest.approx(0.6)
        assert outcome["per_reference"]["b"]["success_fraction"] == pytest.approx(0.6)

    @pytest.mark.parametrize(
        ("failure_class", "no_persist"),
        [("reference_missing", False), (ENVIRONMENT_SERVER_FAILURE_CLASS, True)],
    )
    async def test_policy_rejects_non_retryable_or_unpersisted_omissions(
        self, failure_class: str, no_persist: bool
    ) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        dispatched_stages: List[int] = []

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner(
                {0, 1, 2, 3},
                failure_class=failure_class,
                no_persist=no_persist,
                dispatched_stages=dispatched_stages,
            ),
            resume=resume,
        )

        assert set(dispatched_stages) == {0}
        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_rejects_missing_elo_fit(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}, empty_successes=True),
            resume=resume,
        )

        assert summaries[0]["eval_elo"] is None
        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_rejects_one_success_row_without_battle_evidence(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def one_empty_battle(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            if rows_in and rows_in[0]["stage_index"] == 0:
                row, result = pairs[0]
                pairs[0] = (row, {**result, "per_reference": {}})
            return pairs

        _, summaries = await run_multistage_stages(
            self._config(enabled=True, min_success_fraction=0.8),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            one_empty_battle,
            resume=resume,
        )

        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_requires_evidence_for_every_selected_reference(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = RecordingResume(
            plans={
                0: {
                    "stage_index": 0,
                    "status": "planned",
                    "reference_ids": ["a", "b"],
                    "task_ids": task_ids,
                    "task_reference_ids": {task_id: "a" for task_id in task_ids},
                    "seed": None,
                    "prior_eval_elo": None,
                }
            }
        )

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            _fake_run_rollouts_factory(target_elo=1100.0),
            resume=resume,
        )

        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_rejects_inadequate_per_reference_coverage(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 2, 4, 6}),
            resume=resume,
        )

        assert summaries[0]["eval_elo"] is not None
        assert len(summaries) == 1
        assert resume.completed == []

    @pytest.mark.parametrize(
        ("min_success_fraction", "min_per_reference_success_fraction", "min_successful_rows_per_reference"),
        [
            (0.8, 0.5, 1),
            (0.6, 0.5, 4),
        ],
        ids=["overall-fraction", "minimum-rows-per-reference"],
    )
    async def test_policy_enforces_independent_coverage_floors(
        self,
        min_success_fraction: float,
        min_per_reference_success_fraction: float,
        min_successful_rows_per_reference: int,
    ) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        cfg = self._config(
            enabled=True,
            min_success_fraction=min_success_fraction,
            min_per_reference_success_fraction=min_per_reference_success_fraction,
            min_successful_rows_per_reference=min_successful_rows_per_reference,
        )

        _, summaries = await run_multistage_stages(
            cfg,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}),
            resume=resume,
        )

        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_separates_existing_terminal_and_new_timeout_omissions(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def mixed_failures(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            if not rows_in or rows_in[0]["stage_index"] != 0:
                return pairs
            rewritten = []
            for row, result in pairs:
                task_index = row[TASK_INDEX_KEY_NAME]
                if task_index == 0:
                    rewritten.append((row, {NG_FAILURE_CLASS_KEY: "skipped", NG_TERMINAL_KEY: True}))
                elif task_index in {1, 2, 3}:
                    rewritten.append((row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}))
                else:
                    rewritten.append((row, result))
            return rewritten

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            mixed_failures,
            resume=resume,
        )

        assert len(summaries) == 2
        outcome = resume.completed[0][1]
        assert outcome["status"] == "partial_complete"
        assert outcome["accepted_unresolved_keys"] == [[1, 0], [2, 0], [3, 0]]
        assert outcome["already_resolved_omitted_keys"] == [[0, 0]]

    async def test_enabled_policy_is_a_coverage_floor_for_terminal_omissions(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)

        _, summaries = await run_multistage_stages(
            self._config(
                enabled=True,
                min_success_fraction=0.9,
                min_per_reference_success_fraction=0.5,
            ),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1}, failure_class="skipped", terminal=True),
            resume=resume,
        )

        assert len(summaries) == 1
        assert resume.completed == []

    async def test_policy_rejects_undispatched_row(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def omit_one_result(rows_in: List[Dict[str, Any]]):
            pairs = await successful_run(rows_in)
            if rows_in and rows_in[0]["stage_index"] == 0:
                return pairs[:-1]
            return pairs

        _, summaries = await run_multistage_stages(
            self._config(enabled=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            omit_one_result,
            resume=resume,
        )

        assert len(summaries) == 1
        assert resume.completed == []

    @staticmethod
    def _final_stage_only_config(min_success_fraction: float) -> MultiStageRunConfig:
        return MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [
                        {
                            "num_tasks": 10,
                            "partial_completion": {
                                "min_success_fraction": min_success_fraction,
                                "min_per_reference_success_fraction": 0.5,
                            },
                        }
                    ],
                }
            ).stages,
            seed=0,
        )

    async def test_final_stage_policy_stamps_accepted_row_count(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)

        results, summaries = await run_multistage_stages(
            self._final_stage_only_config(0.9),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0}, failure_class="skipped", terminal=True),
            resume=resume,
        )

        assert len(results) == 9
        assert {row[ACCEPTED_STAGE_ROW_COUNT_KEY] for row in results} == {9}
        assert summaries[0]["partial"] is True
        [(index, outcome)] = resume.completed
        assert index == 0
        assert outcome["status"] == "partial_complete"
        assert len(outcome["omitted_keys"]) == 1

        cached = RecordingResume(
            plans=resume.plans,
            outcomes={0: outcome},
            rows_by_stage={0: [row for row in resume.appended[0] if NG_FAILURE_CLASS_KEY not in row]},
            gated_keys={0: {(i, 0) for i in range(10)}},
        )
        dispatched: List[int] = []
        resumed, _ = await run_multistage_stages(
            self._final_stage_only_config(0.9),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner(set(), dispatched_stages=dispatched),
            resume=cached,
        )
        assert dispatched == []
        assert {row[ACCEPTED_STAGE_ROW_COUNT_KEY] for row in resumed} == {9}

    async def test_final_stage_below_policy_floor_is_not_stamped(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = self._balanced_resume(task_ids)

        results, summaries = await run_multistage_stages(
            self._final_stage_only_config(0.9),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1}, failure_class="skipped", terminal=True),
            resume=resume,
        )

        assert len(results) == 8
        assert all(ACCEPTED_STAGE_ROW_COUNT_KEY not in row for row in results)
        assert "incomplete" not in summaries[0]
        assert resume.completed == [(0, {"stage_index": 0, "status": "complete"})]

    async def test_invalid_directly_constructed_policy_is_rejected(self) -> None:
        task_ids = ["t0"]
        cfg = self._config(enabled=True)
        assert cfg.stages[0].partial_completion is not None
        cfg.stages[0].partial_completion.min_success_fraction = 1.1

        with pytest.raises(ValueError, match="min_success_fraction"):
            await run_multistage_stages(
                cfg,
                {"a": 1000.0},
                _distribution(task_ids),
                _materialized_rows(task_ids),
                _fake_run_rollouts_factory(),
            )

    async def test_cached_partial_snapshot_with_invalid_evidence_is_not_reused(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        cfg = self._config(enabled=True)
        initial_resume = self._balanced_resume(task_ids)
        results, _ = await run_multistage_stages(
            cfg,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}),
            resume=initial_resume,
        )
        stage0_rows = [row for row in results if row["stage_index"] == 0]
        corrupted_rows = [dict(row, per_reference={}) for row in stage0_rows]
        outcome = initial_resume.completed[0][1]
        all_stage0_keys = {(index, 0) for index in range(10)}
        resumed = RecordingResume(
            plans={0: initial_resume.plans[0]},
            outcomes={0: outcome},
            rows_by_stage={0: corrupted_rows},
            gated_keys={0: all_stage0_keys},
        )
        dispatched_stages: List[int] = []

        with pytest.raises(RuntimeError, match="cached partial stage 0 snapshot is invalid"):
            await run_multistage_stages(
                cfg,
                {"a": 1000.0, "b": 1200.0},
                _distribution(task_ids),
                _materialized_rows(task_ids),
                self._runner(set(), dispatched_stages=dispatched_stages),
                resume=resumed,
            )

        assert dispatched_stages == []
        assert resumed.completed == []

    async def test_cached_partial_snapshot_rejects_changed_valid_evidence(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        cfg = self._config(enabled=True)
        initial_resume = self._balanced_resume(task_ids)
        results, _ = await run_multistage_stages(
            cfg,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}),
            resume=initial_resume,
        )
        stage0_rows = [deepcopy(row) for row in results if row["stage_index"] == 0]
        reference_id = next(iter(stage0_rows[0]["per_reference"]))
        counts = stage0_rows[0]["per_reference"][reference_id]
        counts["wins"] += 1
        resumed = RecordingResume(
            plans={0: initial_resume.plans[0]},
            outcomes={0: initial_resume.completed[0][1]},
            rows_by_stage={0: stage0_rows},
            gated_keys={0: {(index, 0) for index in range(10)}},
        )
        dispatched_stages: List[int] = []

        with pytest.raises(RuntimeError, match="cached partial stage 0 snapshot is invalid"):
            await run_multistage_stages(
                cfg,
                {"a": 1000.0, "b": 1200.0},
                _distribution(task_ids),
                _materialized_rows(task_ids),
                self._runner(set(), dispatched_stages=dispatched_stages),
                resume=resumed,
            )

        assert dispatched_stages == []

    async def test_changed_policy_does_not_reuse_frozen_partial_outcome(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        initial_cfg = self._config(enabled=True)
        initial_resume = self._balanced_resume(task_ids)
        results, _ = await run_multistage_stages(
            initial_cfg,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._runner({0, 1, 2, 3}),
            resume=initial_resume,
        )
        outcome = initial_resume.completed[0][1]
        stage0_rows = [row for row in results if row["stage_index"] == 0]
        resumed = RecordingResume(
            plans={0: initial_resume.plans[0]},
            outcomes={0: outcome},
            rows_by_stage={0: stage0_rows},
            gated_keys={0: {(index, 0) for index in range(10)}},
        )

        with pytest.raises(RuntimeError, match="cached partial stage 0 snapshot is invalid"):
            await run_multistage_stages(
                self._config(enabled=True, min_success_fraction=0.5),
                {"a": 1000.0, "b": 1200.0},
                _distribution(task_ids),
                _materialized_rows(task_ids),
                self._runner(set()),
                resume=resumed,
            )

    async def test_file_resume_freezes_partial_rows_and_ignores_late_success(self, tmp_path: Path) -> None:
        task_ids = [f"t{i}" for i in range(5)]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config(
                {
                    "enabled": True,
                    "stages": [
                        {
                            "num_tasks": 5,
                            "partial_completion": {
                                "min_success_fraction": 0.8,
                                "min_per_reference_success_fraction": 0.8,
                            },
                        },
                        {"num_tasks": 5, "num_models": 1},
                    ],
                }
            ).stages,
            seed=0,
        )
        reference_elos = {"a": 1000.0}
        distribution = _distribution(task_ids)
        output = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(output)
        fingerprint = compute_fingerprint(cfg, reference_elos, distribution)

        first_resume = build_file_resume(output, journal, fingerprint)
        _, first_summaries = await run_multistage_stages(
            cfg,
            reference_elos,
            distribution,
            rows,
            self._runner({4}),
            resume=first_resume,
        )
        plans, outcomes, _ = read_journal(journal)
        assert outcomes[0]["status"] == "partial_complete"
        assert first_summaries[0]["num_omitted"] == 1
        original_stage0_elo = first_summaries[0]["eval_elo"]
        original_stage1_plan = deepcopy(plans[1])

        omitted_key = tuple(outcomes[0]["omitted_keys"][0])
        late_base = next(row for row in rows if (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) == omitted_key)
        route_stage_rows(
            output,
            [
                {
                    TASK_INDEX_KEY_NAME: omitted_key[0],
                    ROLLOUT_INDEX_KEY_NAME: omitted_key[1],
                    AGENT_REF_KEY_NAME: late_base[AGENT_REF_KEY_NAME],
                    "stage_index": 0,
                    "task_id": late_base["task_id"],
                    "per_reference": {"a": {"wins": 1, "losses": 0, "ties": 0, "reference_elo": 1000.0}},
                }
            ],
        )

        resumed = build_file_resume(output, journal, fingerprint)

        async def no_dispatch(rows_in: List[Dict[str, Any]]):
            pytest.fail(f"completed partial run unexpectedly dispatched {len(rows_in)} row(s)")

        resumed_results, resumed_summaries = await run_multistage_stages(
            cfg,
            reference_elos,
            distribution,
            rows,
            no_dispatch,
            resume=resumed,
        )

        resumed_stage0 = [row for row in resumed_results if row["stage_index"] == 0]
        assert len(resumed_stage0) == 4
        assert omitted_key not in {(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in resumed_stage0}
        assert resumed_summaries[0]["partial"] is True
        assert resumed_summaries[0]["num_rollouts"] == 5
        assert resumed_summaries[0]["num_successful"] == 4
        assert resumed_summaries[0]["eval_elo"] == pytest.approx(original_stage0_elo)
        assert resumed.plans[1] == original_stage1_plan


class TestFingerprint:
    def test_stable_and_config_sensitive(self) -> None:
        dist = _distribution(["t0", "t1", "t2"])
        cfg = _two_stage_cfg()
        fp1 = compute_fingerprint(cfg, REF_ELOS, dist)
        fp2 = compute_fingerprint(cfg, REF_ELOS, dist)
        assert fp1 == fp2

        other_dist = _distribution(["t0", "t1", "t9"])
        assert compute_fingerprint(cfg, REF_ELOS, other_dist) != fp1

        other_elos = dict(REF_ELOS, a=999.0)
        assert compute_fingerprint(cfg, other_elos, dist) != fp1

        cfg2 = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["4", "5:2"]}).stages,
            seed=0,
        )
        assert compute_fingerprint(cfg2, REF_ELOS, dist) != fp1

    def test_percentage_change_invalidates(self) -> None:
        # Same task-id sets but different group weights ⇒ seeded sampling draws
        # different tasks, so the fingerprint must differ.
        cfg = _two_stage_cfg()
        dist_a = {
            "g0": {"percentage": 0.5, "task_ids": ["t0", "t1"]},
            "g1": {"percentage": 0.5, "task_ids": ["t2", "t3"]},
        }
        dist_b = {
            "g0": {"percentage": 0.9, "task_ids": ["t0", "t1"]},
            "g1": {"percentage": 0.1, "task_ids": ["t2", "t3"]},
        }
        assert compute_fingerprint(cfg, REF_ELOS, dist_a) != compute_fingerprint(cfg, REF_ELOS, dist_b)

    def test_transport_replacement_policy_invalidates(self) -> None:
        dist = _distribution(["t0", "t1"])
        strict = parse_multistage_config({"enabled": True, "stages": ["1", "2"]})
        replacement = parse_multistage_config(
            {"enabled": True, "stages": ["1", "2"], "replace_transport_ineligible_tasks": True}
        )

        assert compute_fingerprint(strict, REF_ELOS, dist) != compute_fingerprint(replacement, REF_ELOS, dist)

    def test_partial_completion_policy_preserves_rollout_cache_fingerprint(self) -> None:
        dist = _distribution(["t0", "t1"])
        strict = parse_multistage_config(
            {"enabled": True, "stages": [{"num_tasks": 1}, {"num_tasks": 2, "num_models": 1}]}
        )
        partial = parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 1,
                        "partial_completion": {
                            "min_success_fraction": 0.9,
                            "min_per_reference_success_fraction": 0.5,
                        },
                    },
                    {"num_tasks": 2, "num_models": 1},
                ],
            }
        )
        changed_threshold = deepcopy(partial)
        assert changed_threshold.stages[0].partial_completion is not None
        changed_threshold.stages[0].partial_completion.min_success_fraction = 0.8

        strict_fingerprint = compute_fingerprint(strict, REF_ELOS, dist)
        partial_fingerprint = compute_fingerprint(partial, REF_ELOS, dist)
        assert partial_fingerprint == strict_fingerprint
        assert compute_fingerprint(changed_threshold, REF_ELOS, dist) == partial_fingerprint

    def test_materialized_rows_and_result_affecting_run_config_invalidate(self) -> None:
        cfg = _two_stage_cfg()
        dist = _distribution(["t0"])
        rows = _materialized_rows(["t0"])
        run_config = SimpleNamespace(
            agent_name="gdpval_stirrup_agent",
            input_jsonl_fpath="tasks.jsonl",
            limit=None,
            num_repeats=1,
            num_repeats_add_seed=False,
            responses_create_params={"temperature": 0.6},
            prompt_config="prompt.yaml",
            skills=None,
        )
        baseline = compute_fingerprint(
            cfg,
            REF_ELOS,
            dist,
            materialized_rows=rows,
            rollout_collection_config=run_config,
        )

        changed_prompt_row = [dict(rows[0], responses_create_params={"input": [{"role": "user", "content": "new"}]})]
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=changed_prompt_row,
                rollout_collection_config=run_config,
            )
            != baseline
        )

        changed_repeats = SimpleNamespace(**vars(run_config))
        changed_repeats.num_repeats = 2
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=rows,
                rollout_collection_config=changed_repeats,
            )
            != baseline
        )

        remapped = [dict(rows[0], **{TASK_INDEX_KEY_NAME: 99})]
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=remapped,
                rollout_collection_config=run_config,
            )
            != baseline
        )

    def test_fixed_policy_and_judge_config_invalidate_fingerprint(self) -> None:
        cfg = _two_stage_cfg()
        dist = _distribution(["t0"])
        rows = _materialized_rows(["t0"])
        runtime = {
            "policy_model": {"responses_api_models": {"vllm": {"model": "/checkpoints/policy-a"}}},
            "gdpval_resources_server": {
                "resources_servers": {
                    "gdpval": {
                        "num_comparison_trials": 2,
                        "judge_responses_create_params_overrides": {"model": "judge-a"},
                    }
                }
            },
            "operational_logging": {"level": "INFO"},
        }
        baseline = compute_fingerprint(
            cfg,
            REF_ELOS,
            dist,
            materialized_rows=rows,
            resolved_global_config=runtime,
        )

        changed_policy = deepcopy(runtime)
        changed_policy["policy_model"]["responses_api_models"]["vllm"]["model"] = "/checkpoints/policy-b"
        changed_judge = deepcopy(runtime)
        changed_judge["gdpval_resources_server"]["resources_servers"]["gdpval"]["num_comparison_trials"] = 4
        changed_strict_trials = deepcopy(runtime)
        changed_strict_trials["gdpval_resources_server"]["resources_servers"]["gdpval"]["strict_comparison_trials"] = (
            True
        )
        changed_logging = deepcopy(runtime)
        changed_logging["operational_logging"]["level"] = "DEBUG"

        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=rows,
                resolved_global_config=changed_policy,
            )
            != baseline
        )
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=rows,
                resolved_global_config=changed_strict_trials,
            )
            != baseline
        )
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=rows,
                resolved_global_config=changed_judge,
            )
            != baseline
        )
        assert (
            compute_fingerprint(
                cfg,
                REF_ELOS,
                dist,
                materialized_rows=rows,
                resolved_global_config=changed_logging,
            )
            == baseline
        )

    def test_input_path_relocation_does_not_invalidate_fingerprint(self) -> None:
        """The CLI's generated preprocessed-input path moves between releases.

        Input identity is the materialized rows' content, which is hashed
        already; the path string must not stale a journal on its own.
        """
        cfg = _two_stage_cfg()
        dist = _distribution(["t0"])
        rows = _materialized_rows(["t0"])

        def run_config(path: str) -> SimpleNamespace:
            return SimpleNamespace(
                agent_name="gdpval_stirrup_agent",
                input_jsonl_fpath=path,
                limit=None,
                num_repeats=1,
                num_repeats_add_seed=False,
                responses_create_params=None,
                prompt_config=None,
                skills=None,
            )

        old_layout = "/runs/out/preprocessed_datasets/tasks.jsonl"
        new_layout = "/runs/out/rollouts/preprocessed_datasets/tasks.jsonl"
        assert compute_fingerprint(
            cfg, REF_ELOS, dist, materialized_rows=rows, rollout_collection_config=run_config(old_layout)
        ) == compute_fingerprint(
            cfg, REF_ELOS, dist, materialized_rows=rows, rollout_collection_config=run_config(new_layout)
        )

    def test_endpoint_liveness_knobs_do_not_invalidate_fingerprint(self) -> None:
        cfg = _two_stage_cfg()
        dist = _distribution(["t0"])

        def runtime(**endpoint_knobs: Any) -> Dict[str, Any]:
            return {
                "policy": {
                    "responses_api_models": {
                        "vllm": {"model": "/checkpoints/policy-a", "uses_reasoning_parser": True, **endpoint_knobs}
                    }
                }
            }

        baseline = compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=runtime())
        with_knobs = runtime(
            endpoint_file="/tmp/endpoint.json",
            endpoint_stale_grace_s=300.0,
            endpoint_connection_retries=8,
            endpoint_check_interval_s=10.0,
        )
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=with_knobs) == baseline

        changed_parser = runtime()
        changed_parser["policy"]["responses_api_models"]["vllm"]["uses_reasoning_parser"] = False
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=changed_parser) != baseline

    def test_runtime_bind_addresses_do_not_invalidate_fingerprint(self) -> None:
        cfg = _two_stage_cfg()
        dist = _distribution(["t0"])
        runtime = _runtime_components_with_bind_addresses("node-a", 0)
        rebound_runtime = _runtime_components_with_bind_addresses("node-b", 100)

        baseline = compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=runtime)
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=rebound_runtime) == baseline

        changed_nested_host = deepcopy(rebound_runtime)
        changed_nested_host["agent"]["responses_api_agents"]["stirrup"]["worker_target"]["host"] = (
            "other-sandbox.internal"
        )
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=changed_nested_host) != baseline

        changed_nested_port = deepcopy(rebound_runtime)
        changed_nested_port["agent"]["responses_api_agents"]["stirrup"]["worker_target"]["port"] = 9001
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=changed_nested_port) != baseline

        changed_model = deepcopy(rebound_runtime)
        changed_model["policy"]["responses_api_models"]["vllm"]["model"] = "/checkpoints/policy-b"
        assert compute_fingerprint(cfg, REF_ELOS, dist, resolved_global_config=changed_model) != baseline


class TestJournalIO:
    def test_journal_round_trip_latest_wins(self, tmp_path: Path) -> None:
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        journal = journal_path_for(tmp_path / "rollouts.jsonl")
        assert journal.name == "rollouts_multistage_state.jsonl"
        # Plan carries references/tasks; completion is just a marker (eval_elo is
        # re-fit from rows on resume, so it is not stored).
        append_journal_record(journal, {"stage_index": 0, "status": "planned", "reference_ids": ["a"]}, "FP")
        append_journal_record(journal, {"stage_index": 0, "status": "complete"}, "FP")
        append_journal_record(journal, {"stage_index": 1, "status": "planned", "reference_ids": ["b", "c"]}, "FP")

        plans, outcomes, fingerprint = read_journal(journal)
        assert fingerprint == "FP"
        assert plans[0]["reference_ids"] == ["a"]
        assert plans[1]["reference_ids"] == ["b", "c"]
        assert outcomes[0] == {"stage_index": 0, "status": "complete", "fingerprint": "FP"}
        assert "eval_elo" not in outcomes[0]
        assert 1 not in outcomes

    def test_read_journal_missing_file(self, tmp_path: Path) -> None:
        plans, outcomes, fp = read_journal(tmp_path / "nope.jsonl")
        assert plans == {} and outcomes == {} and fp is None

    def test_load_persisted_rows_groups_by_stage(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        results = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"},
            # Defensive: a legacy failure row in the main jsonl is still dropped.
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "task_id": "t1",
                NG_FAILURE_CLASS_KEY: "boom",
            },
            {"stage_index": 1, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"},
        ]
        with out.open("wb") as handle:
            for r in results:
                handle.write(json.dumps(r).encode() + b"\n")
        by_stage = load_persisted_rows(out)
        assert len(by_stage[0]) == 1  # legacy failure dropped
        assert by_stage[0][0]["task_id"] == "t0"
        assert len(by_stage[1]) == 1

    def test_build_file_resume_persists_via_callbacks(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        # Seed one persisted success row + one journal plan.
        with out.open("wb") as handle:
            handle.write(
                json.dumps(
                    {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"}
                ).encode()
                + b"\n"
            )
        with journal.open("wb") as handle:
            handle.write(
                json.dumps(
                    {"stage_index": 0, "status": "planned", "reference_ids": ["a"], "fingerprint": "FP"}
                ).encode()
                + b"\n"
            )

        resume = build_file_resume(out, journal, "FP")
        assert 0 in resume.plans
        assert len(resume.rows_by_stage[0]) == 1

        resume.on_plan(1, {"stage_index": 1, "status": "planned", "reference_ids": ["b"]})
        resume.on_rows(
            1,
            [
                {
                    "stage_index": 1,
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    "task_id": "t0",
                    AGENT_REF_KEY_NAME: {"name": "gdpval_stirrup_agent"},
                }
            ],
        )
        resume.on_outcome(1, {"stage_index": 1, "status": "complete"})

        plans, outcomes, fp = read_journal(journal)
        assert fp == "FP"
        assert 1 in plans and 1 in outcomes
        assert len(load_persisted_rows(out)[1]) == 1


class TestFailureRouting:
    def test_route_stage_rows_splits_by_outcome(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        out = tmp_path / "rollouts.jsonl"
        rows = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"},
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "task_id": "t1",
                NG_FAILURE_CLASS_KEY: "boom",
            },
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 2,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "task_id": "t2",
                NG_NO_PERSIST_KEY: True,
            },
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 3,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "task_id": "t3",
                NG_NO_PERSIST_KEY: True,
                NG_DISPATCH_DRAINED_KEY: True,
            },
        ]
        rows = [{**row, NG_ENVIRONMENT_SERVER_KEY: "gdpval_environment_server"} for row in rows]
        outcomes: List[Tuple[str, str]] = []
        monkeypatch.setattr(rollout_collection_module, "is_metrics_exporter_active", lambda: True)
        monkeypatch.setattr(
            rollout_collection_module,
            "record_rollout_completed",
            lambda outcome, *, dispatch_name, **kwargs: outcomes.append((outcome, dispatch_name)),
        )
        route_stage_rows(out, rows)

        main = [json.loads(line) for line in out.read_text().splitlines()]
        sidecar = [json.loads(line) for line in failures_path_for(out).read_text().splitlines()]
        # Success -> main; failure -> sidecar (with stage_index); kill_shaped -> nowhere.
        assert [r["task_id"] for r in main] == ["t0"]
        assert [r["task_id"] for r in sidecar] == ["t1"]
        assert sidecar[0]["stage_index"] == 0
        # Counted as run_from_config counts them; a drained row never ran, so it is not counted.
        assert outcomes == [
            ("scored", "gdpval_environment_server"),
            ("failed", "gdpval_environment_server"),
            ("omitted", "gdpval_environment_server"),
        ]

    def test_load_gated_keys_terminal_and_max_attempts(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        # One success in main jsonl (stage 0, task 0).
        with out.open("wb") as handle:
            handle.write(
                json.dumps(
                    {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"}
                ).encode()
                + b"\n"
            )
        # Sidecar: task 1 terminal (never retried), task 2 hit 3 attempts (gated),
        # task 3 has 1 attempt (still re-dispatchable).
        sidecar = failures_path_for(out)
        entries = [
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: "x",
                NG_TERMINAL_KEY: True,
            },
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"},
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"},
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"},
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 3, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"},
        ]
        with sidecar.open("wb") as handle:
            for e in entries:
                handle.write(json.dumps(e).encode() + b"\n")

        rows_by_stage = load_persisted_rows(out)
        gated = load_gated_keys(out, rows_by_stage)
        # Success + terminal + max-attempts are gated; the single-attempt one is not.
        assert (0, 0) in gated[0]
        assert (1, 0) in gated[0]
        assert (2, 0) in gated[0]
        assert (3, 0) not in gated[0]

    def test_a_resubmit_offset_gives_capped_stage_rows_a_fresh_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        out = tmp_path / "rollouts.jsonl"
        out.write_bytes(b"")
        capped = {"stage_index": 1, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"}
        failures_path_for(out).write_bytes(b"".join(json.dumps(capped).encode() + b"\n" for _ in range(3)))
        assert (2, 0) in load_gated_keys(out, {})[1]

        # `gym eval resubmit` records the sidecar length; the three earlier attempts no longer count to the cap.
        (tmp_path / "rollouts_resubmit_offset").write_text("3\n")
        assert (2, 0) not in load_gated_keys(out, {}).get(1, set())
        assert load_failure_attempts(out, since_resubmit=True) == {}
        # Attempt identities stay cumulative, so a retry's capture key does not collide with an earlier one.
        assert load_failure_attempts(out) == {1: {(2, 0): 3}}

    def test_reopening_stage_prunes_all_downstream_persisted_state(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        main_rows = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 9, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "keep"},
            {"stage_index": 1, TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "stale-1"},
            {"stage_index": 2, TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "stale-2"},
        ]
        out.write_text("".join(json.dumps(row) + "\n" for row in main_rows))
        failures = [
            {
                "stage_index": 0,
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: "judge_failed",
                "elapsed_seconds": 10,
                "reuse_cached_deliverable": True,
            },
            {
                "stage_index": 1,
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                NG_FAILURE_CLASS_KEY: "judge_failed",
                "elapsed_seconds": 20,
                "reuse_cached_deliverable": True,
            },
        ]
        failures_path_for(out).write_text("".join(json.dumps(row) + "\n" for row in failures))
        for stage_index in range(3):
            append_journal_record(
                journal,
                {
                    "stage_index": stage_index,
                    "status": "planned",
                    "reference_ids": ["a"],
                    "task_ids": [f"t{stage_index}"],
                },
                "FP",
            )
            append_journal_record(journal, {"stage_index": stage_index, "status": "complete"}, "FP")

        resume = build_file_resume(out, journal, "FP")

        assert set(resume.plans) == {0}
        assert resume.outcomes == {}
        assert set(resume.rows_by_stage) == {0}
        assert set(resume.gated_keys) <= {0}
        assert set(resume.elapsed_by_stage) == {0}
        assert set(resume.reuse_cached_keys) == {0}
        assert set(resume.attempts_by_stage) == {0}
        assert {json.loads(line)["stage_index"] for line in out.read_text().splitlines()} == {0}
        assert {json.loads(line)["stage_index"] for line in failures_path_for(out).read_text().splitlines()} == {0}
        journal_records = [json.loads(line) for line in journal.read_text().splitlines()]
        assert any(row.get("status") == "restart_from_stage" and row["stage_index"] == 0 for row in journal_records)
        assert journal_records[-1]["status"] == "restart_cleanup_complete"

    def test_historical_failure_does_not_reopen_stage_after_later_success(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        main_rows = [
            {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "resolved"},
            {"stage_index": 1, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "downstream"},
        ]
        out.write_text("".join(json.dumps(row) + "\n" for row in main_rows))
        failures_path_for(out).write_text(
            json.dumps(
                {
                    "stage_index": 0,
                    TASK_INDEX_KEY_NAME: 0,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "judge_failed",
                }
            )
            + "\n"
        )
        for stage_index in range(2):
            append_journal_record(
                journal,
                {"stage_index": stage_index, "status": "planned", "reference_ids": ["a"], "task_ids": ["t0"]},
                "FP",
            )
            append_journal_record(journal, {"stage_index": stage_index, "status": "complete"}, "FP")

        resume = build_file_resume(out, journal, "FP")

        assert set(resume.outcomes) == {0, 1}
        assert set(resume.rows_by_stage) == {0, 1}
        assert not any(
            json.loads(line).get("status") == "restart_from_stage" for line in journal.read_text().splitlines()
        )

    def test_retryable_failure_reopens_stage_and_preserves_timing(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        out.write_bytes(b"")
        journal = journal_path_for(out)
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        append_journal_record(
            journal,
            {
                "stage_index": 1,
                "status": "planned",
                "reference_ids": ["a"],
                "task_ids": ["t0"],
            },
            "FP",
        )
        append_journal_record(journal, {"stage_index": 1, "status": "complete"}, "FP")
        failures_path_for(out).write_text(
            json.dumps(
                {
                    "stage_index": 1,
                    TASK_INDEX_KEY_NAME: 7,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS,
                    "elapsed_seconds": 123.0,
                    "reuse_cached_deliverable": True,
                }
            )
            + "\n"
        )

        resume = build_file_resume(out, journal, "FP")

        assert 1 not in resume.outcomes
        assert (7, 0) not in resume.gated_keys.get(1, set())
        assert load_failure_timings(out)[1][(7, 0)] == 123.0
        assert load_failure_attempts(out)[1][(7, 0)] == 1
        assert load_reuse_cached_keys(out)[1] == {(7, 0)}
        assert resume.reuse_cached_keys[1] == {(7, 0)}
        assert resume.attempts_by_stage[1][(7, 0)] == 1

    def test_skipped_failure_keeps_stage_complete(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        out.write_bytes(b"")
        journal = journal_path_for(out)
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        append_journal_record(journal, {"stage_index": 0, "status": "complete"}, "FP")
        failures_path_for(out).write_text(
            json.dumps(
                {
                    "stage_index": 0,
                    TASK_INDEX_KEY_NAME: 7,
                    ROLLOUT_INDEX_KEY_NAME: 0,
                    NG_FAILURE_CLASS_KEY: "skipped",
                    NG_TERMINAL_KEY: True,
                }
            )
            + "\n"
        )

        resume = build_file_resume(out, journal, "FP")

        assert 0 in resume.outcomes
        assert (7, 0) in resume.gated_keys[0]

    async def test_failure_row_redispatched_but_terminal_not(self) -> None:
        # A failed (non-terminal, below max) row is re-dispatched; a terminal one is not.
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = _two_stage_cfg()
        full_run = _fake_run_rollouts_factory()

        all_results, base_summaries = await run_multistage_stages(
            cfg, REF_ELOS, _distribution(task_ids), rows, full_run
        )
        stage0_rows = [r for r in all_results if r["stage_index"] == 0]
        stage0_task_ids = list(dict.fromkeys(r["task_id"] for r in stage0_rows))
        # Cache all but the last two stage-0 successes.
        good = stage0_rows[:-2]
        failing_key = (stage0_rows[-1][TASK_INDEX_KEY_NAME], stage0_rows[-1][ROLLOUT_INDEX_KEY_NAME])
        terminal_key = (stage0_rows[-2][TASK_INDEX_KEY_NAME], stage0_rows[-2][ROLLOUT_INDEX_KEY_NAME])

        # gated_keys marks the terminal one only; the failing one is NOT gated.
        good_keys = {(r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]) for r in good}
        resume = RecordingResume(
            plans={
                0: {"stage_index": 0, "reference_ids": base_summaries[0]["reference_ids"], "task_ids": stage0_task_ids}
            },
            rows_by_stage={0: good},
            gated_keys={0: good_keys | {terminal_key}},
        )

        dispatched_keys: List[Tuple[int, int]] = []

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                if r["stage_index"] == 0:
                    dispatched_keys.append((r[TASK_INDEX_KEY_NAME], r[ROLLOUT_INDEX_KEY_NAME]))
            return await full_run(rows_in)

        await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, capturing_run, resume=resume)
        assert dispatched_keys == [failing_key]
        assert terminal_key not in dispatched_keys

    async def test_only_successes_reach_all_results(self) -> None:
        # A run whose fake runner emits one failure + one kill-shaped row per stage:
        # neither reaches all_results / pooling; only successes do.
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        cfg = _two_stage_cfg()

        async def mixed_run(rows_in: List[Dict[str, Any]]):
            pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for i, row in enumerate(rows_in):
                result = {"task_id": row["task_id"], "per_reference": {}, "reward": 1.0}
                if i % 3 == 1:
                    result[NG_FAILURE_CLASS_KEY] = "boom"
                elif i % 3 == 2:
                    result[NG_NO_PERSIST_KEY] = True
                pairs.append((row, result))
            return pairs

        all_results, _ = await run_multistage_stages(cfg, REF_ELOS, _distribution(task_ids), rows, mixed_run)
        assert all(NG_FAILURE_CLASS_KEY not in r for r in all_results)
        assert all(not r.get(NG_NO_PERSIST_KEY) for r in all_results)

    async def test_runtime_stale_stage_prunes_file_backed_downstream(self, tmp_path: Path) -> None:
        task_ids = ["t0", "t1", "t2"]
        rows = _materialized_rows(task_ids)
        cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3", "3:2"]}).stages,
            seed=0,
        )
        distribution = _distribution(task_ids)
        output = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(output)
        fingerprint = compute_fingerprint(cfg, REF_ELOS, distribution)
        successful_run = _fake_run_rollouts_factory()

        await run_multistage_stages(
            cfg,
            REF_ELOS,
            distribution,
            rows,
            successful_run,
            resume=build_file_resume(output, journal, fingerprint),
        )
        persisted = [json.loads(line) for line in output.read_text().splitlines()]
        missing = next(row for row in persisted if row["stage_index"] == 0)
        missing_key = (missing[TASK_INDEX_KEY_NAME], missing[ROLLOUT_INDEX_KEY_NAME])
        output.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in persisted
                if (row["stage_index"], row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) != (0, *missing_key)
            )
        )
        aggregate_path = aggregate_metrics_path_for(output)
        aggregate_path.write_text("stale")

        resume = build_file_resume(output, journal, fingerprint)
        assert set(resume.outcomes) == {0, 1}
        dispatched: List[Tuple[int, Tuple[int, int]]] = []

        async def fresh_retry(rows_in: List[Dict[str, Any]]):
            dispatched.extend(
                (
                    row["stage_index"],
                    (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]),
                )
                for row in rows_in
            )
            pairs = await successful_run(rows_in)
            return [(row, {**result, "fresh_retry": True}) for row, result in pairs]

        await run_multistage_stages(
            cfg,
            REF_ELOS,
            distribution,
            rows,
            fresh_retry,
            resume=resume,
        )

        assert [key for stage, key in dispatched if stage == 0] == [missing_key]
        assert len([key for stage, key in dispatched if stage == 1]) == 3
        assert not aggregate_path.exists()
        final_rows = [json.loads(line) for line in output.read_text().splitlines()]
        assert len([row for row in final_rows if row["stage_index"] == 1]) == 3
        assert all(row["fresh_retry"] is True for row in final_rows if row["stage_index"] == 1)
        assert any(
            json.loads(line).get("status") == "restart_from_stage" and json.loads(line)["stage_index"] == 0
            for line in journal.read_text().splitlines()
        )
        assert set(read_journal(journal)[1]) == {0, 1}

    async def test_file_backed_resume_end_to_end(self, tmp_path: Path) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        dist = _distribution(task_ids)
        run = _fake_run_rollouts_factory()

        # Reference: uninterrupted 2-stage run.
        _, ref_summaries = await run_multistage_stages(_two_stage_cfg(), REF_ELOS, dist, rows, run)

        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, dist)

        # Simulate a crash after stage 0: run only stage 0 through a file-backed
        # resume so its plan + rows + outcome are persisted to real files.
        stage0_cfg = MultiStageRunConfig(
            enabled=True,
            stages=parse_multistage_config({"enabled": True, "stages": ["3"]}).stages,
            seed=0,
        )
        await run_multistage_stages(stage0_cfg, REF_ELOS, dist, rows, run, resume=build_file_resume(out, journal, fp))

        # Resume the full 2-stage run from the persisted files.
        dispatched_stages: List[int] = []

        async def capturing_run(rows_in: List[Dict[str, Any]]):
            for r in rows_in:
                dispatched_stages.append(r["stage_index"])
            return await run(rows_in)

        _, summaries = await run_multistage_stages(
            _two_stage_cfg(), REF_ELOS, dist, rows, capturing_run, resume=build_file_resume(out, journal, fp)
        )

        # Stage 0 reused from cache (never dispatched); only stage 1 ran.
        assert 0 not in dispatched_stages
        assert set(dispatched_stages) == {1}
        assert summaries[0]["cached"] is True
        # Threaded ELO + downstream selection match the uninterrupted run.
        assert summaries[0]["eval_elo"] == ref_summaries[0]["eval_elo"]
        assert summaries[1]["reference_ids"] == ref_summaries[1]["reference_ids"]
        assert summaries[1]["eval_elo"] == ref_summaries[1]["eval_elo"]


class TestPrepareResume:
    """The integration wiring: a fresh run must persist so a later resume can read."""

    def _cfg(self, resume_from_cache: bool) -> SimpleNamespace:
        return SimpleNamespace(resume_from_cache=resume_from_cache)

    def test_fresh_returns_writing_resume_with_empty_state(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, _distribution(["t0"]))
        resume = _prepare_resume(self._cfg(True), out, journal, fp)
        assert isinstance(resume, StageResume)
        assert resume.plans == {} and resume.outcomes == {} and resume.rows_by_stage == {}
        resume.on_plan(0, {"stage_index": 0, "status": "planned", "reference_ids": ["a"], "task_ids": ["t0"]})
        assert journal.exists()
        plans, _, got_fp = read_journal(journal)
        assert 0 in plans and got_fp == fp

    def test_a_resubmit_gives_capped_stage_rows_a_fresh_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", raising=False)
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, _distribution(["t0"]))
        out.write_bytes(b"")
        append_journal_record(journal, {"stage_index": 0, "status": "planned", "task_ids": ["t0"]}, fp)
        capped = {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, NG_FAILURE_CLASS_KEY: "x"}
        failures_path_for(out).write_bytes(b"".join(json.dumps(capped).encode() + b"\n" for _ in range(3)))
        assert (0, 0) in _prepare_resume(self._cfg(True), out, journal, fp).gated_keys[0]

        resume = _prepare_resume(SimpleNamespace(resume_from_cache=True, resubmit=True), out, journal, fp)

        assert (tmp_path / "rollouts_resubmit_offset").read_text() == "3\n"
        assert (0, 0) not in resume.gated_keys.get(0, set())

    @pytest.mark.parametrize("resume_from_cache", [False, True])
    def test_drops_the_shard_list_of_the_output_it_takes_over(self, tmp_path: Path, resume_from_cache: bool) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, _distribution(["t0"]))
        out.write_bytes(b"")
        append_journal_record(journal, {"stage_index": 0, "status": "planned", "task_ids": ["t0"]}, fp)
        aggregation_sources_path_for(out).write_text("{}")

        _prepare_resume(self._cfg(resume_from_cache), out, journal, fp)
        # A fresh run sets the list aside with the rows it names; a resumed one keeps it until it writes a row.
        assert aggregation_sources_path_for(out).exists() is resume_from_cache
        row = {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"}
        row[NG_ENVIRONMENT_SERVER_KEY] = "gdpval_environment_server"
        route_stage_rows(out, [{**row, NG_NO_PERSIST_KEY: True}])
        assert aggregation_sources_path_for(out).exists() is resume_from_cache
        route_stage_rows(out, [row])

        assert not aggregation_sources_path_for(out).exists()

    @pytest.mark.parametrize("stream", ["main", "failures"])
    def test_a_run_that_cannot_open_the_output_keeps_its_shard_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: str
    ) -> None:
        """No row is written, so the merged rows and the shards listed for them stay as they were."""
        out = tmp_path / "rollouts.jsonl"
        out.write_bytes(b"")
        aggregation_sources_path_for(out).write_text("{}")
        refused = out if stream == "main" else failures_path_for(out)
        open_path = Path.open

        def guarded_open(path, *args, **kwargs):
            if path == refused:
                raise PermissionError(f"read-only: {path}")
            return open_path(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)
        row = {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"}
        row[NG_ENVIRONMENT_SERVER_KEY] = "gdpval_environment_server"

        with pytest.raises(PermissionError):
            route_stage_rows(out, [row])
        monkeypatch.undo()

        assert aggregation_sources_path_for(out).read_text() == "{}"
        assert out.read_bytes() == b""

    def test_a_rewrite_of_the_output_drops_its_shard_list(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        row = {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "task_id": "t0"}
        out.write_text(json.dumps(row) + "\n")
        aggregation_sources_path_for(out).write_text("{}")

        write_rollouts([row], out)

        assert not aggregation_sources_path_for(out).exists()

    @pytest.mark.parametrize("prunes", [True, False], ids=["prunes a row", "prunes nothing"])
    def test_pruning_rows_drops_the_shard_list(self, tmp_path: Path, prunes: bool) -> None:
        out = tmp_path / "rollouts.jsonl"
        rows = [{"stage_index": stage, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0} for stage in (0, 1)]
        out.write_text("".join(json.dumps(row) + "\n" for row in (rows if prunes else rows[:1])))
        aggregation_sources_path_for(out).write_text("{}")

        _prune_downstream_files(out, restart_stage=0)

        assert aggregation_sources_path_for(out).exists() is not prunes

    def test_resume_disabled_clears_existing_and_empties_state(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        metrics = tmp_path / "rollouts_aggregate_metrics.json"
        out.write_text('{"x": 1}\n')
        journal.write_text('{"stage_index": 0, "status": "complete"}\n')
        metrics.write_text('{"stale": true}\n')
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, _distribution(["t0"]))
        resume = _prepare_resume(self._cfg(False), out, journal, fp)
        assert isinstance(resume, StageResume)
        assert not out.exists() and not journal.exists() and not metrics.exists()
        assert resume.outcomes == {}

    def test_stale_fingerprint_clears_and_starts_fresh(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        dist = _distribution(["t0"])
        out.write_text('{"stage_index": 0}\n')
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        append_journal_record(journal, {"stage_index": 0, "status": "complete"}, "STALEFP")
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, dist)
        resume = _prepare_resume(self._cfg(True), out, journal, fp)
        assert not out.exists() and not journal.exists()
        assert resume.outcomes == {}

    def test_runtime_bind_address_change_preserves_resume_state(self, tmp_path: Path) -> None:
        from resources_servers.gdpval.multistage_orchestrator import append_journal_record

        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        out.write_text("")
        dist = _distribution(["t0"])
        old_fingerprint = compute_fingerprint(
            _two_stage_cfg(),
            REF_ELOS,
            dist,
            resolved_global_config=_runtime_components_with_bind_addresses("node-a", 0),
        )
        append_journal_record(journal, {"stage_index": 0, "status": "complete"}, old_fingerprint)
        rebound_fingerprint = compute_fingerprint(
            _two_stage_cfg(),
            REF_ELOS,
            dist,
            resolved_global_config=_runtime_components_with_bind_addresses("node-b", 100),
        )

        resume = _prepare_resume(self._cfg(True), out, journal, rebound_fingerprint)

        assert out.exists() and journal.exists()
        assert set(resume.outcomes) == {0}

    async def test_fresh_run_persists_journal_then_resume_reuses_all(self, tmp_path: Path) -> None:
        # Regression: a fresh run through _prepare_resume must write the journal +
        # rows, so a second _prepare_resume resumes without re-dispatching anything.
        task_ids = [f"t{i}" for i in range(10)]
        rows = _materialized_rows(task_ids)
        dist = _distribution(task_ids)
        run = _fake_run_rollouts_factory()
        out = tmp_path / "rollouts.jsonl"
        journal = journal_path_for(out)
        fp = compute_fingerprint(_two_stage_cfg(), REF_ELOS, dist)
        cfg = self._cfg(True)

        r1 = _prepare_resume(cfg, out, journal, fp)
        _, base = await run_multistage_stages(_two_stage_cfg(), REF_ELOS, dist, rows, run, resume=r1)
        assert journal.exists() and out.exists()
        plans, outcomes, _ = read_journal(journal)
        assert set(plans) == {0, 1} and set(outcomes) == {0, 1}

        r2 = _prepare_resume(cfg, out, journal, fp)
        assert set(r2.outcomes) == {0, 1}

        async def no_dispatch(rows_in: List[Dict[str, Any]]):
            raise AssertionError(f"resume re-dispatched {len(rows_in)} rows; expected full cache reuse")

        _, again = await run_multistage_stages(_two_stage_cfg(), REF_ELOS, dist, rows, no_dispatch, resume=r2)
        assert all(s["cached"] for s in again)
        assert [s["reference_ids"] for s in again] == [s["reference_ids"] for s in base]
        assert [s["eval_elo"] for s in again] == [s["eval_elo"] for s in base]


class TestCompletionContract:
    """`require_complete` (set by `gym eval submit`) on the multistage driver: accepted stages pass, open ones fail."""

    TASK_IDS = [f"t{i}" for i in range(20)]
    POLICY = {
        "min_per_reference_success_fraction": 0.5,
        "min_successful_rows_per_reference": 1,
        "tolerate_unresolved": True,
    }
    LOST = {NG_FAILURE_CLASS_KEY: "kill_shaped", NG_NO_PERSIST_KEY: True}

    async def _run(
        self,
        out_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        result_for,
        *,
        resume: bool = False,
        final_min_success_fraction: float = 0.95,
    ):
        """Run stages ``[10 @ 90%, 20 tasks x 2 refs @ 95%]``; ``result_for(row, position)`` answers each row."""
        dispatched: List[Dict[str, Any]] = []
        scored = _fake_run_rollouts_factory()
        task_ids = self.TASK_IDS

        class FakeHelper:
            def _preprocess_rows_from_config(self, config):
                return _materialized_rows(task_ids)

            def _run_examples_with_metadata(self, rows, **kwargs):
                dispatched.extend(dict(row) for row in rows)

                async def done(row, position):
                    result = result_for(row, position)
                    if result == "success":
                        ((_, result),) = await scored([row])
                    return rollout_collection_module._CompletedRollout(
                        row=row, result=dict(result), rollout_latency_ms=None
                    )

                return [done(row, position) for position, row in enumerate(rows)]

            async def _call_aggregate_metrics(self, results, rows, output_fpath):
                return out_dir / "aggregate.json"

        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(task_ids), None),
        )
        config = rollout_collection_module.RolloutCollectionConfig(
            input_jsonl_fpath=str(out_dir / "input.jsonl"),
            output_jsonl_fpath=str(out_dir / "rollouts.jsonl"),
            resume_from_cache=resume,
            route_failures_to_sidecar=True,
            require_complete=True,
        )
        stages = [
            {"num_tasks": 10, "partial_completion": {"min_success_fraction": 0.9, **self.POLICY}},
            {
                "num_tasks": 20,
                "num_models": 2,
                "partial_completion": {"min_success_fraction": final_min_success_fraction, **self.POLICY},
            },
        ]
        global_config = {
            "multistage": {"enabled": True, "stages": stages, "seed": 0, "reuse_cached_deliverables": False},
            "gdpval": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }
        await run_e2e_multistage(config, global_config)
        return dispatched

    @staticmethod
    def _rows(path: Path) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    async def test_stages_accepted_partial_pass_the_completion_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # One retryable failure per stage: 9/10 meets 90% and 19/20 meets 95%, so both stages are accepted.
        await self._run(
            tmp_path,
            monkeypatch,
            lambda row, position: {NG_FAILURE_CLASS_KEY: "agent_timeout"} if position == 0 else "success",
        )

        plans, outcomes, _ = read_journal(journal_path_for(tmp_path / "rollouts.jsonl"))
        assert {index: outcome["status"] for index, outcome in outcomes.items()} == {
            0: "partial_complete",
            1: "partial_complete",
        }
        assert [len(outcomes[index]["omitted_keys"]) for index in (0, 1)] == [1, 1]
        rows = self._rows(tmp_path / "rollouts.jsonl")
        assert [sum(row["stage_index"] == index for row in rows) for index in (0, 1)] == [9, 19]
        # The planned inputs mark exactly the rows each accepted stage omitted, so recovery never plans them again.
        from nemo_gym.rollouts import materialized_path_for

        inputs = self._rows(materialized_path_for(tmp_path / "rollouts.jsonl"))
        marked = {
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row[ACCEPTED_STAGE_OMISSION_KEY]
            for row in inputs
            if row.get(ACCEPTED_STAGE_OMISSION_KEY)
        }
        # Each mark names the stage that omitted the row and its policy's tolerate_unresolved, for the gate text.
        assert marked == {
            tuple(key): {"stage_index": index, "tolerate_unresolved": True}
            for index in (0, 1)
            for key in outcomes[index]["omitted_keys"]
        }

    async def test_a_stage_left_open_with_retryable_rows_fails_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stage 0: 2 rows return and 8 are lost with their worker, so 2/10 misses 90% and stage 1 is never planned.
        with pytest.raises(RuntimeError, match="2/10 samples completed"):
            await self._run(tmp_path, monkeypatch, lambda row, position: "success" if position < 2 else self.LOST)

        assert [row["stage_index"] for row in self._rows(tmp_path / "rollouts.jsonl")] == [0, 0]
        plans, _, _ = read_journal(journal_path_for(tmp_path / "rollouts.jsonl"))
        assert set(plans) == {0}

    async def test_a_resume_finishes_only_the_open_rows_and_then_passes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(RuntimeError, match="2/10 samples completed"):
            await self._run(tmp_path, monkeypatch, lambda row, position: "success" if position < 2 else self.LOST)
        saved = {
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row
            for row in self._rows(tmp_path / "rollouts.jsonl")
        }

        dispatched = await self._run(tmp_path, monkeypatch, lambda row, position: "success", resume=True)

        resumed = [
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in dispatched if row["stage_index"] == 0
        ]
        assert len(resumed) == 8 and not set(resumed) & set(saved)
        rows = self._rows(tmp_path / "rollouts.jsonl")
        stage0 = {
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row for row in rows if row["stage_index"] == 0
        }
        assert all(stage0[key] == row for key, row in saved.items())
        assert [sum(row["stage_index"] == index for row in rows) for index in (0, 1)] == [10, 20]

    async def test_a_resume_reuses_an_accepted_partial_stage_and_owes_only_its_accepted_size(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stage 0 is accepted at 9/10 with one terminal omission; stage 1 loses 18/20 rows and stays open.
        def first_run(row, position):
            if row["stage_index"] == 0:
                return {NG_FAILURE_CLASS_KEY: "skipped", NG_TERMINAL_KEY: True} if position == 0 else "success"
            return "success" if position < 2 else self.LOST

        with pytest.raises(RuntimeError, match="11/29 samples completed"):
            await self._run(tmp_path, monkeypatch, first_run)
        _, outcomes, _ = read_journal(journal_path_for(tmp_path / "rollouts.jsonl"))
        assert outcomes[0]["status"] == "partial_complete" and 1 not in outcomes
        first_rows = self._rows(tmp_path / "rollouts.jsonl")
        assert [sum(row["stage_index"] == index for row in first_rows) for index in (0, 1)] == [9, 2]
        saved = {
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row
            for row in first_rows
            if row["stage_index"] == 0
        }

        cached_summaries: List[Dict[str, Any]] = []
        resume_complete_stage = multistage_module._resume_complete_stage

        def spy(index, *args):
            elo = resume_complete_stage(index, *args)
            cached_summaries.append(args[-2][-1])
            return elo

        monkeypatch.setattr(multistage_module, "_resume_complete_stage", spy)
        dispatched = await self._run(tmp_path, monkeypatch, lambda row, position: "success", resume=True)

        assert [sum(row["stage_index"] == index for row in dispatched) for index in (0, 1)] == [0, 18]
        assert [(s["stage_index"], s["cached"], s["partial"], s["num_successful"]) for s in cached_summaries] == [
            (0, True, True, 9)
        ]
        rows = self._rows(tmp_path / "rollouts.jsonl")
        stage0 = {
            (row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]): row for row in rows if row["stage_index"] == 0
        }
        assert stage0 == saved
        assert [sum(row["stage_index"] == index for row in rows) for index in (0, 1)] == [9, 20]

    async def test_accepted_omissions_do_not_hide_another_stages_missing_rollout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.rollouts import IncompleteEvaluationError

        # Stage 0 accepts 9/10. Stage 1 requires 20/20 and loses one worker: its gap must still count.
        def first_run(row, position):
            if position != 0:
                return "success"
            if row["stage_index"] == 0:
                return {NG_FAILURE_CLASS_KEY: "skipped", NG_TERMINAL_KEY: True}
            return self.LOST

        with pytest.raises(IncompleteEvaluationError, match="28/29 samples completed") as fresh:
            await self._run(tmp_path, monkeypatch, first_run, final_min_success_fraction=1.0)
        assert fresh.value.exit_code == 75
        _, outcomes, _ = read_journal(journal_path_for(tmp_path / "rollouts.jsonl"))
        assert outcomes[0]["status"] == "partial_complete" and 1 not in outcomes
        saved = (tmp_path / "rollouts.jsonl").read_bytes()

        retried = []

        def still_lost(row, position):
            retried.append(row)
            return self.LOST

        with pytest.raises(IncompleteEvaluationError, match="28/29 samples completed") as resumed:
            await self._run(tmp_path, monkeypatch, still_lost, resume=True, final_min_success_fraction=1.0)
        assert resumed.value.exit_code == 1  # The missing worker still produced no outcome this invocation.
        assert len(retried) == 1 and retried[0]["stage_index"] == 1
        assert (tmp_path / "rollouts.jsonl").read_bytes() == saved


class TestIntegrationWiring:
    async def test_looping_assessment_rejected_before_preprocessing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        helper = MagicMock()
        monkeypatch.setattr("nemo_gym.rollouts.RolloutCollectionHelper", helper)
        config = SimpleNamespace(assess_looping=True)

        with pytest.raises(ConfigError, match=r"\+\+assess_looping.*\+\+multistage.enabled"):
            await run_e2e_multistage(config, {"multistage": {"enabled": True}})

        helper.assert_not_called()

    async def test_multistage_forwards_one_budget_and_shared_tracker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: List[Dict[str, Any]] = []

        class FakeHelper:
            def _preprocess_rows_from_config(self, config):
                return _materialized_rows(["t0"])

            def _run_examples_with_metadata(self, rows, **kwargs):
                calls.append(kwargs)

                async def done(row):
                    reference_id = row["reference_ids"][0]
                    result = {
                        "task_id": row["task_id"],
                        "per_reference": {
                            reference_id: {
                                "wins": 1,
                                "losses": 0,
                                "ties": 0,
                                "reference_elo": REF_ELOS[reference_id],
                            }
                        },
                    }
                    return rollout_collection_module._CompletedRollout(row=row, result=result, rollout_latency_ms=None)

                return [done(row) for row in rows]

            async def _call_aggregate_metrics(self, results, rows, output_fpath):
                return tmp_path / "aggregate.json"

        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(["t0"]), None),
        )
        config = SimpleNamespace(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            num_samples_in_parallel=2,
            dispatch_budget_s=120.0,
            drain_margin_s=15.0,
            dispatch_longest_first=True,
            resume_from_cache=False,
            route_failures_to_sidecar=True,
            check_completion=lambda **kwargs: None,
        )
        global_config = {
            # Both stages dispatch: reuse would judge stage 2 from the cache instead.
            "multistage": {"enabled": True, "stages": ["1", "1"], "seed": 0, "reuse_cached_deliverables": False},
            "gdpval": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }

        await run_e2e_multistage(config, global_config)

        assert len(calls) == 2
        assert calls[0]["latency_tracker"] is calls[1]["latency_tracker"]
        assert 0 <= calls[1]["dispatch_budget_s"] <= calls[0]["dispatch_budget_s"] <= 120.0
        assert [call["drain_margin_s"] for call in calls] == [15.0, 15.0]
        # The multistage driver bypasses run_from_config, so the failure-routing
        # knob must reach the dispatcher explicitly or it silently reverts to raise.
        assert [call["route_failures_to_sidecar"] for call in calls] == [True, True]
        persisted = [json.loads(line) for line in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
        assert {row["expected_final_stage_index"] for row in persisted} == {1}
        assert {row["expected_stage_row_count"] for row in persisted} == {1}

    async def test_multistage_fails_when_aggregate_metrics_service_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A completed run must not report success when /aggregate_metrics returns HTTP 500."""
        original_error = ClientResponseError(
            request_info=SimpleNamespace(method="POST", url="http://env/aggregate_metrics", real_url="http://env"),
            history=(),
            status=500,
            message="boom",
        )

        class AggregationFailsHelper(rollout_collection_module.RolloutCollectionHelper):
            """Real _call_aggregate_metrics, with rollout collection stubbed out."""

            def _preprocess_rows_from_config(self, config):
                return _materialized_rows(["t0"])

            def _run_examples_with_metadata(self, rows, **kwargs):
                async def done(row):
                    reference_id = row["reference_ids"][0]
                    result = {
                        "task_id": row["task_id"],
                        "per_reference": {
                            reference_id: {
                                "wins": 1,
                                "losses": 0,
                                "ties": 0,
                                "reference_elo": REF_ELOS[reference_id],
                            }
                        },
                    }
                    return rollout_collection_module._CompletedRollout(row=row, result=result, rollout_latency_ms=None)

                return [done(row) for row in rows]

        server_client = MagicMock()
        server_client.post = AsyncMock(side_effect=original_error)
        server_client.global_config_dict = OmegaConf.create(
            {
                "gdpval_stirrup_agent": {"responses_api_agents": {"impl": {}}},
                "gdpval_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "gdpval_stirrup_agent"}}}
                },
            }
        )
        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", AggregationFailsHelper)
        monkeypatch.setattr(
            rollout_collection_module, "setup_server_client_utils", lambda *args, **kwargs: server_client
        )
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(["t0"]), None),
        )
        config = SimpleNamespace(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            num_samples_in_parallel=2,
            dispatch_budget_s=120.0,
            drain_margin_s=15.0,
            dispatch_longest_first=True,
            resume_from_cache=False,
            route_failures_to_sidecar=True,
            check_completion=lambda **kwargs: None,
        )
        global_config = {
            # Both stages dispatch: reuse would judge stage 2 from the cache instead.
            "multistage": {"enabled": True, "stages": ["1", "1"], "seed": 0, "reuse_cached_deliverables": False},
            "gdpval": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }

        with pytest.raises(ClientResponseError) as exc_info:
            await run_e2e_multistage(config, global_config)

        assert exc_info.value is original_error
        written = json.loads((tmp_path / "rollouts_aggregate_metrics.json").read_text())
        assert written[0]["aggregation_error"]["http_status"] == 500


class _Walltime(BaseException):
    """Stands in for the SIGTERM a batch job gets at its time limit."""


class TestIncrementalStageRows:
    """A job killed mid-batch keeps the rows that returned before the kill."""

    TASK_IDS = [f"t{i}" for i in range(10)]

    async def _run(
        self,
        out_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        outcome,
        *,
        retry_inprocess: bool = False,
    ) -> List[Dict[str, Any]]:
        """Run ``run_e2e_multistage`` on stages ``[3, 5:2]``; ``outcome(row, position)`` answers each row."""
        dispatched: List[Dict[str, Any]] = []
        task_ids = self.TASK_IDS

        class FakeHelper:
            def _preprocess_rows_from_config(self, config):
                return _materialized_rows(task_ids)

            def _run_examples_with_metadata(self, rows, **kwargs):
                dispatched.extend(dict(row) for row in rows)
                # The production completion-order iterator, so finished siblings queue behind a failure.
                return rollout_collection_module._EagerCompletionIterator(
                    iter([outcome(row, position) for position, row in enumerate(rows)]), total=len(rows)
                )

            async def _call_aggregate_metrics(self, results, rows, output_fpath):
                return out_dir / "aggregate.json"

        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(task_ids), None),
        )
        config = SimpleNamespace(
            input_jsonl_fpath=str(out_dir / "input.jsonl"),
            output_jsonl_fpath=str(out_dir / "rollouts.jsonl"),
            num_samples_in_parallel=None,
            dispatch_budget_s=None,
            drain_margin_s=None,
            dispatch_longest_first=False,
            resume_from_cache=True,
            route_failures_to_sidecar=True,
            check_completion=lambda **kwargs: None,
        )
        global_config = {
            "multistage": {
                "enabled": True,
                "stages": ["3", "5:2"],
                "seed": 0,
                # Every stage-2 row goes through dispatch, none through /verify.
                "reuse_cached_deliverables": False,
                "retry_inprocess": retry_inprocess,
            },
            "gdpval": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }
        await run_e2e_multistage(config, global_config)
        return dispatched

    @staticmethod
    def _answer(result_for):
        """Build an ``outcome`` callable from ``result_for(row, position) -> result``; ``None`` kills the job."""
        scored = _fake_run_rollouts_factory()

        def outcome(row: Dict[str, Any], position: int):
            async def done():
                result = result_for(row, position)
                if result is None:
                    raise _Walltime()
                if result == "success":
                    ((_, result),) = await scored([row])
                return rollout_collection_module._CompletedRollout(row=row, result=result, rollout_latency_ms=None)

            return done()

        return outcome

    @staticmethod
    def _rows(path: Path) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    async def test_rows_returned_before_a_timeout_survive_the_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Uninterrupted reference run. Each row is saved once, not once per row and again per batch.
        reference_dir = tmp_path / "reference"
        reference_dir.mkdir()
        routed: List[Tuple[Any, Any, Any]] = []
        real_route = multistage_module.route_stage_rows

        def counting_route(output_fpath, rows):
            routed.extend((row["stage_index"], row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in rows)
            real_route(output_fpath, rows)

        monkeypatch.setattr(multistage_module, "route_stage_rows", counting_route)
        await self._run(reference_dir, monkeypatch, self._answer(lambda row, position: "success"))
        monkeypatch.setattr(multistage_module, "route_stage_rows", real_route)
        assert len(routed) == 8 and len(set(routed)) == 8

        # Every stage-2 row but the last returns, then the job reaches its time limit.
        def kill_last_stage2_row(row: Dict[str, Any], position: int):
            return None if row["stage_index"] == 1 and position == 4 else "success"

        with pytest.raises(_Walltime):
            await self._run(tmp_path, monkeypatch, self._answer(kill_last_stage2_row))

        stage2 = [row for row in self._rows(tmp_path / "rollouts.jsonl") if row["stage_index"] == 1]
        assert len(stage2) == 4
        assert {(row["expected_final_stage_index"], row["expected_stage_row_count"]) for row in stage2} == {(1, 5)}

        dispatched = await self._run(tmp_path, monkeypatch, self._answer(lambda row, position: "success"))

        assert [row["stage_index"] for row in dispatched] == [1]

        def identity(rows: List[Dict[str, Any]]):
            return sorted((row["stage_index"], row[TASK_INDEX_KEY_NAME], tuple(row["per_reference"])) for row in rows)

        assert identity(self._rows(tmp_path / "rollouts.jsonl")) == identity(
            self._rows(reference_dir / "rollouts.jsonl")
        )

    async def test_a_line_cut_short_by_the_kill_does_not_block_the_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def kill_last_stage2_row(row: Dict[str, Any], position: int):
            return None if row["stage_index"] == 1 and position == 4 else "success"

        with pytest.raises(_Walltime):
            await self._run(tmp_path, monkeypatch, self._answer(kill_last_stage2_row))
        out = tmp_path / "rollouts.jsonl"
        for path in (out, failures_path_for(out), journal_path_for(out)):
            with path.open("ab") as handle:
                handle.write(b'{"stage_index": 1, "task_ind')

        dispatched = await self._run(tmp_path, monkeypatch, self._answer(lambda row, position: "success"))

        assert [row["stage_index"] for row in dispatched] == [1]
        assert sum(row["stage_index"] == 1 for row in self._rows(out)) == 5

    async def test_finished_siblings_of_a_raising_rollout_are_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The first stage-2 rollout raises at once; its 4 siblings finish in the same loop step and queue behind it.
        async def outcome_for(row: Dict[str, Any], position: int):
            if row["stage_index"] == 1 and position == 0:
                raise RuntimeError("/run crashed")
            return await self._answer(lambda row, position: "success")(row, position)

        with pytest.raises(RuntimeError, match="/run crashed"):
            await self._run(tmp_path, monkeypatch, outcome_for)

        stage2 = [row for row in self._rows(tmp_path / "rollouts.jsonl") if row["stage_index"] == 1]
        assert len(stage2) == 4

        dispatched = await self._run(tmp_path, monkeypatch, self._answer(lambda row, position: "success"))

        assert [row["stage_index"] for row in dispatched] == [1]

    async def test_an_in_process_retry_keeps_its_returned_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        retryable = {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}
        drained = {**retryable, NG_NO_PERSIST_KEY: True, NG_DISPATCH_DRAINED_KEY: True}

        # Stage 2: the last 3 rows fail retryably. In the retry, the first
        # recovers, the second is drained, and the job is killed on the third.
        def result_for(row: Dict[str, Any], position: int):
            if row["stage_index"] == 0:
                return "success"
            if not row.get(ATTEMPT_INDEX_KEY_NAME):
                return dict(retryable) if position >= 2 else "success"
            return ["success", dict(drained), None][position]

        with pytest.raises(_Walltime):
            await self._run(tmp_path, monkeypatch, self._answer(result_for), retry_inprocess=True)

        out = tmp_path / "rollouts.jsonl"
        assert sum(row["stage_index"] == 1 for row in self._rows(out)) == 3
        assert sum(row["stage_index"] == 1 for row in self._rows(failures_path_for(out))) == 3
        # The drained retry row journals no no-persist tombstone.
        dispositions = load_latest_attempt_dispositions(journal_path_for(out)).get(1, {})
        assert not any(disposition[NG_NO_PERSIST_KEY] for disposition in dispositions.values())

        dispatched = await self._run(
            tmp_path, monkeypatch, self._answer(lambda row, position: "success"), retry_inprocess=True
        )

        assert [(row["stage_index"], row.get(ATTEMPT_INDEX_KEY_NAME)) for row in dispatched] == [(1, 1), (1, 1)]
        assert sum(row["stage_index"] == 1 for row in self._rows(out)) == 5


_ROUTING_CONFIG = {
    "gdpval_stirrup_agent": {"responses_api_agents": {"stirrup_agent": {}}},
    "gdpval_environment_server": {
        "environment_servers": {
            "single_agent_turn_legacy": {
                "agent_server": {"type": "responses_api_agents", "name": "gdpval_stirrup_agent"},
                "resources_server": {"type": "resources_servers", "name": "gdpval_resources_server"},
            }
        }
    },
}


def _capture_exchange(call_id: str) -> Dict[str, Any]:
    return {
        "model_call_id": call_id,
        "dialect": "responses",
        "model_ref": {"type": "responses_api_models", "name": "policy"},
        "started_at": 100.0,
        "completed_at": 100.01,
        "latency_ms": 1.0,
        "status_code": 200,
        "error_category": None,
        "request": {"input": "hi"},
        "response": {"model": "m", "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}},
    }


class TestCachedDeliverableReuse:
    """A later stage judges the deliverable an earlier stage produced, without running the policy again."""

    def _per_reference(self, row: Mapping[str, Any]) -> Dict[str, Any]:
        reference_id = row["reference_ids"][0]
        return {
            "task_id": row["task_id"],
            "per_reference": {
                reference_id: {"wins": 1, "losses": 0, "ties": 0, "reference_elo": REF_ELOS[reference_id]}
            },
        }

    async def _run_two_stages(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        cached: bool,
        first_failure_stage: Optional[str] = None,
        first_failure_fields: Optional[Dict[str, Any]] = None,
        failed_cached_verifies: int = 0,
        task_ids: Sequence[str] = ("t0",),
        repeats: int = 1,
        stages: Sequence[str] = ("1", "1"),
        retry_inprocess: bool = True,
        resume_from_cache: bool = False,
        capture_dir: Optional[Path] = None,
        deliverable_dir: Optional[Path] = None,
        model_call_payloads: Optional[str] = None,
    ):
        self.inputs_at_dispatch: List[List[int]] = []
        self.judged_deliverables: List[bytes] = []
        dispatched: List[Dict[str, Any]] = []
        verified: List[Dict[str, Any]] = []
        self.verified_calls = verified
        test = self

        async def verify_endpoint(request: web.Request) -> web.Response:
            body = await request.json()
            if not cached:
                return web.Response(status=404)
            if len(verified) <= failed_cached_verifies:
                return web.Response(status=500, text="judge timed out")
            if deliverable_dir is not None:
                # The resources server judges what is on disk, not what the orchestrator sends.
                test.judged_deliverables.append((deliverable_dir / body["task_id"] / "answer.txt").read_bytes())
            return web.json_response(test._per_reference(body))

        class FakeHelper(rollout_collection_module.RolloutCollectionHelper):
            def _preprocess_rows_from_config(self, config):
                # Dataset rows name the instance that declared them; dispatch resolves their agent.
                return [
                    {
                        **{k: v for k, v in row.items() if k != AGENT_REF_KEY_NAME},
                        TASK_SOURCE_KEY_NAME: "gdpval_stirrup_agent",
                    }
                    for row in _materialized_rows(list(task_ids), repeats)
                ]

            def _run_examples_with_metadata(self, rows, **kwargs):
                self.resolve_task_sources(rows, OmegaConf.create(_ROUTING_CONFIG))
                dispatched.extend(rows)
                inputs = (tmp_path / "rollouts_materialized_inputs.jsonl").read_text().splitlines()
                test.inputs_at_dispatch.append([json.loads(line)["stage_index"] for line in inputs])

                async def done(row):
                    if deliverable_dir is not None:
                        # A policy run writes the answer the judge reads; every run writes a different one.
                        answer = deliverable_dir / row["task_id"] / "answer.txt"
                        answer.parent.mkdir(parents=True, exist_ok=True)
                        answer.write_text(f"answer {uuid.uuid4().hex}")
                    result = test._per_reference(row)
                    if first_failure_stage is not None and len(dispatched) == 1:
                        result = {
                            NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS,
                            "_ng_failure_stage": first_failure_stage,
                        }
                    if first_failure_fields is not None and len(dispatched) == 1:
                        result = dict(first_failure_fields)
                    if capture_dir is not None:
                        CaptureStore(capture_dir).record(
                            maybe_rollout_id_from_run_body(row), _capture_exchange("dispatched")
                        )
                    return rollout_collection_module._CompletedRollout(
                        row=row,
                        result=result,
                        rollout_latency_ms=None,
                        environment_server="gdpval_environment_server",
                        environment_server_type="single_agent_turn_legacy",
                    )

                return [done(row) for row in rows]

            def setup_server_client(self):
                async def post(*, server_name, url_path, json):
                    verified.append({"server_name": server_name, "url_path": url_path, "json": json})
                    async with ClientSession() as session:
                        return await session.post(server.make_url(url_path), json=json)

                return SimpleNamespace(post=post, global_config_dict=OmegaConf.create(_ROUTING_CONFIG))

            async def _call_aggregate_metrics(self, results, rows, output_fpath):
                return tmp_path / "aggregate.json"

        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(list(task_ids)), None),
        )
        config = SimpleNamespace(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            num_samples_in_parallel=2,
            dispatch_budget_s=None,
            drain_margin_s=None,
            dispatch_longest_first=False,
            resume_from_cache=resume_from_cache,
            route_failures_to_sidecar=False,
            check_completion=lambda **kwargs: None,
        )
        global_config = {
            "multistage": {"enabled": True, "stages": list(stages), "seed": 0, "retry_inprocess": retry_inprocess},
            "gdpval_resources_server": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }
        if capture_dir is not None:
            global_config.update(observability_enabled=True, model_call_capture_dir=str(capture_dir))
        if model_call_payloads is not None:
            global_config["model_call_payloads"] = model_call_payloads
        verify_app = web.Application()
        verify_app.router.add_post("/verify", verify_endpoint)
        async with TestServer(verify_app) as server:
            await run_e2e_multistage(config, global_config)
        persisted = [json.loads(line) for line in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
        return dispatched, verified, persisted

    async def test_a_later_stage_judges_the_cached_deliverable_through_verify(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatched, verified, persisted = await self._run_two_stages(tmp_path, monkeypatch, cached=True)

        assert [row["stage_index"] for row in dispatched] == [0]
        (call,) = verified
        assert (call["server_name"], call["url_path"]) == ("gdpval_resources_server", "/verify")
        assert call["json"]["reuse_cached_deliverable"] is True
        assert call["json"]["stage_index"] == 1
        assert "deliverables_dir" not in call["json"]
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]
        # Dispatched and reused results name the environment server that ran them, as run_from_config's do.
        assert {
            (row[NG_ENVIRONMENT_SERVER_KEY], row[NG_RESULT_TYPE_KEY], row[TASK_SOURCE_KEY_NAME]) for row in persisted
        } == {("gdpval_environment_server", "single_agent_turn_legacy", "gdpval_stirrup_agent")}
        inputs = [
            json.loads(line) for line in (tmp_path / "rollouts_materialized_inputs.jsonl").read_text().splitlines()
        ]
        assert [(row["stage_index"], row[TASK_INDEX_KEY_NAME]) for row in inputs] == [(0, 0), (1, 1)]

    @pytest.mark.parametrize("failed_cached_verifies", [0, 1])
    async def test_each_judged_and_retried_row_is_saved_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_cached_verifies: int
    ) -> None:
        # The final write_rollouts dedupes, so count the incremental saves themselves.
        routed: List[Tuple[Any, Any, Any, Any]] = []
        real_route = multistage_module.route_stage_rows

        def counting_route(output_fpath, rows):
            routed.extend(
                (
                    row["stage_index"],
                    row[TASK_INDEX_KEY_NAME],
                    row.get(ATTEMPT_INDEX_KEY_NAME),
                    row.get(NG_FAILURE_CLASS_KEY),
                )
                for row in rows
            )
            real_route(output_fpath, rows)

        monkeypatch.setattr(multistage_module, "route_stage_rows", counting_route)
        await self._run_two_stages(tmp_path, monkeypatch, cached=True, failed_cached_verifies=failed_cached_verifies)

        assert len(routed) == len(set(routed))
        assert [entry[:2] for entry in routed if entry[3] is None] == [(0, 0), (1, 1)]
        assert sum(entry[0] == 1 and entry[3] is not None for entry in routed) == failed_cached_verifies

    @pytest.mark.parametrize(
        ("failure_stage", "dispatched_stages", "verified_stages"),
        [("verification", [0], [0, 1]), ("seed", [0, 0], [1]), ("agent", [0], [])],
    )
    async def test_only_a_verification_failure_retries_through_verify(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure_stage: str,
        dispatched_stages: List[int],
        verified_stages: List[int],
    ) -> None:
        dispatched, verified, _ = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, first_failure_stage=failure_stage
        )

        assert [row["stage_index"] for row in dispatched] == dispatched_stages
        assert [call["json"]["stage_index"] for call in verified] == verified_stages
        assert not any(row.get("reuse_cached_deliverable") for row in dispatched)

    async def test_a_failed_cached_verification_is_retried_instead_of_ending_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatched, verified, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, failed_cached_verifies=1
        )

        assert [row["stage_index"] for row in dispatched] == [0]
        assert [call["json"]["stage_index"] for call in verified] == [1, 1]
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]
        (failure,) = [
            json.loads(line) for line in failures_path_for(tmp_path / "rollouts.jsonl").read_text().splitlines()
        ]
        assert (failure[NG_FAILURE_CLASS_KEY], failure["_ng_failure_stage"]) == (
            ENVIRONMENT_SERVER_FAILURE_CLASS,
            "verification",
        )
        assert failure["reuse_cached_deliverable"] is True
        assert (failure[NG_ENVIRONMENT_SERVER_KEY], failure[NG_RESULT_TYPE_KEY]) == (
            "gdpval_environment_server",
            "single_agent_turn_legacy",
        )

    async def test_model_calls_are_joined_to_dispatched_and_reused_rows_by_capture_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        capture_dir = tmp_path / "capture"
        # An earlier session wrote the calls of the reused stage-1 row, whose task index is offset by the stride.
        reused_key = {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0}
        CaptureStore(capture_dir).record(maybe_rollout_id_from_run_body(reused_key), _capture_exchange("seeded"))
        import threading

        loop_thread = threading.get_ident()
        merge = multistage_module.merge_model_call_capture_into_record
        merged_on_loop = []

        def observed_merge(*args, **kwargs):
            merged_on_loop.append(threading.get_ident() == loop_thread)
            return merge(*args, **kwargs)

        monkeypatch.setattr(multistage_module, "merge_model_call_capture_into_record", observed_merge)

        _, _, persisted = await self._run_two_stages(tmp_path, monkeypatch, cached=True, capture_dir=capture_dir)

        calls_by_stage = {
            row["stage_index"]: [call["model_call_id"] for call in row["ng_model_call_capture"]["calls"]]
            for row in persisted
        }
        assert calls_by_stage == {0: ["dispatched"], 1: ["seeded"]}
        # The merge waits on the claims file's lock, so it runs off the event loop.
        assert merged_on_loop == [False, False]

    @pytest.mark.parametrize("model_call_payloads", ["reference", "none"])
    async def test_the_configured_model_call_payloads_reach_the_merge(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_call_payloads: str
    ) -> None:
        """`model_call_payloads` decides what a multistage row keeps of each request, as it does in collection."""
        capture_dir = tmp_path / "capture"
        reused_key = {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0}
        CaptureStore(capture_dir).record(maybe_rollout_id_from_run_body(reused_key), _capture_exchange("seeded"))
        merge = multistage_module.merge_model_call_capture_into_record
        modes = []

        def observed_merge(*args, **kwargs):
            modes.append(kwargs.get("model_call_payloads"))
            return merge(*args, **kwargs)

        monkeypatch.setattr(multistage_module, "merge_model_call_capture_into_record", observed_merge)

        _, _, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, capture_dir=capture_dir, model_call_payloads=model_call_payloads
        )

        assert modes == [model_call_payloads, model_call_payloads]
        calls = [call for row in persisted for call in row["ng_model_call_capture"]["calls"]]
        assert calls and all(call.get("request") is None for call in calls)
        # `none` keeps no request either, but names each call's capture line, as `reference` does.
        assert all(("payload_ref" in call) == (model_call_payloads in ("reference", "none")) for call in calls)

    @pytest.mark.parametrize("held", [0, 1], ids=["dispatched", "reused"])
    async def test_a_cancel_while_calls_are_joined_still_saves_the_finished_rollout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: int
    ) -> None:
        import asyncio
        import threading

        merge = multistage_module.merge_model_call_capture_into_record
        entered, gate = threading.Event(), threading.Event()
        merges = []

        def held_merge(*args, **kwargs):
            merges.append(None)
            if len(merges) == held + 1:
                entered.set()
                gate.wait(5)
            return merge(*args, **kwargs)

        monkeypatch.setattr(multistage_module, "merge_model_call_capture_into_record", held_merge)
        run = asyncio.ensure_future(
            self._run_two_stages(tmp_path, monkeypatch, cached=True, capture_dir=tmp_path / "capture")
        )
        assert await asyncio.to_thread(entered.wait, 5)
        run.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await run

        output = tmp_path / "rollouts.jsonl"
        saved = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
        # The rollout whose calls were being joined is saved before the cancel goes on, so a resume skips it.
        assert sorted(row["stage_index"] for row in saved) == list(range(held + 1))

    async def test_a_reused_row_without_a_capture_has_no_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, capture_dir=tmp_path / "capture"
        )

        (reused,) = [row for row in persisted if row["stage_index"] == 1]
        assert reused["ng_model_call_capture"]["calls"] == []

    async def test_rows_across_tasks_repeats_and_stages_never_share_a_rollout_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatched, verified, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, task_ids=("t0", "t1", "t2"), repeats=2, stages=("3", "3", "3")
        )

        assert sorted({row["stage_index"] for row in dispatched}) == [0]
        assert sorted({call["json"]["stage_index"] for call in verified}) == [1, 2]
        keys = [(row[TASK_INDEX_KEY_NAME], row[ROLLOUT_INDEX_KEY_NAME]) for row in persisted]
        assert len(persisted) == 18
        assert len(set(keys)) == 18

    async def test_a_resumed_run_judges_a_failed_verification_through_verify_without_dispatching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first_dispatched, _, _ = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, first_failure_stage="verification", retry_inprocess=False
        )

        dispatched, verified, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, retry_inprocess=False, resume_from_cache=True
        )

        assert [row["stage_index"] for row in first_dispatched] == [0]
        assert dispatched == []
        assert [call["json"]["stage_index"] for call in verified] == [0, 1]
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]

    @pytest.mark.parametrize("sidecar_flag", [True, False])
    async def test_a_resume_judges_a_failed_judge_again_without_dispatching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sidecar_flag: bool
    ) -> None:
        # A judge's failsafe reply carries the class alone: no verification stage and no reuse marker.
        deliverable_dir = tmp_path / "deliverables"
        first_dispatched, _, _ = await self._run_two_stages(
            tmp_path,
            monkeypatch,
            cached=True,
            first_failure_fields={NG_FAILURE_CLASS_KEY: "judge_failed", NG_TERMINAL_KEY: False},
            retry_inprocess=False,
            deliverable_dir=deliverable_dir,
        )
        saved_answer = (deliverable_dir / "t0" / "answer.txt").read_bytes()
        failures = failures_path_for(tmp_path / "rollouts.jsonl")
        rows = [json.loads(line) for line in failures.read_text().splitlines()]
        assert [row[NG_FAILURE_CLASS_KEY] for row in rows] == ["judge_failed"]
        if not sidecar_flag:
            # A sidecar written before the outcome was flagged: the resume must recognize the class itself.
            failures.write_text("".join(json.dumps({**row, "reuse_cached_deliverable": None}) + "\n" for row in rows))

        dispatched, verified, persisted = await self._run_two_stages(
            tmp_path,
            monkeypatch,
            cached=True,
            retry_inprocess=False,
            resume_from_cache=True,
            deliverable_dir=deliverable_dir,
        )

        assert [row["stage_index"] for row in first_dispatched] == [0]
        assert dispatched == [], "the answer being judged is never regenerated"
        assert [call["json"]["stage_index"] for call in verified] == [0, 1]
        assert verified[0]["json"]["reuse_cached_deliverable"] is True
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]
        # The judge reads the saved answer, untouched, under the reference assignment the first run made.
        assert (deliverable_dir / "t0" / "answer.txt").read_bytes() == saved_answer
        assert self.judged_deliverables == [saved_answer, saved_answer]
        assert verified[0]["json"]["reference_ids"] == first_dispatched[0]["reference_ids"]

    def test_a_terminal_or_other_failure_class_does_not_mark_a_row_for_cached_judging(self, tmp_path: Path) -> None:
        out = tmp_path / "rollouts.jsonl"
        out.write_bytes(b"")
        base = {"stage_index": 0, TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0}
        failures_path_for(out).write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in (
                    {**base, TASK_INDEX_KEY_NAME: 1, NG_FAILURE_CLASS_KEY: "judge_failed", NG_TERMINAL_KEY: True},
                    {**base, TASK_INDEX_KEY_NAME: 2, NG_FAILURE_CLASS_KEY: AGENT_TIMEOUT},
                    {**base, TASK_INDEX_KEY_NAME: 3, NG_FAILURE_CLASS_KEY: "judge_failed"},
                )
            )
        )

        assert load_reuse_cached_keys(out) == {0: {(3, 0)}}

    @pytest.mark.parametrize("sidecar_flag", [True, False])
    @pytest.mark.parametrize("failure_class", ["reference_missing", "reference_unrendered", "transport_ineligible"])
    async def test_a_resume_judges_a_repairable_terminal_failure_again_without_dispatching(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_class: str, sidecar_flag: bool
    ) -> None:
        from resources_servers.gdpval.app import _gdpval_failure

        with pytest.raises(RuntimeError, match="rejected on coverage"):
            await self._run_two_stages(
                tmp_path,
                monkeypatch,
                cached=True,
                first_failure_fields=_gdpval_failure(failure_class, terminal=True),
                retry_inprocess=False,
            )

        if not sidecar_flag:
            # As in a failures file from a version that did not flag reference_unrendered.
            failures = failures_path_for(tmp_path / "rollouts.jsonl")
            rows = [json.loads(line) for line in failures.read_text().splitlines()]
            failures.write_text("".join(json.dumps({**row, "reuse_cached_deliverable": None}) + "\n" for row in rows))

        dispatched, verified, persisted = await self._run_two_stages(
            tmp_path, monkeypatch, cached=True, retry_inprocess=False, resume_from_cache=True
        )

        assert dispatched == [], "the policy does not run again"
        assert [call["json"]["stage_index"] for call in verified] == [0, 1]
        assert all(call["json"]["reuse_cached_deliverable"] for call in verified[:1])
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]

    @pytest.mark.parametrize("failure_class", ["eval_missing", "missing_rubric"])
    async def test_a_resume_leaves_other_terminal_failures_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_class: str
    ) -> None:
        from resources_servers.gdpval.app import _gdpval_failure

        with pytest.raises(RuntimeError, match="rejected on coverage"):
            await self._run_two_stages(
                tmp_path,
                monkeypatch,
                cached=True,
                first_failure_fields=_gdpval_failure(failure_class, terminal=True),
                retry_inprocess=False,
            )

        with pytest.raises(RuntimeError, match="rejected on coverage"):
            await self._run_two_stages(
                tmp_path, monkeypatch, cached=True, retry_inprocess=False, resume_from_cache=True
            )

        assert self.verified_calls == [], "a closed failure is not judged again"

    async def test_without_a_cached_deliverable_the_policy_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dispatched, verified, persisted = await self._run_two_stages(tmp_path, monkeypatch, cached=False)

        assert [row["stage_index"] for row in dispatched] == [0, 1]
        assert [call["json"]["stage_index"] for call in verified] == [1]
        assert sorted(row["stage_index"] for row in persisted) == [0, 1]
        # Each stage's rows are in the materialized inputs before the stage is dispatched.
        assert self.inputs_at_dispatch == [[0], [0, 1]]

    @pytest.mark.parametrize("producer_schema", ["1.0", "2.0"])
    @pytest.mark.parametrize("requested_schema", [None, "1.0", "2.0"])
    async def test_agent_observations_are_joined_into_a_trajectory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, producer_schema: str, requested_schema: str | None
    ) -> None:
        test = self

        class FakeHelper:
            def _preprocess_rows_from_config(self, config):
                return _materialized_rows(["t0"])

            def _run_examples_with_metadata(self, rows, **kwargs):
                async def done(row):
                    result = {
                        **test._per_reference(row),
                        "ng_agent_observations": {"source": "stirrup", "schema_version": producer_schema},
                    }
                    CaptureStore(tmp_path / "capture").record(
                        maybe_rollout_id_from_run_body(row), _capture_exchange("dispatched")
                    )
                    return rollout_collection_module._CompletedRollout(row=row, result=result, rollout_latency_ms=1.0)

                return [done(row) for row in rows]

            async def _call_aggregate_metrics(self, results, rows, output_fpath):
                return tmp_path / "aggregate.json"

        monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
        monkeypatch.setattr(
            "resources_servers.gdpval.multistage_orchestrator.ensure_distribution",
            lambda *args, **kwargs: (_distribution(["t0"]), None),
        )
        config = SimpleNamespace(
            input_jsonl_fpath=str(tmp_path / "input.jsonl"),
            output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
            num_samples_in_parallel=1,
            dispatch_budget_s=None,
            drain_margin_s=None,
            dispatch_longest_first=False,
            resume_from_cache=False,
            route_failures_to_sidecar=True,
            check_completion=lambda **kwargs: None,
        )
        global_config = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path / "capture"),
            "multistage": {"enabled": True, "stages": ["1"], "seed": 0},
            "gdpval_resources_server": {
                "resources_servers": {
                    "gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}
                }
            },
        }

        if requested_schema is not None:
            global_config["model_call_capture"] = {"trajectory_schema_version": requested_schema}

        # A capture left by an earlier run under the same rollout id must not be merged.
        stale_capture = CaptureStore(tmp_path / "capture")
        stale_capture.record(maybe_rollout_id_from_run_body(_materialized_rows(["t0"])[0]), {"stale": True})

        await run_e2e_multistage(config, global_config)

        (row,) = [json.loads(line) for line in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
        assert row["ng_trajectory"]["schema_version"] == (requested_schema or "1.0")
        assert row["ng_trajectory"]["task_id"] == "t0"
        assert [call["model_call_id"] for call in row["ng_model_call_capture"]["calls"]] == ["dispatched"]

    def test_a_row_is_verified_by_the_resources_server_its_environment_server_binds(self) -> None:
        row = {AGENT_REF_KEY_NAME: {"name": "gdpval_stirrup_agent"}}

        assert resources_server_for_row(row, OmegaConf.create(_ROUTING_CONFIG)) == "gdpval_resources_server"


class TestReferenceMissingCoverage:
    """How a ``reference_missing`` row is counted by a partial-completion policy.

    The row is terminal: retrying cannot make the reference appear, so it is resolved from the first launch
    and an ordinary omission governed by the coverage floors. It never holds the stage open. A resume judges
    its saved answer again, in case the reference set was repaired. The outcome-level tests below pass
    ``unresolved_keys=set()``.
    ``transport_assignment_repair.reference_availability_only`` avoids it by moving tasks off references
    without a completed deliverable.
    """

    @staticmethod
    def _rows(n: int, ref: str):
        return [{TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reference_ids": [ref]} for i in range(n)]

    def _outcome(self, *, judged: int, planned: int, ref: str = "r1"):
        from resources_servers.gdpval.multistage_elo import PartialStagePolicy
        from resources_servers.gdpval.multistage_orchestrator import _partial_stage_outcome

        stage_rows = self._rows(planned, ref)
        successful = []
        for i in range(judged):
            row = dict(stage_rows[i])
            row["per_reference"] = {ref: {"wins": 4, "losses": 0, "ties": 0}}
            successful.append(row)
        policy = PartialStagePolicy(
            min_success_fraction=0.9,
            min_per_reference_success_fraction=0.5,
            min_successful_rows_per_reference=1,
        )
        return _partial_stage_outcome(policy, stage_rows, successful, [], set(), [ref], 1200.0, 1)

    def test_resolved_omission_is_accepted(self) -> None:
        # 19 of 20 judged: the missing one is the reference_missing row. It is
        # NOT in successful_rows and NOT in unresolved_keys (at the max attempt).
        outcome = self._outcome(judged=19, planned=20)
        assert outcome is not None
        assert outcome["success_fraction"] == pytest.approx(0.95)
        assert len(outcome["omitted_keys"]) == 1

    def test_still_rejected_when_coverage_floor_is_breached(self) -> None:
        # Forgiveness is bounded: 17/20 = 0.85 is below min_success_fraction 0.9.
        assert self._outcome(judged=17, planned=20) is None

    def test_evidence_less_success_row_still_hard_rejects(self) -> None:
        """The gate this change routes around is intentionally left intact: a
        row that IS in the success set while carrying no battle stays fatal."""
        from resources_servers.gdpval.multistage_elo import PartialStagePolicy
        from resources_servers.gdpval.multistage_orchestrator import _partial_stage_outcome

        ref = "r1"
        stage_rows = self._rows(20, ref)
        successful = []
        for i, row in enumerate(stage_rows):
            r = dict(row)
            r["per_reference"] = {} if i == 0 else {ref: {"wins": 4, "losses": 0, "ties": 0}}
            successful.append(r)
        policy = PartialStagePolicy(
            min_success_fraction=0.9,
            min_per_reference_success_fraction=0.5,
            min_successful_rows_per_reference=1,
        )
        assert _partial_stage_outcome(policy, stage_rows, successful, [], set(), [ref], 1200.0, 1) is None

    @pytest.mark.parametrize("tolerate_unresolved", [False, True])
    async def test_a_missing_reference_does_not_hold_the_stage_open(self, tolerate_unresolved: bool) -> None:
        task_ids = [f"t{i}" for i in range(20)]
        partial_completion = {
            "min_success_fraction": 0.9,
            "min_per_reference_success_fraction": 0.5,
            "min_successful_rows_per_reference": 1,
            "tolerate_unresolved": tolerate_unresolved,
        }
        config = parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 20, "partial_completion": partial_completion}, {"num_tasks": 20}],
                "seed": 0,
            }
        )
        dispatched: List[int] = []

        results, summaries = await run_multistage_stages(
            config,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            TestPartialStageCompletion._runner(
                {0}, failure_class="reference_missing", terminal=True, dispatched_stages=dispatched
            ),
        )

        # Terminal, so the row is an omission under the coverage floors whether or not unresolved rows are tolerated.
        assert set(dispatched) == {0, 1}
        assert summaries[0]["partial"] is True


class TestGDPValFailures:
    """GDPVal's own failures are masked and terminal: not retried in process or on resume, and an omission."""

    @pytest.mark.parametrize("failure_class", ["reference_missing", "eval_missing", "transport_ineligible"])
    async def test_a_failure_is_not_retried_and_a_strict_stage_cannot_advance_past_it(
        self, failure_class: str
    ) -> None:
        from resources_servers.gdpval.app import _gdpval_failure

        task_ids = [f"t{i}" for i in range(10)]
        config = parse_multistage_config(
            {
                "enabled": True,
                "stages": [{"num_tasks": 10}, {"num_tasks": 10, "num_models": 1}],
                "seed": 0,
                "retry_inprocess": True,
            }
        )
        dispatched: List[int] = []

        results, summaries = await run_multistage_stages(
            config,
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            TestPartialStageCompletion._runner(
                {0},
                failure_class=failure_class,
                failure_fields=_gdpval_failure(failure_class, terminal=True),
                dispatched_stages=dispatched,
            ),
        )

        assert dispatched == [0] * 10
        assert summaries[-1]["incomplete"] is True
        assert not any(row["stage_index"] == 1 for row in results)


# ---------------------------------------------------------------------------
# In-process retry gate + tolerant partial gate
# ---------------------------------------------------------------------------


class TestRetryableFailure:
    """``_is_retryable_failure`` gates both in-process retry and the partial-completion waiver."""

    def test_accepts_a_non_terminal_environment_server_failure(self) -> None:
        assert _is_retryable_failure({NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}) is True

    def test_rejects_success_drained_and_terminal_rows(self) -> None:
        assert _is_retryable_failure({}) is False
        assert _is_retryable_failure({"per_reference": {}, "reward": 1.0}) is False
        drained = {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, NG_NO_PERSIST_KEY: True}
        assert _is_retryable_failure(drained) is False
        terminal = {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, NG_TERMINAL_KEY: True}
        assert _is_retryable_failure(terminal) is False

    @pytest.mark.parametrize("failure_class", ["reference_missing", "judge_failed", "agent_request_failed"])
    def test_rejects_other_classes(self, failure_class: str) -> None:
        assert _is_retryable_failure({NG_FAILURE_CLASS_KEY: failure_class}) is False

    def test_accepts_an_agent_timeout_unless_it_is_terminal_or_drained(self) -> None:
        assert _is_retryable_failure({NG_FAILURE_CLASS_KEY: "agent_timeout"}) is True
        assert _is_retryable_failure({NG_FAILURE_CLASS_KEY: "agent_timeout", NG_TERMINAL_KEY: True}) is False
        assert _is_retryable_failure({NG_FAILURE_CLASS_KEY: "agent_timeout", NG_NO_PERSIST_KEY: True}) is False

    def test_an_agent_timeout_that_kept_the_answer_is_the_models_result(self) -> None:
        assert _is_retryable_failure(_answered_agent_timeout()) is False

    @pytest.mark.parametrize(
        ("stage", "retryable"),
        [("agent", False), ("seed", True), ("verification", True), ("admission", True), (None, True)],
    )
    def test_an_environment_server_failure_in_the_agent_stage_is_a_crash_not_a_retry(
        self, stage: Optional[str], retryable: bool
    ) -> None:
        row = {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}
        if stage is not None:
            row["_ng_failure_stage"] = stage

        assert _is_retryable_failure(row) is retryable


def _answered_agent_timeout(**identity: Any) -> Dict[str, Any]:
    """The failure verify returns for an agent wall-time stop: the agent's response is kept."""
    return {
        **identity,
        NG_FAILURE_CLASS_KEY: "agent_timeout",
        "failure_kind": "agent_timeout",
        "mask_sample": True,
        "reward": 0.0,
        "response": {
            "id": "agent-0",
            "object": "response",
            "error": None,
            "metadata": {"stop_reason": "wall_time"},
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "x"}]}],
        },
    }


def test_a_resume_does_not_dispatch_an_agent_timeout_that_kept_the_answer(tmp_path: Path) -> None:
    out = tmp_path / "rollouts.jsonl"
    out.write_bytes(b"")
    answered = _answered_agent_timeout(stage_index=0, **{TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0})
    unanswered = {
        "stage_index": 0,
        TASK_INDEX_KEY_NAME: 1,
        ROLLOUT_INDEX_KEY_NAME: 0,
        NG_FAILURE_CLASS_KEY: "agent_timeout",
    }
    failures_path_for(out).write_text(json.dumps(answered) + "\n" + json.dumps(unanswered) + "\n")

    gated = load_gated_keys(out, {})
    assert gated[0] == {(0, 0)}
    # Only the timeout that kept no answer reopens its stage.
    assert load_retryable_failure_stages(out, gated, {}) == {0}
    failures_path_for(out).write_text(json.dumps(answered) + "\n")
    assert load_retryable_failure_stages(out, load_gated_keys(out, {}), {}) == set()


async def _stirrup_wall_time_verify_result(row: Mapping[str, Any], reference_root: Path) -> Dict[str, Any]:
    """What GDPVal's /verify returns for a Stirrup run stopped by its wall time, serialised as the server sends it.

    The response is the one Stirrup builds from the runner's partial report: ``incomplete``, the tool turns completed
    so far, and ``stop_reason: wall_time``. The verify result comes from the server's own wall-time branch.
    """
    from nemo_gym.client import ServerClient
    from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
    from resources_servers.gdpval.app import GDPValResourcesServer, GDPValResourcesServerConfig, GDPValVerifyRequest

    response = NeMoGymResponse(
        id=f"stirrup-{row[TASK_INDEX_KEY_NAME]}",
        created_at=0,
        model="policy",
        object="response",
        output=[
            {"type": "function_call", "call_id": "c1", "name": "code_exec", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        metadata={"elapsed_seconds": "3600.0", "stop_reason": "wall_time"},
        status="incomplete",
        error=None,
    )
    body = GDPValVerifyRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        response=response,
        task_id=row["task_id"],
        reference_ids=row["reference_ids"],
        stage_index=row["stage_index"],
    )
    for reference_id in ("a", "b"):
        finished = reference_root / reference_id / f"task_{row['task_id']}" / "repeat_1"
        finished.mkdir(parents=True, exist_ok=True)
        (finished / "finish_params.json").write_text("{}")
    server = GDPValResourcesServer(
        config=GDPValResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="gdpval_resources_server",
            judge_model_server={"type": "responses_api_models", "name": "judge"},
            preconvert_office_to_pdf=False,
            tavily_api_key="test-key",
            sandbox_provider="sandbox",
            sandbox_config={"image": "unused"},
            persist_deliverables_dir=str(reference_root / "persist"),
            reward_mode="comparison",
            num_comparison_trials=2,
            reference_models={
                reference_id: {"deliverables_dir": str(reference_root / reference_id), "elo": elo}
                for reference_id, elo in (("a", 1000.0), ("b", 1200.0))
            },
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    verified = await server.verify(SimpleNamespace(session={}), body)
    return verified.model_dump(mode="json", by_alias=True)


async def test_a_strict_stage_scores_an_agent_timeout_as_a_lost_battle_and_goes_on(
    tmp_path: Path, monkeypatch
) -> None:
    # The answered deadline is the model's result, so it is never run again. It is scored as a battle the model lost
    # against every reference, so a strict non-final stage (no partial_completion), which needs a battle for every
    # planned row, is complete and the next stage is planned.
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
    task_ids = [f"t{i}" for i in range(4)]
    config = parse_multistage_config(
        {
            "enabled": True,
            "stages": [{"num_tasks": 4}, {"num_tasks": 4, "num_models": 1}],
            "seed": 0,
            "retry_inprocess": True,
        }
    )
    resume = TestPartialStageCompletion._balanced_resume(task_ids)
    successful_run = _fake_run_rollouts_factory(target_elo=1100.0)
    dispatched: List[Dict[str, Any]] = []

    async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        dispatched.extend(dict(row) for row in rows_in)
        pairs = await successful_run(rows_in)
        return [
            (
                row,
                await _stirrup_wall_time_verify_result(row, tmp_path / "refs")
                if row[TASK_INDEX_KEY_NAME] == 0
                else result,
            )
            for row, result in pairs
        ]

    all_results, summaries = await run_multistage_stages(
        config, {"a": 1000.0, "b": 1200.0}, _distribution(task_ids), _materialized_rows(task_ids), run, resume=resume
    )

    # Never retried in process, and the second stage is planned.
    assert [row[TASK_INDEX_KEY_NAME] for row in dispatched if row.get(ATTEMPT_INDEX_KEY_NAME)] == []
    assert {row["stage_index"] for row in dispatched} == {0, 1}
    assert not any(summary.get("coverage_blocked") for summary in summaries)
    # The timeout row is a scored success: unmasked, typed with model attribution, and it holds lost battles.
    [timeout_row] = [row for row in resume.appended[0] if row[TASK_INDEX_KEY_NAME] == 0]
    assert NG_FAILURE_CLASS_KEY not in timeout_row and not timeout_row["mask_sample"]
    assert (timeout_row["failure_kind"], timeout_row["failure_outcome_attribution"]) == ("agent_timeout", "model")
    assert timeout_row["total_wins"] == 0 and timeout_row["total_losses"] > 0
    assert all(counts["wins"] == 0 and counts["losses"] > 0 for counts in timeout_row["per_reference"].values())
    _require_final_stage_rows(all_results, 2, summaries)


class TestTolerateUnresolved:
    """``tolerate_unresolved`` widens the failure-class test of a partial-completion policy and nothing else."""

    @staticmethod
    def _config(*, tolerate: bool, retry_inprocess: bool = False) -> MultiStageRunConfig:
        return parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 10,
                        "partial_completion": {
                            "min_success_fraction": 0.7,
                            "min_per_reference_success_fraction": 0.7,
                            "min_successful_rows_per_reference": 1,
                            "tolerate_unresolved": tolerate,
                        },
                    },
                    {"num_tasks": 10, "num_models": 1},
                ],
                "seed": 0,
                "retry_inprocess": retry_inprocess,
            }
        )

    async def _run(
        self,
        *,
        tolerate: bool,
        failure_class: str = ENVIRONMENT_SERVER_FAILURE_CLASS,
        retry_inprocess: bool = False,
        **runner_kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[int, int]]]:
        task_ids = [f"t{i}" for i in range(10)]
        dispatched: List[int] = []
        runner = TestPartialStageCompletion._runner(
            {0, 1}, failure_class=failure_class, dispatched_stages=dispatched, **runner_kwargs
        )
        stage_zero_rows: List[Tuple[int, int]] = []

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            stage_zero_rows.extend(
                (row[TASK_INDEX_KEY_NAME], row.get(ATTEMPT_INDEX_KEY_NAME) or 0)
                for row in rows_in
                if row["stage_index"] == 0
            )
            return await runner(rows_in)

        results, summaries = await run_multistage_stages(
            self._config(tolerate=tolerate, retry_inprocess=retry_inprocess),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            run,
            resume=TestPartialStageCompletion._balanced_resume(task_ids),
        )
        return results, summaries, stage_zero_rows

    @pytest.mark.parametrize("tolerate", [False, True])
    async def test_a_retryable_failure_is_accepted_either_way(self, tolerate: bool) -> None:
        results, summaries, _ = await self._run(tolerate=tolerate)

        assert any(row["stage_index"] == 1 for row in results)
        assert summaries[0]["partial"] is True

    async def test_another_failure_is_accepted_only_when_tolerating(self) -> None:
        results, summaries, _ = await self._run(tolerate=True, failure_class="agent_run_error")

        assert any(row["stage_index"] == 1 for row in results)
        assert summaries[0]["partial"] is True

        results, summaries, _ = await self._run(tolerate=False, failure_class="agent_run_error")

        assert not any(row["stage_index"] == 1 for row in results)
        assert summaries[-1]["incomplete"] is True

    async def test_an_environment_server_failure_in_the_agent_stage_is_neither_retried_nor_waived(self) -> None:
        results, summaries, stage_zero_rows = await self._run(
            tolerate=False, retry_inprocess=True, failure_fields={"_ng_failure_stage": "agent"}
        )

        assert sorted(stage_zero_rows) == [(i, 0) for i in range(10)]
        assert summaries[-1]["incomplete"] is True
        assert not any(row["stage_index"] == 1 for row in results)

    async def test_tolerating_waives_an_agent_stage_failure_but_still_does_not_retry_it(self) -> None:
        results, summaries, stage_zero_rows = await self._run(
            tolerate=True, retry_inprocess=True, failure_fields={"_ng_failure_stage": "agent"}
        )

        assert sorted(stage_zero_rows) == [(i, 0) for i in range(10)]
        assert summaries[0]["partial"] is True
        assert any(row["stage_index"] == 1 for row in results)

    @pytest.mark.parametrize("tolerate", [False, True])
    async def test_a_verification_failure_is_retried_in_process(self, tolerate: bool) -> None:
        _, _, stage_zero_rows = await self._run(
            tolerate=tolerate, retry_inprocess=True, failure_fields={"_ng_failure_stage": "verification"}
        )

        assert (0, 1) in stage_zero_rows

    async def test_a_drained_row_still_holds_the_stage_open(self) -> None:
        results, summaries, _ = await self._run(tolerate=True, no_persist=True)

        assert summaries[-1]["incomplete"] is True
        assert not any(row["stage_index"] == 1 for row in results)


class TestCachedPartialSnapshotPolicyRecord:
    """A frozen snapshot survives a record without, or a flip of, ``tolerate_unresolved``."""

    REF = "r1"
    REF_ELOS = {"r1": 1200.0}

    def _fixture(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], PartialStagePolicy, Dict[str, Any]]:
        stage_rows = [
            {TASK_INDEX_KEY_NAME: i, ROLLOUT_INDEX_KEY_NAME: 0, "reference_ids": [self.REF]} for i in range(20)
        ]
        persisted: List[Dict[str, Any]] = []
        for row in stage_rows[:19]:
            success = dict(row)
            success["per_reference"] = {self.REF: {"wins": 4, "losses": 3, "ties": 1}}
            persisted.append(success)
        policy = PartialStagePolicy(
            min_success_fraction=0.9,
            min_per_reference_success_fraction=0.5,
            min_successful_rows_per_reference=1,
        )
        outcome = _partial_stage_outcome(policy, stage_rows, persisted, [], set(), [self.REF], 1200.0, 1)
        assert outcome is not None
        return stage_rows, persisted, policy, outcome

    def _is_valid(self, outcome: Mapping[str, Any], policy: PartialStagePolicy) -> bool:
        stage_rows, persisted, _, _ = self._fixture()
        return _cached_partial_snapshot_is_valid(outcome, policy, stage_rows, persisted, [self.REF], self.REF_ELOS)

    def test_round_trips_its_own_record(self) -> None:
        _, _, policy, outcome = self._fixture()
        assert self._is_valid(outcome, policy) is True

    def test_policy_record_without_tolerate_unresolved_is_accepted(self) -> None:
        _, _, policy, outcome = self._fixture()
        record = dict(outcome)
        record["policy"] = {k: v for k, v in outcome["policy"].items() if k != "tolerate_unresolved"}
        assert "tolerate_unresolved" not in record["policy"]
        assert self._is_valid(record, policy) is True

    def test_tolerate_unresolved_flip_does_not_invalidate(self) -> None:
        # Flipping the flag mid-run is its intended use (breaking a hang); it
        # changes no evidence, so an already-frozen snapshot stays valid.
        _, _, policy, outcome = self._fixture()
        flipped = PartialStagePolicy(
            min_success_fraction=policy.min_success_fraction,
            min_per_reference_success_fraction=policy.min_per_reference_success_fraction,
            min_successful_rows_per_reference=policy.min_successful_rows_per_reference,
            tolerate_unresolved=True,
        )
        assert self._is_valid(outcome, flipped) is True
        recorded_on = dict(outcome, policy=dict(outcome["policy"], tolerate_unresolved=True))
        assert self._is_valid(recorded_on, policy) is True

    def test_material_policy_change_still_invalidates(self) -> None:
        _, _, _, outcome = self._fixture()
        stricter = PartialStagePolicy(
            min_success_fraction=0.95,
            min_per_reference_success_fraction=0.5,
            min_successful_rows_per_reference=1,
        )
        assert self._is_valid(outcome, stricter) is False


class TestRetryInProcess:
    """The opt-in retry loop must terminate and must not void persisted evidence."""

    @staticmethod
    def _tolerant_cfg(*, retry_inprocess: bool) -> MultiStageRunConfig:
        return parse_multistage_config(
            {
                "enabled": True,
                "stages": [
                    {
                        "num_tasks": 10,
                        "partial_completion": {
                            "min_success_fraction": 0.7,
                            "min_per_reference_success_fraction": 0.7,
                            "min_successful_rows_per_reference": 1,
                            "tolerate_unresolved": True,
                        },
                    },
                    {"num_tasks": 10, "num_models": 1},
                ],
                "seed": 0,
                "retry_inprocess": retry_inprocess,
            }
        )

    @staticmethod
    def _drained_retry_runner(failed_indices: set[int], dispatched_stages: List[int]):
        """Stage-0 rows fail persisted once, then every retry comes back drained."""
        successful_run = _fake_run_rollouts_factory(target_elo=1100.0)

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            dispatched_stages.extend(row["stage_index"] for row in rows_in)
            pairs = await successful_run(rows_in)
            if not rows_in or rows_in[0]["stage_index"] != 0:
                return pairs
            rewritten: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for row, result in pairs:
                if row[TASK_INDEX_KEY_NAME] not in failed_indices:
                    rewritten.append((row, result))
                elif row.get(ATTEMPT_INDEX_KEY_NAME):
                    rewritten.append(
                        (row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, NG_NO_PERSIST_KEY: True}),
                    )
                else:
                    rewritten.append((row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}))
            return rewritten

        return run

    async def test_tolerated_stage_advances_with_retry_off(self) -> None:
        task_ids = [f"t{i}" for i in range(10)]
        resume = TestPartialStageCompletion._balanced_resume(task_ids)
        dispatched_stages: List[int] = []

        _, summaries = await run_multistage_stages(
            self._tolerant_cfg(retry_inprocess=False),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._drained_retry_runner({0, 1}, dispatched_stages),
            resume=resume,
        )

        assert set(dispatched_stages) == {0, 1}
        assert len(summaries) == 2

    async def test_drained_retry_does_not_stop_a_tolerated_stage(self, monkeypatch) -> None:
        # Enabling the retry flag must not turn a completable stage into a
        # stopped one once the dispatch budget is spent.
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        task_ids = [f"t{i}" for i in range(10)]
        resume = TestPartialStageCompletion._balanced_resume(task_ids)
        dispatched_stages: List[int] = []

        _, summaries = await run_multistage_stages(
            self._tolerant_cfg(retry_inprocess=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._drained_retry_runner({0, 1}, dispatched_stages),
            resume=resume,
        )

        assert set(dispatched_stages) == {0, 1}
        assert len(summaries) == 2

    async def test_drained_retry_journals_no_tombstone(self, monkeypatch) -> None:
        # A durable no-persist disposition over a key whose sidecar already holds
        # a real failure would disable the pre-dispatch shortcut forever.
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        task_ids = [f"t{i}" for i in range(10)]
        resume = TestPartialStageCompletion._balanced_resume(task_ids)

        await run_multistage_stages(
            self._tolerant_cfg(retry_inprocess=True),
            {"a": 1000.0, "b": 1200.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            self._drained_retry_runner({0, 1}, []),
            resume=resume,
        )

        assert resume.appended[0]
        assert all(not row.get(NG_NO_PERSIST_KEY) for row in resume.appended[0])

    @staticmethod
    def _single_stage_cfg() -> MultiStageRunConfig:
        return parse_multistage_config(
            {"enabled": True, "stages": [{"num_tasks": 1}], "seed": 0, "retry_inprocess": True}
        )

    @pytest.mark.parametrize(
        ("failure", "expected_dispatches"),
        [
            ({NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}, 3),
            ({NG_FAILURE_CLASS_KEY: "agent_timeout"}, 3),
            (_answered_agent_timeout(), 1),
            ({NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, "_ng_failure_stage": "agent"}, 1),
            ({NG_FAILURE_CLASS_KEY: "agent_run_error"}, 1),
        ],
    )
    async def test_a_failure_is_redispatched_up_to_max_attempts_only_when_retryable(
        self, monkeypatch, failure: Dict[str, Any], expected_dispatches: int
    ) -> None:
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        task_ids = ["t0"]
        resume = RecordingResume()
        dispatched: List[Dict[str, Any]] = []

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            dispatched.extend(dict(row) for row in rows_in)
            return [(row, dict(failure)) for row in rows_in]

        await run_multistage_stages(
            self._single_stage_cfg(),
            {"a": 1000.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            run,
            resume=resume,
        )

        assert [row.get(ATTEMPT_INDEX_KEY_NAME) for row in dispatched] == [None, 1, 2][:expected_dispatches]

    async def test_reuse_cached_deliverable_is_sticky_across_retries(self, monkeypatch) -> None:
        # Attempt 0 reports a reusable deliverable; attempt 1 comes back stamped
        # on the rollout path without the flag. Attempt 2 must still reuse it
        # rather than re-running the whole policy rollout.
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        task_ids = ["t0"]
        resume = RecordingResume()
        dispatched: List[Dict[str, Any]] = []

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for row in rows_in:
                dispatched.append(dict(row))
                if row.get(ATTEMPT_INDEX_KEY_NAME):
                    pairs.append((row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}))
                else:
                    pairs.append(
                        (
                            row,
                            {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, "reuse_cached_deliverable": True},
                        ),
                    )
            return pairs

        await run_multistage_stages(
            self._single_stage_cfg(),
            {"a": 1000.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            run,
            resume=resume,
        )

        assert len(dispatched) == 3
        assert dispatched[0].get("reuse_cached_deliverable") is None
        assert dispatched[1].get("reuse_cached_deliverable") is True
        assert dispatched[2].get("reuse_cached_deliverable") is True

    async def test_all_drained_retry_still_emits_explicit_counts(self, monkeypatch) -> None:
        # Suppressing the event when nothing was dispatched leaves an operator
        # with no evidence that the loop ran and consumed selections.
        monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
        task_ids = ["t0"]
        resume = RecordingResume()
        events: List[Tuple[str, dict]] = []

        async def run(rows_in: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
            pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            for row in rows_in:
                if row.get(ATTEMPT_INDEX_KEY_NAME):
                    pairs.append(
                        (row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS, NG_NO_PERSIST_KEY: True})
                    )
                else:
                    pairs.append((row, {NG_FAILURE_CLASS_KEY: ENVIRONMENT_SERVER_FAILURE_CLASS}))
            return pairs

        await run_multistage_stages(
            self._single_stage_cfg(),
            {"a": 1000.0},
            _distribution(task_ids),
            _materialized_rows(task_ids),
            run,
            resume=resume,
            on_event=lambda name, data: events.append((name, data)),
        )

        retries = [data for name, data in events if name == "stage_retry"]
        assert len(retries) == 2
        for data in retries:
            assert data["num_selected"] == 1
            assert data["num_dispatched"] == 0
            assert data["num_drained"] == 1
            assert data["num_recovered"] == 0


def test_single_pass_history_is_quarantined_before_switching_to_multistage(tmp_path):
    from types import SimpleNamespace

    import orjson

    from nemo_gym.rollouts import (
        RolloutStore,
        RunManifest,
        coverage_path_for,
        manifest_path_for,
        materialized_path_for,
    )
    from nemo_gym.rollouts import journal_path_for as attempts_path_for

    output = tmp_path / "rollouts.jsonl"
    source = tmp_path / "source.jsonl"
    rows = [{"_ng_task_index": 0, "_ng_rollout_index": 0}]
    source.write_bytes(orjson.dumps(rows[0]) + b"\n")
    manifest = RunManifest.create(source, rows, {}, {})
    with RolloutStore.start_or_resume(output, lambda: (rows, manifest), resume=False) as store:
        row = store.pending(3)[0]
        store.record_dispatch(row)
        store.record_outcome(row | {"reward": 1.0, "response": {}})
    companions = [
        output,
        failures_path_for(output),
        attempts_path_for(output),
        manifest_path_for(output),
        materialized_path_for(output),
        coverage_path_for(output),
    ]
    # Retired draft journals must also move when switching collection modes.
    attempts_path_for(output).write_text("{}\n")
    old = {path: path.read_bytes() for path in companions}
    _prepare_resume(SimpleNamespace(resume_from_cache=False), output, journal_path_for(output), "new-stage-config")
    for path, data in old.items():
        assert not path.exists()
        moved = list(tmp_path.glob(path.name + ".stale.*"))
        assert len(moved) == 1 and moved[0].read_bytes() == data
    output.write_bytes(orjson.dumps(rows[0] | {"stage_index": 0, "reward": 1.0}) + b"\n")
    assert RolloutStore.read(output, import_legacy=False) is None


@pytest.mark.parametrize("kind", ["terminal", "exhausted", "retryable", "drained", "omitted", "agent_crash"])
async def test_multistage_driver_completion_and_resume_are_bounded(tmp_path, monkeypatch, capsys, kind):
    from nemo_gym.rollouts import IncompleteEvaluationError

    dispatches = []

    class FakeHelper:
        def _preprocess_rows_from_config(self, config):
            return _materialized_rows(["t0", "t1"])

        def _run_examples_with_metadata(self, rows, **kwargs):
            async def done(row):
                dispatches.append(row)
                if row["task_id"] == "t0":
                    ref = row["reference_ids"][0]
                    result = {
                        "task_id": "t0",
                        "per_reference": {ref: {"wins": 1, "losses": 0, "ties": 0, "reference_elo": REF_ELOS[ref]}},
                    }
                else:
                    result = {
                        "task_id": "t1",
                        NG_FAILURE_CLASS_KEY: "permanent" if kind == "terminal" else "agent_timeout",
                        NG_TERMINAL_KEY: kind == "terminal",
                        NG_NO_PERSIST_KEY: kind == "drained",
                    }
                    if kind == "agent_crash":
                        result[NG_FAILURE_CLASS_KEY] = ENVIRONMENT_SERVER_FAILURE_CLASS
                        result["_ng_failure_stage"] = "agent"
                return rollout_collection_module._CompletedRollout(row=row, result=result, rollout_latency_ms=None)

            return [done(row) for row in rows]

        async def _call_aggregate_metrics(self, results, rows, output_fpath):
            return tmp_path / "aggregate.json"

    monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", FakeHelper)
    monkeypatch.setattr(
        multistage_module, "ensure_distribution", lambda *args, **kwargs: (_distribution(["t0", "t1"]), None)
    )
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "1" if kind == "exhausted" else "3")
    config = rollout_collection_module.RolloutCollectionConfig(
        input_jsonl_fpath=str(tmp_path / "input.jsonl"),
        output_jsonl_fpath=str(tmp_path / "rollouts.jsonl"),
        require_complete=True,
        route_failures_to_sidecar=True,
    )
    global_config = {
        "multistage": {"enabled": True, "stages": ["2"], "seed": 0},
        "gdpval": {
            "resources_servers": {"gdpval": {"reference_models": {key: {"elo": elo} for key, elo in REF_ELOS.items()}}}
        },
    }
    if kind == "omitted":
        global_config["gdpval"]["resources_servers"]["gdpval"]["reference_models"] = {"a": {"elo": REF_ELOS["a"]}}
        global_config["multistage"]["stages"] = [
            {
                "num_tasks": 2,
                "partial_completion": {
                    "min_success_fraction": 0.5,
                    "min_per_reference_success_fraction": 0.5,
                },
            }
        ]
        await run_e2e_multistage(config, global_config)
        assert "accepted partial calibration: success coverage 50.0%, omitted 1 rollout(s)" in capsys.readouterr().err
        initial_dispatches = len(dispatches)
        config.resume_from_cache = True
        await run_e2e_multistage(config, global_config)
        assert len(dispatches) == initial_dispatches
        assert len(load_persisted_rows(Path(config.output_jsonl_fpath))[0]) == 1
        return
    with pytest.raises(IncompleteEvaluationError) as error:
        await run_e2e_multistage(config, global_config)
    assert error.value.exit_code == (76 if kind in {"terminal", "exhausted", "agent_crash"} else 75)
    initial_dispatches = len(dispatches)
    original_results = Path(config.output_jsonl_fpath).read_bytes()
    original_failures = failures_path_for(Path(config.output_jsonl_fpath)).read_bytes()
    config.resume_from_cache = True
    with pytest.raises(IncompleteEvaluationError) as error:
        await run_e2e_multistage(config, global_config)
    assert (
        error.value.exit_code
        == {"terminal": 76, "exhausted": 76, "retryable": 75, "drained": 1, "agent_crash": 76}[kind]
    )
    assert Path(config.output_jsonl_fpath).read_bytes() == original_results
    assert len(dispatches) - initial_dispatches == (0 if kind in {"terminal", "exhausted"} else 1)
    if kind in {"terminal", "exhausted", "drained"}:
        assert failures_path_for(Path(config.output_jsonl_fpath)).read_bytes() == original_failures


@pytest.mark.parametrize("recovers", [False, True])
async def test_multistage_http_outage_resumes_until_recovery_or_budget(tmp_path, monkeypatch, recovers):
    from nemo_gym.rollouts import IncompleteEvaluationError

    dispatches = []

    class Helper(rollout_collection_module.RolloutCollectionHelper):
        def _preprocess_rows_from_config(self, config):
            return _materialized_rows(["t0", "t1"])

        async def _call_aggregate_metrics(self, results, rows, output_fpath, **kwargs):
            return None

    async def post(**kwargs):
        row = kwargs["json"]
        attempt = row.get(ATTEMPT_INDEX_KEY_NAME, 0)
        dispatches.append((row["task_id"], attempt))
        if row["task_id"] == "t1" and not (recovers and attempt == 1):
            raise ClientResponseError(
                request_info=SimpleNamespace(method="POST", url="http://agent/run", real_url="http://agent/run"),
                history=(),
                status=503,
                message="Temporary gateway unavailable",
            )
        ref = row["reference_ids"][0]
        payload = {
            "task_id": row["task_id"],
            "reward": 1.0,
            "response": {},
            "per_reference": {ref: {"wins": 1, "losses": 0, "ties": 0, "reference_elo": REF_ELOS[ref]}},
        }
        return MagicMock(status=200, ok=True, read=AsyncMock(return_value=json.dumps(payload).encode()))

    monkeypatch.setattr(rollout_collection_module, "RolloutCollectionHelper", Helper)
    monkeypatch.setattr(
        multistage_module, "ensure_distribution", lambda *args, **kwargs: (_distribution(["t0", "t1"]), None)
    )
    monkeypatch.setenv("NEMO_GYM_MAX_ROLLOUT_ATTEMPTS", "3")
    # Keep the HTTP fixture local: server suites run with their own `tests` package.
    server_client = MagicMock(
        post=AsyncMock(side_effect=post),
        global_config_dict=OmegaConf.create(
            {
                "gdpval_stirrup_agent": {"responses_api_agents": {"impl": {}}},
                "gdpval_stirrup_agent_environment_server": {
                    "environment_servers": {"legacy_agent": {"agent_server": {"name": "gdpval_stirrup_agent"}}}
                },
            }
        ),
    )
    monkeypatch.setattr(rollout_collection_module, "setup_server_client_utils", lambda *args, **kwargs: server_client)
    output = tmp_path / "rollouts.jsonl"
    config = rollout_collection_module.RolloutCollectionConfig(
        input_jsonl_fpath=str(tmp_path / "input.jsonl"),
        output_jsonl_fpath=str(output),
        require_complete=True,
        route_failures_to_sidecar=True,
    )
    global_config = {
        "multistage": {"enabled": True, "stages": ["2"], "seed": 0},
        "gdpval": {
            "resources_servers": {"gdpval": {"reference_models": {k: {"elo": v} for k, v in REF_ELOS.items()}}}
        },
    }
    with pytest.raises(IncompleteEvaluationError) as error:
        await run_e2e_multistage(config, global_config)
    assert error.value.exit_code == 75
    [first_failure] = [json.loads(line) for line in failures_path_for(output).read_text().splitlines()]
    assert first_failure[NG_FAILURE_CLASS_KEY] == "agent_request_failed"
    assert first_failure["_ng_failure_http_status"] == 503
    initial_success = output.read_bytes()
    config.resume_from_cache = True
    if recovers:
        await run_e2e_multistage(config, global_config)
        assert len(output.read_text().splitlines()) == 2
        assert output.read_bytes().startswith(initial_success)
    else:
        for expected in (75, 76, 76):
            with pytest.raises(IncompleteEvaluationError) as error:
                await run_e2e_multistage(config, global_config)
            assert error.value.exit_code == expected
        assert output.read_bytes() == initial_success
    assert sorted(dispatches) == [("t0", 0), ("t1", 0), ("t1", 1)] + ([] if recovers else [("t1", 2)])
