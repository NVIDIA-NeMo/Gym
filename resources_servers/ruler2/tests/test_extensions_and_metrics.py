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
"""Unit tests for RULER v2 strict exact verifier, cross-route isolation, task_data schema, and diagnostics."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from app import (
    RULER2_INDEPENDENT_EXTENSION_SUBTASKS,
    RULER2_PAIRED_EXTENSION_SUBTASKS,
    RULER2_SUBTASKS,
    Ruler2ResourcesServer,
    Ruler2ResourcesServerConfig,
    Ruler2VerifyRequest,
    compute_effective_length,
    compute_fail_loud_harmonic_mean,
    compute_paired_arm_metrics,
    score_exact_single,
    wilson_ci95,
    wilson_ci95_from_binary_rewards,
)

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse
from nemo_gym.data.task_data import TaskDataValidator, load_task_data_schema
from nemo_gym.metrics import compute_pass_majority_metrics, compute_subset_metrics


def _make_server(*, enable_suite_diagnostics: bool = False) -> Ruler2ResourcesServer:
    config = Ruler2ResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        enable_suite_diagnostics=enable_suite_diagnostics,
    )
    return Ruler2ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _make_response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="resp_test",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[
            {
                "id": "msg_test",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
    )


def _verify(server: Ruler2ResourcesServer, output_text: str, **kwargs):
    body = Ruler2VerifyRequest(
        responses_create_params={"input": []},
        response=_make_response(output_text),
        **kwargs,
    )
    return asyncio.run(server.verify(body))


class TestStrictExactVerifierAndCrossRouteIsolation:
    @pytest.mark.parametrize(
        "pred,expected",
        [
            ("VAL-1234567", "VAL-1234567"),
            ("val-1234567.", "VAL-1234567"),
            ("Final Answer: VAL-1234567", "VAL-1234567"),
            ("Final Answer:\nVAL-1234567", "VAL-1234567"),
            ("Final Answer: \\boxed{VAL-1234567}", "VAL-1234567"),
            ("\\boxed{VAL-1234567}", "VAL-1234567"),
            ("\\boxed{VAL-1234567}.", "VAL-1234567"),
            ("NONE", "NONE"),
            ("Final Answer: NONE", "NONE"),
            ("\\boxed{NONE}", "NONE"),
        ],
    )
    def test_valid_single_answers_pass(self, pred: str, expected: str) -> None:
        server = _make_server()
        out = _verify(
            server,
            output_text=pred,
            expected_answer=expected,
            eval_type="ruler2_exact",
            match_type="exact_single",
            task="perturbation_niah_v1",
        )
        assert out.reward == 1.0
        assert out.exact_rejection_reason is None
        dumped = out.model_dump()
        assert "exact_rejection_reason" not in dumped

    @pytest.mark.parametrize(
        "pred,expected",
        [
            ("CODE-111111\nFinal Answer: CODE-222222", "CODE-222222"),
            ("context says CODE-111111 \\boxed{CODE-222222}", "CODE-222222"),
            ("context says \\boxed{CODE-222222}", "CODE-222222"),
            ("some preamble text\nFinal Answer: CODE-222222", "CODE-222222"),
            ("CODE-111111 CODE-222222", "CODE-222222"),
            ("Final Answer: CODE-111111 CODE-222222", "CODE-222222"),
            ("CODE-111111 NONE", "NONE"),
            ("not VAL-1234567", "VAL-1234567"),
            ("VAL-1234567 or VAL-7654321", "VAL-1234567"),
            ("VAL-1234567, VAL-7654321", "VAL-1234567"),
            ("old value CODE-111111 updated to CODE-222222", "CODE-222222"),
            ("was CODE-111111 now CODE-222222", "CODE-222222"),
            ("CODE-111111 was retracted so NONE", "NONE"),
            ("The text says VAL-1234567 in section 3", "VAL-1234567"),
            ("There is NONE available in the provided archive.", "NONE"),
            ("VAL-1234567", "NONE"),
            ("NONE", "VAL-1234567"),
            ("", "VAL-1234567"),
            ("line 1\nline 2\nline 3", "VAL-1234567"),
            ("\\boxed{VAL-1234567} \\boxed{VAL-7654321}", "VAL-1234567"),
        ],
    )
    def test_adversarial_answers_rejected(self, pred: str, expected: str) -> None:
        server = _make_server()
        out = _verify(
            server,
            output_text=pred,
            expected_answer=expected,
            eval_type="ruler2_exact",
            match_type="exact_single",
            task="temporal_retraction_v1",
        )
        assert out.reward == 0.0
        assert out.exact_rejection_reason is not None
        assert out.model_dump()["exact_rejection_reason"] == out.exact_rejection_reason

    def test_abstention_rejection_reasons(self) -> None:
        r1, _, reason1 = score_exact_single("SERIAL-9999999", "NONE")
        assert r1 == 0.0 and reason1 == "unsupported_answer"
        r2, _, reason2 = score_exact_single("NONE", "SERIAL-9999999")
        assert r2 == 0.0 and reason2 == "false_abstention"

    def test_invalid_match_type_raises(self) -> None:
        server = _make_server()
        with pytest.raises(ValueError, match="Unsupported match_type"):
            _verify(
                server,
                output_text="VAL-1",
                expected_answer="VAL-1",
                eval_type="ruler2_exact",
                match_type="all",
                task="perturbation_niah_v1",
            )

    def test_exact_route_rejects_list_expected_answer(self) -> None:
        server = _make_server()
        with pytest.raises(ValueError, match="non-empty string"):
            _verify(
                server,
                output_text="VAL-1",
                expected_answer=["VAL-1"],
                eval_type="ruler2_exact",
                match_type="exact_single",
                task="perturbation_niah_v1",
            )

    @pytest.mark.parametrize("bad_eval_type", ["ruler2_exct", "unknown", ""])
    def test_unknown_eval_type_fails_closed(self, bad_eval_type: str) -> None:
        server = _make_server()
        with pytest.raises(ValueError, match="Unsupported eval_type"):
            _verify(
                server,
                output_text="VAL-1",
                expected_answer=["VAL-1"],
                eval_type=bad_eval_type,
                match_type="all",
            )

    @pytest.mark.parametrize(
        "task,eval_type,match_type,expected_answer",
        [
            # Canonical task routed onto ruler2_exact must fail closed
            ("mk_niah_basic", "ruler2_exact", "exact_single", "12345"),
            # Missing or arbitrary task on ruler2_exact must fail closed
            (None, "ruler2_exact", "exact_single", "12345"),
            ("arbitrary_custom_task", "ruler2_exact", "exact_single", "12345"),
            # Extension task routed onto canonical ruler2 or multichoice must fail closed
            ("temporal_retraction_v1", "ruler2", "all", ["CODE-111111"]),
            ("perturbation_niah_v1", "multichoice", "all", "A"),
            # exact_single match_type on canonical routes must fail closed
            ("mk_niah_basic", "ruler2", "exact_single", ["12345"]),
            ("mk_niah_medium", "multichoice", "exact_single", "A"),
            # Canonical task with mismatched canonical eval_type or match_type must fail closed
            ("mk_niah_medium", "ruler2", "all", ["A"]),
            ("mk_niah_basic", "multichoice", "all", "A"),
            ("qa_basic", "ruler2", "all", ["123"]),
        ],
    )
    def test_cross_route_mismatches_fail_closed_in_verify(
        self, task: str | None, eval_type: str, match_type: str, expected_answer
    ) -> None:
        server = _make_server()
        with pytest.raises(ValueError):
            _verify(
                server,
                output_text="12345",
                expected_answer=expected_answer,
                eval_type=eval_type,
                match_type=match_type,
                task=task,
            )

    def test_canonical_verify_response_omits_optional_extension_fields(self) -> None:
        server = _make_server()
        out = _verify(
            server,
            output_text="12345",
            expected_answer=["12345"],
            eval_type="ruler2",
            match_type="all",
            task="mk_niah_basic",
        )
        dumped = out.model_dump()
        for ext_field in ("exact_rejection_reason", "pair_id", "perturbation_kind", "answerable"):
            assert ext_field not in dumped


class TestTaskDataSchema:
    def test_exact_single_row_validates_clean_with_zero_unknown_keys(self) -> None:
        server_dir = Path(__file__).resolve().parents[1]
        adapter = load_task_data_schema(server_dir)
        assert adapter is not None
        validator = TaskDataValidator(server_name="ruler2", adapter=adapter, dataset_fpath="ext.jsonl")
        row = {
            "question": "Find record REC-100001.\nFinal Answer:",
            "expected_answer": "VAL-1234567",
            "eval_type": "ruler2_exact",
            "match_type": "exact_single",
            "task": "perturbation_niah_v1",
            "extension_suite": "ruler2_ext_v1",
            "pair_id": "pair_perturbation_niah_v1_42_0",
            "perturbation_kind": "none",
            "length": 1000,
            "index": 0,
            "target_prompt_tokens": 960,
            "actual_prompt_tokens": 950,
            "rendered_input_tokens": 960,
            "max_seq_length": 1024,
            "reserved_output_tokens": 64,
            "prompt_template_overhead_tokens": 10,
            "token_delta": 0,
            "realized_token_depth_fractions": [0.1, 0.4, 0.7, 0.9],
            "realized_char_depth_fractions": [0.1, 0.4, 0.7, 0.9],
            "haystack_source": "synthetic_neutral_v1",
            "prompt_sha256": "0" * 64,
            "tokenizer_fingerprint": {"tokenizer_type": "hf", "tokenizer_path": "dummy"},
        }
        validator.validate_row(0, row)
        assert validator.report.clean, validator.report.summary()
        assert validator.report.unknown_keys == {}

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "eval_type": "ruler2_exact",
                "match_type": "exact_single",
                "task": "perturbation_niah_v1",
                "expected_answer": ["VAL-1"],
            },
            {
                "eval_type": "ruler2_exact",
                "match_type": "all",
                "task": "perturbation_niah_v1",
                "expected_answer": "VAL-1",
            },
            # Missing or non-extension task on ruler2_exact
            {"eval_type": "ruler2_exact", "match_type": "exact_single", "expected_answer": "VAL-1"},
            {
                "eval_type": "ruler2_exact",
                "match_type": "exact_single",
                "task": "mk_niah_basic",
                "expected_answer": "VAL-1",
            },
            {
                "eval_type": "ruler2_exact",
                "match_type": "exact_single",
                "task": "arbitrary",
                "expected_answer": "VAL-1",
            },
            # Extension task on canonical ruler2 or multichoice routes
            {
                "eval_type": "ruler2",
                "match_type": "all",
                "task": "temporal_retraction_v1",
                "expected_answer": ["CODE-1"],
            },
            {"eval_type": "multichoice", "match_type": "all", "task": "multihop_chain_v1", "expected_answer": "A"},
            # exact_single match_type on canonical routes
            {"eval_type": "ruler2", "match_type": "exact_single", "task": "mk_niah_basic", "expected_answer": ["123"]},
            {
                "eval_type": "multichoice",
                "match_type": "exact_single",
                "task": "mk_niah_medium",
                "expected_answer": "A",
            },
        ],
    )
    def test_schema_rejects_cross_route_and_malformed_rows(self, payload: dict) -> None:
        server_dir = Path(__file__).resolve().parents[1]
        adapter = load_task_data_schema(server_dir)
        assert adapter is not None
        with pytest.raises(Exception):
            adapter.validate_python(payload)


class TestFailLoudHarmonicMeanAndDiagnostics:
    def test_harmonic_all_positive(self) -> None:
        h = compute_fail_loud_harmonic_mean({"a": 0.5, "b": 1.0}, ["a", "b"])
        assert h == pytest.approx(2.0 / 3.0)

    def test_harmonic_zero_cell_returns_zero(self) -> None:
        h = compute_fail_loud_harmonic_mean({"a": 0.0, "b": 1.0}, ["a", "b"])
        assert h == 0.0

    def test_harmonic_missing_cell_returns_none(self) -> None:
        assert compute_fail_loud_harmonic_mean({"a": 1.0}, ["a", "b"]) is None

    @pytest.mark.parametrize(
        "bad_scores",
        [
            {"a": float("nan"), "b": 1.0},
            {"a": float("inf"), "b": 1.0},
            {"a": float("-inf"), "b": 1.0},
            {"a": -0.01, "b": 1.0},
            {"a": 1.01, "b": 0.5},
            {"a": 50.0, "b": 100.0},
            {"a": 0.0, "b": float("nan")},
        ],
    )
    def test_harmonic_rejects_out_of_range_or_non_finite_cells(self, bad_scores: dict[str, float]) -> None:
        with pytest.raises(ValueError, match="finite and in \\[0.0, 1.0\\]"):
            compute_fail_loud_harmonic_mean(bad_scores, ["a", "b"])

    def test_wilson_ci95_bounds_and_binary_validation(self) -> None:
        lo0, hi0 = wilson_ci95(0, 10)
        assert lo0 == 0.0 and 0.2 < hi0 < 0.35
        lo1, hi1 = wilson_ci95(10, 10)
        assert 0.65 < lo1 < 0.8 and hi1 == 1.0
        lo5, hi5 = wilson_ci95(5, 10)
        assert lo5 < 0.5 < hi5

        with pytest.raises(ValueError, match="integer binary trial counts"):
            wilson_ci95(4.5, 10)
        with pytest.raises(ValueError, match="strictly binary"):
            wilson_ci95_from_binary_rewards([1.0, 0.5, 0.0])

    def test_effective_length_requires_declared_rung_grid_and_stops_at_gaps(self) -> None:
        grid = (16384, 65536, 131072, 262144, 524288)
        scores = {16384: 86.0, 65536: 88.0, 131072: 85.0, 262144: 70.0, 524288: 84.0}
        assert (
            compute_effective_length(scores, baseline_length=16384, rung_grid=grid, retention_threshold=0.90) == 131072
        )

        gapped = {16384: 86.0, 65536: 88.0, 262144: 90.0, 524288: 92.0}
        assert (
            compute_effective_length(gapped, baseline_length=16384, rung_grid=grid, retention_threshold=0.90) == 65536
        )

        with pytest.raises(ValueError, match="not present in declared rung_grid"):
            compute_effective_length(scores, baseline_length=8192, rung_grid=grid)

        with pytest.raises(ValueError, match="undeclared rungs"):
            compute_effective_length({16384: 86.0, 99999: 86.0}, baseline_length=16384, rung_grid=grid)

    def test_canonical_only_compute_metrics_exact_key_and_value_parity(self) -> None:
        server = _make_server()
        tasks = [[{"reward": 1.0 if i % 2 == 0 else 0.5, "task": t}] for i, t in enumerate(RULER2_SUBTASKS)]
        metrics = server.compute_metrics(tasks)

        # Construct the exact upstream base metric dict for parity verification.
        base_metrics, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=server._score_fn)
        base_sub = compute_subset_metrics(tasks, subset_key="task", score_fn=server._score_fn)
        base_metrics.update(base_sub)
        suffixes: dict[str, dict[str, float]] = {}
        for k, v in base_sub.items():
            if "/" in k:
                tname, rest = k.split("/", 1)
                suffixes.setdefault(rest, {})[tname] = v
        for rest, by_task in suffixes.items():
            if all(t in by_task for t in RULER2_SUBTASKS):
                base_metrics[f"ruler2_suite_avg/{rest}"] = sum(by_task[t] for t in RULER2_SUBTASKS) / len(
                    RULER2_SUBTASKS
                )

        assert set(metrics.keys()) == set(base_metrics.keys())
        for k, expected_val in base_metrics.items():
            if isinstance(expected_val, float):
                assert metrics[k] == pytest.approx(expected_val)
            else:
                assert metrics[k] == expected_val

    def test_opt_in_suite_diagnostics_emits_canonical_harmonic_mean(self) -> None:
        server = _make_server(enable_suite_diagnostics=True)
        tasks = [[{"reward": 1.0 if i % 2 == 0 else 0.5, "task": t}] for i, t in enumerate(RULER2_SUBTASKS)]
        metrics = server.compute_metrics(tasks)

        avg_key = next(k for k in metrics if k.startswith("ruler2_suite_avg/"))
        harm_key = next(k for k in metrics if k.startswith("ruler2_suite_harmonic/"))
        assert metrics[avg_key] == pytest.approx(75.0)
        assert metrics[harm_key] == pytest.approx(100.0 * (2.0 / (1.0 / 1.0 + 1.0 / 0.5)))
        assert not any(k.endswith(("/wilson_ci95_low", "/wilson_ci95_high", "/n")) for k in metrics)

    def test_paired_tasks_suppress_pooled_wilson_and_emit_arm_rates_and_delta(self) -> None:
        server = _make_server()
        tasks = [
            # Perturbation pair 0: clean=1, perturbed=0 (delta = -100)
            [
                {
                    "reward": 1.0,
                    "task": "perturbation_niah_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "p0",
                    "perturbation_kind": "none",
                }
            ],
            [
                {
                    "reward": 0.0,
                    "task": "perturbation_niah_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "p0",
                    "perturbation_kind": "case_fold",
                }
            ],
            # Perturbation pair 1: clean=1, perturbed=1 (delta = 0)
            [
                {
                    "reward": 1.0,
                    "task": "perturbation_niah_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "p1",
                    "perturbation_kind": "none",
                }
            ],
            [
                {
                    "reward": 1.0,
                    "task": "perturbation_niah_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "p1",
                    "perturbation_kind": "punctuation_strip",
                }
            ],
            # Abstention pair 0: answerable=1, unanswerable=0 (delta = -100)
            [
                {
                    "reward": 1.0,
                    "task": "abstention_qa_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "a0",
                    "answerable": True,
                }
            ],
            [
                {
                    "reward": 0.0,
                    "task": "abstention_qa_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                    "pair_id": "a0",
                    "answerable": False,
                }
            ],
            # Independent tasks: eligible for 95% Wilson score CI
            [
                {
                    "reward": 1.0,
                    "task": "temporal_retraction_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                }
            ],
            [
                {
                    "reward": 0.0,
                    "task": "multihop_chain_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                }
            ],
        ]
        metrics = server.compute_metrics(tasks)

        # Paired tasks MUST suppress pooled Wilson CIs
        for paired_task in RULER2_PAIRED_EXTENSION_SUBTASKS:
            assert f"{paired_task}/wilson_ci95_low" not in metrics
            assert f"{paired_task}/wilson_ci95_high" not in metrics
            assert f"{paired_task}/n" not in metrics

        # Arm rates + pair-level delta emitted accurately
        assert metrics["perturbation_niah_v1/clean_accuracy"] == pytest.approx(100.0)
        assert metrics["perturbation_niah_v1/perturbed_accuracy"] == pytest.approx(50.0)
        assert metrics["perturbation_niah_v1/paired_delta"] == pytest.approx(-50.0)
        assert metrics["perturbation_niah_v1/n_pairs"] == 2
        assert metrics["abstention_qa_v1/answerable_accuracy"] == pytest.approx(100.0)
        assert metrics["abstention_qa_v1/unanswerable_accuracy"] == pytest.approx(0.0)
        assert metrics["abstention_qa_v1/paired_delta"] == pytest.approx(-100.0)
        assert metrics["abstention_qa_v1/n_pairs"] == 1

        # Independent binary extension tasks DO emit Wilson score CIs
        for indep_task in RULER2_INDEPENDENT_EXTENSION_SUBTASKS:
            assert f"{indep_task}/wilson_ci95_low" in metrics
            assert f"{indep_task}/wilson_ci95_high" in metrics
            assert metrics[f"{indep_task}/n"] == 1

        # Complete 4-task suite emits ext avg + fail-loud ext harmonic (0.0 due to multihop=0.0)
        ext_avg_key = next(k for k in metrics if k.startswith("ruler2_ext_avg/"))
        ext_harm_key = next(k for k in metrics if k.startswith("ruler2_ext_harmonic/"))
        assert metrics[ext_avg_key] == pytest.approx((75.0 + 50.0 + 100.0 + 0.0) / 4.0)
        assert metrics[ext_harm_key] == 0.0

    @pytest.mark.parametrize(
        "bad_tasks,match_pat",
        [
            # (a) Mixed task IDs within a single rollout group
            (
                [[{"reward": 1.0, "task": "mk_niah_basic"}, {"reward": 0.0, "task": "qa_basic"}]],
                "Inconsistent task names within rollout group",
            ),
            # (b) Mismatched match_type on canonical ruler2 route
            (
                [[{"reward": 1.0, "task": "mk_niah_basic", "eval_type": "ruler2", "match_type": "exact_single"}]],
                "exact_single",
            ),
            # (b) Mismatched match_type on ruler2_exact route
            (
                [
                    [
                        {
                            "reward": 1.0,
                            "task": "temporal_retraction_v1",
                            "eval_type": "ruler2_exact",
                            "match_type": "all",
                        }
                    ]
                ],
                "Unsupported match_type",
            ),
            # (b) Wrong canonical match_type (qa_basic requires part, not all)
            (
                [[{"reward": 1.0, "task": "qa_basic", "eval_type": "ruler2", "match_type": "all"}]],
                "requires match_type='part'",
            ),
            # Cross-route mislabeling: canonical task on ruler2_exact
            (
                [
                    [
                        {
                            "reward": 1.0,
                            "task": "mk_niah_basic",
                            "eval_type": "ruler2_exact",
                            "match_type": "exact_single",
                        }
                    ]
                ],
                "requires task in",
            ),
            # Cross-route mislabeling: extension task on ruler2
            (
                [[{"reward": 1.0, "task": "temporal_retraction_v1", "eval_type": "ruler2"}]],
                "cannot use eval_type='ruler2'",
            ),
            # Extension task missing explicit eval_type='ruler2_exact'
            (
                [[{"reward": 1.0, "task": "temporal_retraction_v1"}]],
                "requires explicit eval_type='ruler2_exact'",
            ),
            # Inconsistent eval_type within rollout group
            (
                [
                    [
                        {"reward": 1.0, "task": "mk_niah_basic", "eval_type": "ruler2"},
                        {"reward": 0.0, "task": "mk_niah_basic", "eval_type": "multichoice"},
                    ]
                ],
                "Inconsistent eval_type values within rollout group",
            ),
        ],
    )
    def test_compute_metrics_validates_every_row_and_group_before_aggregation(
        self, bad_tasks: list[list[dict]], match_pat: str
    ) -> None:
        server = _make_server()
        with pytest.raises(ValueError, match=match_pat):
            server.compute_metrics(bad_tasks)

    def test_paired_cohort_integrity_rejects_incomplete_duplicate_and_missing_rewards(self) -> None:
        # Incomplete pair (clean present, perturbed missing) must fail loudly rather than skewing arm rate
        with pytest.raises(ValueError, match="incomplete pairs"):
            compute_paired_arm_metrics(
                "perturbation_niah_v1",
                [[{"reward": 1.0, "pair_id": "p0", "perturbation_kind": "none"}]],
            )

        # Duplicate arm for the same pair_id must fail loudly
        with pytest.raises(ValueError, match="duplicate arm"):
            compute_paired_arm_metrics(
                "perturbation_niah_v1",
                [
                    [{"reward": 1.0, "pair_id": "p0", "perturbation_kind": "none"}],
                    [{"reward": 0.0, "pair_id": "p0", "perturbation_kind": "none"}],
                    [{"reward": 1.0, "pair_id": "p0", "perturbation_kind": "case_fold"}],
                ],
            )

        # Missing pair_id must fail loudly
        with pytest.raises(ValueError, match="pair_id"):
            compute_paired_arm_metrics(
                "abstention_qa_v1",
                [
                    [{"reward": 1.0, "answerable": True}],
                    [{"reward": 1.0, "answerable": False}],
                ],
            )

        # Missing reward key (must NEVER default to 0.0) and non-finite reward must fail loudly
        with pytest.raises(ValueError, match="missing or non-numeric reward"):
            compute_paired_arm_metrics(
                "abstention_qa_v1",
                [
                    [{"pair_id": "a0", "answerable": True}],
                    [{"reward": 1.0, "pair_id": "a0", "answerable": False}],
                ],
            )
        with pytest.raises(ValueError, match="non-finite reward"):
            compute_paired_arm_metrics(
                "abstention_qa_v1",
                [
                    [{"reward": float("nan"), "pair_id": "a0", "answerable": True}],
                    [{"reward": 1.0, "pair_id": "a0", "answerable": False}],
                ],
            )

        # Also verify compute_metrics surfaces paired cohort errors loudly
        server = _make_server()
        with pytest.raises(ValueError, match="incomplete pairs"):
            server.compute_metrics(
                [
                    [
                        {
                            "reward": 1.0,
                            "task": "perturbation_niah_v1",
                            "eval_type": "ruler2_exact",
                            "match_type": "exact_single",
                            "pair_id": "p0",
                            "perturbation_kind": "none",
                        }
                    ]
                ]
            )

    def test_multi_rollout_independent_extension_skips_wilson_ci(self) -> None:
        server = _make_server()
        tasks = [
            [
                {
                    "reward": 1.0,
                    "task": "temporal_retraction_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                },
                {
                    "reward": 0.0,
                    "task": "temporal_retraction_v1",
                    "eval_type": "ruler2_exact",
                    "match_type": "exact_single",
                },
            ]
        ]
        metrics = server.compute_metrics(tasks)
        assert "temporal_retraction_v1/wilson_ci95_low" not in metrics
        assert "temporal_retraction_v1/n" not in metrics

    def test_compute_paired_arm_metrics_rejects_non_paired_task(self) -> None:
        with pytest.raises(ValueError, match="Unsupported paired extension task"):
            compute_paired_arm_metrics("multihop_chain_v1", [])

    def test_scored_extension_rows_require_explicit_task_and_match_type(self) -> None:
        server = _make_server()

        # 1) Omitting task on a positive-reward ruler2_exact row must fail (even with a valid sibling in the same group)
        with pytest.raises(ValueError, match="missing required explicit task"):
            server.compute_metrics(
                [
                    [
                        {
                            "reward": 1.0,
                            "task": "temporal_retraction_v1",
                            "eval_type": "ruler2_exact",
                            "match_type": "exact_single",
                        },
                        {
                            "reward": 1.0,
                            "eval_type": "ruler2_exact",
                            "match_type": "exact_single",
                        },
                    ]
                ]
            )

        # Standalone positive-reward ruler2_exact row omitting task must also fail
        with pytest.raises(ValueError, match="missing required explicit task"):
            server.compute_metrics([[{"reward": 1.0, "eval_type": "ruler2_exact", "match_type": "exact_single"}]])

        # 2) Omitting match_type on a positive-reward ruler2_exact row must fail (no silent exact_single inference)
        with pytest.raises(ValueError, match="requires explicit match_type='exact_single'"):
            server.compute_metrics([[{"reward": 1.0, "task": "temporal_retraction_v1", "eval_type": "ruler2_exact"}]])

        # Omitting match_type on a zero-reward scored ruler2_exact row must also fail
        with pytest.raises(ValueError, match="requires explicit match_type='exact_single'"):
            server.compute_metrics([[{"reward": 0.0, "task": "temporal_retraction_v1", "eval_type": "ruler2_exact"}]])

        # 3) Positive-reward row omitting all metadata inside an extension group must fail
        with pytest.raises(ValueError, match="missing required explicit task"):
            server.compute_metrics(
                [
                    [
                        {
                            "reward": 1.0,
                            "task": "temporal_retraction_v1",
                            "eval_type": "ruler2_exact",
                            "match_type": "exact_single",
                        },
                        {"reward": 1.0},
                    ]
                ]
            )

        # 4) Identifiable failed zero-reward rollout (never verified) alongside a valid extension rollout succeeds
        metrics = server.compute_metrics(
            [
                [
                    {"reward": 0.0},
                    {
                        "reward": 1.0,
                        "task": "temporal_retraction_v1",
                        "eval_type": "ruler2_exact",
                        "match_type": "exact_single",
                    },
                ]
            ]
        )
        assert "temporal_retraction_v1/pass@1[avg-of-2]/accuracy" in metrics

    @pytest.mark.parametrize("bad_reward", [2.0, -0.5, 0.5, True, float("nan"), float("inf"), float("-inf")])
    def test_paired_arm_metrics_rejects_non_binary_rewards(self, bad_reward: object) -> None:
        with pytest.raises(ValueError):
            compute_paired_arm_metrics(
                "perturbation_niah_v1",
                [
                    [{"reward": bad_reward, "pair_id": "p0", "perturbation_kind": "none"}],
                    [{"reward": 1.0, "pair_id": "p0", "perturbation_kind": "case_fold"}],
                ],
            )
