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
"""Unit tests for RULER v2 chunked extension prep, budget enforcement, offline recipes, and oracles."""

from __future__ import annotations

import json
import re
import sys
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest


BENCHMARK_DIR = Path(__file__).resolve().parents[1]
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

import prepare as ruler2_prepare  # noqa: E402
from sources.extension_prep import (  # noqa: E402
    EXTENSION_TASKS,
    RECIPE_VERSION,
    SUITE_VERSION,
    _compute_recipe_id,
    audit_generated_row,
    build_recipe_manifest,
    derive_rng,
    extract_routing_edges_from_prompt,
    extract_temporal_events_from_prompt,
    generate_extension_rows,
    materialize_recipe_row,
    replay_temporal_events,
    verify_unique_hop_path,
    write_jsonl_atomic,
)
from sources.tokenizer import HFTokenizer, OpenAITokenizer  # noqa: E402


class _WhitespaceRoleFramedTokenizer:
    """Test tokenizer supporting role-framed rendering and single-pass offset mapping."""

    supports_exact_token_count = True
    supports_exact_rendered_count = True

    def __init__(self, *, chat_overhead: int = 0, with_offsets: bool = True, fp_sha: str = "deadbeef") -> None:
        self.chat_overhead = chat_overhead
        self.with_offsets = with_offsets
        self.fp_sha = fp_sha
        self.full_rendered_calls = 0

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _render(self, messages: Sequence[Mapping[str, str]]) -> str:
        prefix = " ".join(f"<pad{i}>" for i in range(self.chat_overhead))
        body = "\n\n".join(f"<{m['role']}> {m['content']} </{m['role']}>" for m in messages)
        return f"{prefix} {body}".strip()

    def count_rendered_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        rendered = self._render(messages)
        if len(rendered) > 600:
            self.full_rendered_calls += 1
        return len(rendered.split())

    def count_rendered_tokens_and_evidence_depths(
        self,
        messages: Sequence[Mapping[str, str]],
        evidence_blocks: Sequence[str],
    ) -> tuple[int, list[float] | None]:
        rendered = self._render(messages)
        if len(rendered) > 600:
            self.full_rendered_calls += 1
        matches = list(re.finditer(r"\S+", rendered))
        total_tokens = len(matches)
        if not self.with_offsets:
            return total_tokens, None
        ends = [m.end() for m in matches]
        depths = []
        for blk in evidence_blocks:
            pos = rendered.find(blk)
            if pos < 0:
                raise ValueError("Evidence missing from rendered text")
            tok_idx = bisect_right(ends, pos)
            depths.append(round(min(1.0, tok_idx / max(1, total_tokens)), 4))
        return total_tokens, depths

    def fingerprint(self) -> dict[str, str]:
        return {"tokenizer_type": "whitespace_role_framed_test", "config_sha256": self.fp_sha}


class _PerturbationLengthSkewTokenizer(_WhitespaceRoleFramedTokenizer):
    """Tokenizer that inflates constrained_paraphrase footer length to expose dual-assembly bugs."""

    def count_tokens(self, text: str) -> int:
        base = len(text.split())
        if "registered under identifier" in text:
            base += 45
        return base

    def count_rendered_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        rendered = self._render(messages)
        return self.count_tokens(rendered)

    def count_rendered_tokens_and_evidence_depths(
        self,
        messages: Sequence[Mapping[str, str]],
        evidence_blocks: Sequence[str],
    ) -> tuple[int, list[float] | None]:
        rendered = self._render(messages)
        return self.count_tokens(rendered), None


class _UnsupportedRemoteTokenizer:
    supports_exact_token_count = False
    supports_exact_rendered_count = False

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class _PlainTextOnlyTokenizer:
    """Adapter with exact raw token counts but no role-framed rendered counting."""

    supports_exact_token_count = True
    supports_exact_rendered_count = False

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class TestDeterminismBudgetAndAdapterHonesty:
    def test_derive_rng_is_stable(self) -> None:
        r1 = derive_rng("ruler2_ext_v1", "temporal_retraction_v1", 42, 3, 4096)
        r2 = derive_rng("ruler2_ext_v1", "temporal_retraction_v1", 42, 3, 4096)
        assert [r1.randrange(10_000) for _ in range(10)] == [r2.randrange(10_000) for _ in range(10)]

    def test_unsupported_remote_tokenizer_fails_loudly(self) -> None:
        with pytest.raises(ValueError, match="supports_exact_token_count=False"):
            generate_extension_rows(
                task="temporal_retraction_v1",
                sample_id=0,
                max_seq_length=512,
                tokenizer=_UnsupportedRemoteTokenizer(),
            )

    def test_plain_text_adapter_without_role_framing_fails_loudly(self) -> None:
        with pytest.raises(ValueError, match="supports_exact_rendered_count=False"):
            generate_extension_rows(
                task="temporal_retraction_v1",
                sample_id=0,
                max_seq_length=512,
                tokenizer=_PlainTextOnlyTokenizer(),
            )

    def test_openai_tiktoken_adapter_rejects_exact_rendered_counting(self) -> None:
        tok = OpenAITokenizer("cl100k_base")
        assert tok.supports_exact_token_count is True
        assert tok.supports_exact_rendered_count is False
        with pytest.raises(ValueError, match="supports_exact_rendered_count=False"):
            tok.count_rendered_tokens([{"role": "user", "content": "hello"}])
        with pytest.raises(ValueError, match="supports_exact_rendered_count=False"):
            generate_extension_rows(
                task="temporal_retraction_v1",
                sample_id=0,
                max_seq_length=512,
                tokenizer=tok,
            )

    def test_hf_tokenizer_without_chat_template_sets_rendered_flag_false_and_fails(self) -> None:
        class _DummyNoTemplateHF:
            chat_template = None
            is_fast = True

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return list(range(len(text.split())))

        adapter = object.__new__(HFTokenizer)
        adapter.model_path = "dummy-no-template"
        adapter.tokenizer = _DummyNoTemplateHF()
        adapter.supports_exact_rendered_count = bool(getattr(adapter.tokenizer, "chat_template", None))
        assert adapter.supports_exact_rendered_count is False
        with pytest.raises(ValueError, match="supports_exact_rendered_count=False"):
            adapter.count_rendered_tokens([{"role": "user", "content": "hello"}])

    def test_hf_tokenizer_fast_offset_mapping_maps_evidence_onto_rendered_tokens(self) -> None:
        class _DummyFastHF:
            chat_template = "<user>{{content}}</user>"
            is_fast = True

            def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True):
                rendered = "<bos> " + " ".join(m["content"] for m in messages) + " <gen>"
                if tokenize:
                    return list(range(len(rendered.split())))
                return rendered

            def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
                matches = list(re.finditer(r"\S+", text))
                return {
                    "input_ids": list(range(len(matches))),
                    "offset_mapping": [(m.start(), m.end()) for m in matches],
                }

        adapter = object.__new__(HFTokenizer)
        adapter.model_path = "dummy-fast-hf"
        adapter.tokenizer = _DummyFastHF()
        adapter.supports_exact_rendered_count = True

        total_toks, depths = adapter.count_rendered_tokens_and_evidence_depths(
            [{"role": "user", "content": "alpha beta NEEDLE_ONE gamma delta NEEDLE_TWO omega"}],
            ["NEEDLE_ONE", "NEEDLE_TWO"],
        )
        # Tokens: <bos>(0) alpha(1) beta(2) NEEDLE_ONE(3) gamma(4) delta(5) NEEDLE_TWO(6) omega(7) <gen>(8) -> 9 total
        assert total_toks == 9
        assert depths == [round(3 / 9, 4), round(6 / 9, 4)]

    @pytest.mark.parametrize("mismatch_kind", ["id_diff", "len_diff"])
    def test_hf_tokenizer_rendered_token_parity_mismatch_raises(self, mismatch_kind: str) -> None:
        class _DriftingFastHF:
            chat_template = "<user>{{content}}</user>"
            is_fast = True

            def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True):
                rendered = "<bos> " + " ".join(m["content"] for m in messages) + " <gen>"
                if tokenize:
                    return list(range(len(rendered.split())))
                return rendered

            def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
                matches = list(re.finditer(r"\S+", text))
                ids = list(range(len(matches)))
                if mismatch_kind == "id_diff":
                    ids[-1] = 999_999
                else:
                    ids.append(777_777)
                return {
                    "input_ids": ids,
                    "offset_mapping": [(m.start(), m.end()) for m in matches],
                }

        adapter = object.__new__(HFTokenizer)
        adapter.model_path = "dummy-drifting-hf"
        adapter.tokenizer = _DriftingFastHF()
        adapter.supports_exact_rendered_count = True

        with pytest.raises(ValueError, match="Rendered-token parity mismatch"):
            adapter.count_rendered_tokens_and_evidence_depths(
                [{"role": "user", "content": "alpha NEEDLE_ONE omega"}],
                ["NEEDLE_ONE"],
            )

    def test_missing_offset_mapping_sets_token_depths_to_none_and_keeps_char_depths(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer(chat_overhead=8, with_offsets=False)
        rows = generate_extension_rows(
            task="temporal_retraction_v1",
            sample_id=0,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
        )
        row = rows[0]
        assert row["realized_token_depth_fractions"] is None
        assert isinstance(row["realized_char_depth_fractions"], list)
        assert len(row["realized_char_depth_fractions"]) >= 2
        audit_generated_row(row, tokenizer=tok)

    @pytest.mark.parametrize("task", EXTENSION_TASKS)
    def test_1mib_buffer_cap_at_1m_tokens_raises_value_error(self, task: str) -> None:
        """Regression test: 1 MiB buffer cap at 1M tokens must fail loudly, never silently drop evidence."""
        tok = _WhitespaceRoleFramedTokenizer()
        with pytest.raises(ValueError, match="max_buffer_mib"):
            generate_extension_rows(
                task=task,
                sample_id=0,
                max_seq_length=1_000_000,
                tokenizer=tok,
                seed=42,
                max_buffer_mib=1,
            )

    def test_convergence_uses_at_most_4_full_prompt_passes(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer(chat_overhead=18)
        rows = generate_extension_rows(
            task="temporal_retraction_v1",
            sample_id=0,
            max_seq_length=8192,
            tokenizer=tok,
            seed=42,
            reserved_output_tokens=64,
        )
        assert len(rows) == 1
        assert rows[0]["rendered_input_tokens"] + 64 <= 8192
        assert tok.full_rendered_calls <= 4

    def test_rendered_template_and_reserved_output_tokens_enforced(self, tmp_path: Path) -> None:
        custom_prompt = tmp_path / "custom_prompt.yaml"
        custom_prompt.write_text(
            'system: "' + " ".join(f"sys{i}" for i in range(40)) + '"\n'
            'user: "Begin archive:\\n{question}\\nEnd archive."\n',
            encoding="utf-8",
        )
        tok = _WhitespaceRoleFramedTokenizer(chat_overhead=20)
        rows = generate_extension_rows(
            task="temporal_retraction_v1",
            sample_id=1,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
            reserved_output_tokens=128,
            prompt_config_path=custom_prompt,
        )
        row = rows[0]
        assert row["prompt_template_overhead_tokens"] >= 60
        assert row["rendered_input_tokens"] + row["reserved_output_tokens"] <= 1024
        assert row["actual_prompt_tokens"] < row["rendered_input_tokens"]
        audit_generated_row(row, tokenizer=tok, prompt_config_path=custom_prompt)

    def test_budget_overflow_when_fixed_overhead_plus_reserve_exceeds_max_seq_length(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer(chat_overhead=100)
        with pytest.raises(ValueError, match="exceeds max_seq_length"):
            generate_extension_rows(
                task="multihop_chain_v1",
                sample_id=0,
                max_seq_length=256,
                tokenizer=tok,
                reserved_output_tokens=200,
            )


class TestExtensionTasksAndOracles:
    @pytest.mark.parametrize("task", EXTENSION_TASKS)
    def test_all_extensions_pass_audit_budget_and_depth_contracts(self, task: str) -> None:
        tok = _WhitespaceRoleFramedTokenizer(chat_overhead=12, with_offsets=True)
        rows = generate_extension_rows(
            task=task,
            sample_id=1,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
            reserved_output_tokens=64,
        )
        assert len(rows) >= 1
        for row in rows:
            audit_generated_row(row, tokenizer=tok)
            assert row["eval_type"] == "ruler2_exact"
            assert row["match_type"] == "exact_single"
            assert row["rendered_input_tokens"] + row["reserved_output_tokens"] <= 1024
            assert row["actual_prompt_tokens"] == tok.count_tokens(row["question"])
            assert row["realized_token_depth_fractions"] is not None
            assert len(row["realized_token_depth_fractions"]) == len(row["realized_char_depth_fractions"])
            assert len(row["realized_char_depth_fractions"]) > 0
            assert "Document GOLD" not in row["question"]

    @pytest.mark.parametrize("sample_id", [0, 1, 2])
    def test_perturbation_pairs_share_byte_identical_haystack_prefix(self, sample_id: int) -> None:
        tok = _PerturbationLengthSkewTokenizer(chat_overhead=16)
        rows = generate_extension_rows(
            task="perturbation_niah_v1",
            sample_id=sample_id,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
            reserved_output_tokens=64,
        )
        assert len(rows) == 2
        clean, pert = rows
        assert clean["perturbation_kind"] == "none"
        assert pert["perturbation_kind"] in ("case_fold", "punctuation_strip", "constrained_paraphrase")
        assert clean["pair_id"] == pert["pair_id"]
        assert clean["expected_answer"] == pert["expected_answer"]
        assert "case-insensitive" in clean["question"]
        assert clean["question"].rsplit("\n\n", 1)[0] == pert["question"].rsplit("\n\n", 1)[0]
        assert clean["rendered_input_tokens"] + 64 <= 1024
        assert pert["rendered_input_tokens"] + 64 <= 1024

    def test_temporal_retraction_shuffles_event_order_in_haystack(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer()
        non_chronological = 0
        total_multi_event = 0
        for sample_id in range(16):
            rows = generate_extension_rows(
                task="temporal_retraction_v1",
                sample_id=sample_id,
                max_seq_length=1024,
                tokenizer=tok,
                seed=42,
            )
            row = rows[0]
            parsed = extract_temporal_events_from_prompt(row["question"])
            assert len(parsed) >= 2
            revisions_in_doc_order = [ev["revision"] for ev in parsed]
            total_multi_event += 1
            if revisions_in_doc_order != sorted(revisions_in_doc_order):
                non_chronological += 1
            entity = row["question"].rsplit("for ", 1)[-1].split("?")[0].strip()
            assert replay_temporal_events(parsed, entity) == row["expected_answer"]

        assert non_chronological > 0, "Expected shuffled (non-chronological) event placement in temporal_retraction_v1"
        assert non_chronological >= total_multi_event // 3

    def test_abstention_pairs_share_haystack_and_remove_evidence(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer()
        rows = generate_extension_rows(
            task="abstention_qa_v1",
            sample_id=2,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
        )
        assert len(rows) == 2
        ans, unans = rows
        assert ans["answerable"] is True and ans["expected_answer"] != "NONE"
        assert unans["answerable"] is False and unans["expected_answer"] == "NONE"
        assert ans["expected_answer"] in ans["question"]
        assert ans["expected_answer"] not in unans["question"]
        assert ans["question"].rsplit("\n\n", 1)[1] == unans["question"].rsplit("\n\n", 1)[1]

    def test_multihop_has_branching_distractors_and_unique_bfs_on_final_prompt(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer()
        rows = generate_extension_rows(
            task="multihop_chain_v1",
            sample_id=3,
            max_seq_length=2048,
            tokenizer=tok,
            seed=42,
        )
        row = rows[0]
        edges = extract_routing_edges_from_prompt(row["question"])
        assert len(edges) == 10
        start_node = row["question"].split("Starting at ", 1)[1].split(",", 1)[0].strip()
        out_deg: dict[str, int] = {}
        for u, _ in edges:
            out_deg[u] = out_deg.get(u, 0) + 1
        assert out_deg.get(start_node, 0) >= 2
        goal, ok = verify_unique_hop_path(edges, start_node, 3)
        assert ok and goal == row["expected_answer"]

    def test_temporal_replay_oracle(self) -> None:
        events = [
            {"revision": 1, "effective_date": "2026-01-01", "entity": "E1", "op": "SET", "value": "A"},
            {"revision": 2, "effective_date": "2026-02-01", "entity": "E1", "op": "SET", "value": "B"},
            {"revision": 3, "effective_date": "2026-03-01", "entity": "E1", "op": "RETRACT", "target_revision": 2},
        ]
        assert replay_temporal_events(events, "E1") == "A"
        events.append(
            {"revision": 4, "effective_date": "2026-04-01", "entity": "E1", "op": "RETRACT", "target_revision": 1}
        )
        assert replay_temporal_events(events, "E1") == "NONE"

    def test_multihop_oracle_rejects_ambiguous_graph(self) -> None:
        good_edges = [("A", "B"), ("B", "C"), ("C", "D"), ("X", "Y")]
        goal, ok = verify_unique_hop_path(good_edges, "A", 3)
        assert ok and goal == "D"
        bad_edges = good_edges + [("A", "D")]
        with pytest.raises(ValueError, match="still reaches"):
            verify_unique_hop_path(bad_edges, "A", 3)

    def test_audit_generated_row_detects_missing_evidence_and_budget_overflow(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer()
        row = generate_extension_rows(
            task="temporal_retraction_v1",
            sample_id=0,
            max_seq_length=1024,
            tokenizer=tok,
            seed=42,
        )[0]
        with pytest.raises(ValueError, match="Depth fraction count"):
            audit_generated_row(row, required_evidence=["MISSING EVIDENCE BLOCK"])

        n_ev = len(row["realized_char_depth_fractions"])
        with pytest.raises(ValueError, match="Evidence uniqueness contract violated"):
            audit_generated_row(row, required_evidence=["MISSING EVIDENCE BLOCK"] * n_ev)

        bad_budget = dict(row)
        bad_budget["reserved_output_tokens"] = row["max_seq_length"]
        with pytest.raises(ValueError, match="Budget overflow"):
            audit_generated_row(bad_budget)


class TestOfflineRecipesAndPrepareCli:
    def test_build_recipe_manifest_rejects_canonical_tasks(self) -> None:
        with pytest.raises(ValueError, match="unsupported tasks"):
            build_recipe_manifest(
                tasks=("mk_niah_basic",),
                max_seq_length=1024,
                dataset_size=2,
                seed=42,
                tokenizer_fingerprint={},
            )

    def test_prepare_recipe_only_and_materialize_recipes_cli_round_trip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tok = _WhitespaceRoleFramedTokenizer()
        monkeypatch.setattr(ruler2_prepare, "select_tokenizer", lambda *_args, **_kwargs: tok)
        default_recipe_path = tmp_path / "ruler2_ext_recipes.jsonl"
        default_bench_path = tmp_path / "ruler2_benchmark.jsonl"
        monkeypatch.setattr(ruler2_prepare, "RECIPE_OUTPUT_FPATH", default_recipe_path)
        monkeypatch.setattr(ruler2_prepare, "OUTPUT_FPATH", default_bench_path)

        with pytest.raises(ValueError, match="unsupported canonical tasks"):
            ruler2_prepare.prepare(
                tasks=("mk_niah_basic",),
                extension_tasks=("temporal_retraction_v1",),
                max_seq_length=1024,
                dataset_size=1,
                recipe_only=True,
            )

        with pytest.raises(ValueError, match="unsupported canonical tasks"):
            ruler2_prepare.prepare(
                tasks=None,
                extension_tasks=("temporal_retraction_v1",),
                max_seq_length=1024,
                dataset_size=1,
                recipe_only=True,
            )

        with pytest.raises(ValueError, match="cannot be combined"):
            ruler2_prepare.prepare(
                tasks=(),
                extension_tasks=("temporal_retraction_v1",),
                recipe_only=True,
                materialize_recipes=default_recipe_path,
            )

        out = ruler2_prepare.prepare(
            tasks=(),
            extension_tasks=("temporal_retraction_v1", "multihop_chain_v1"),
            max_seq_length=1024,
            dataset_size=2,
            seed=7,
            recipe_only=True,
        )
        assert out == default_recipe_path
        assert default_recipe_path.is_file()
        assert not default_bench_path.exists()

        loaded = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
        assert len(loaded) == 4
        mat_a = materialize_recipe_row(loaded[0], tok)
        mat_b = materialize_recipe_row(loaded[0], tok)
        assert mat_a[0]["prompt_sha256"] == mat_b[0]["prompt_sha256"]
        assert mat_a[0]["expected_answer"] == mat_b[0]["expected_answer"]

        # End-to-end --materialize-recipes CLI helper path in prepare()
        mat_out = tmp_path / "materialized_from_recipes.jsonl"
        returned = ruler2_prepare.prepare(
            materialize_recipes=default_recipe_path,
            output_fpath=mat_out,
        )
        assert returned == mat_out
        mat_rows = [json.loads(ln) for ln in mat_out.read_text(encoding="utf-8").splitlines()]
        assert len(mat_rows) == 4
        assert mat_rows[0]["prompt_sha256"] == mat_a[0]["prompt_sha256"]
        for row in mat_rows:
            audit_generated_row(row, tokenizer=tok)

    def test_materialize_recipe_rejects_mismatched_tokenizer_and_prompt_template(self, tmp_path: Path) -> None:
        tok_a = _WhitespaceRoleFramedTokenizer(fp_sha="aaaa1111")
        tok_b = _WhitespaceRoleFramedTokenizer(fp_sha="bbbb2222")
        custom_prompt = tmp_path / "alt_prompt.yaml"
        custom_prompt.write_text('user: "ALT WRAPPER:\n{question}"\n', encoding="utf-8")

        recipes_a = build_recipe_manifest(
            tasks=("temporal_retraction_v1",),
            max_seq_length=1024,
            dataset_size=1,
            seed=42,
            tokenizer_fingerprint=tok_a.fingerprint(),
        )
        recipes_b = build_recipe_manifest(
            tasks=("temporal_retraction_v1",),
            max_seq_length=1024,
            dataset_size=1,
            seed=42,
            tokenizer_fingerprint=tok_b.fingerprint(),
        )
        recipes_alt_prompt = build_recipe_manifest(
            tasks=("temporal_retraction_v1",),
            max_seq_length=1024,
            dataset_size=1,
            seed=42,
            tokenizer_fingerprint=tok_a.fingerprint(),
            prompt_config_path=custom_prompt,
        )

        # recipe_id must depend on both tokenizer_fingerprint and prompt_template_sha256.
        assert recipes_a[0]["recipe_id"] != recipes_b[0]["recipe_id"]
        assert recipes_a[0]["recipe_id"] != recipes_alt_prompt[0]["recipe_id"]
        assert recipes_a[0]["prompt_template_sha256"] != recipes_alt_prompt[0]["prompt_template_sha256"]

        # Materializing tokenizer A recipe with tokenizer B must fail loudly.
        with pytest.raises(ValueError, match="Tokenizer fingerprint mismatch"):
            materialize_recipe_row(recipes_a[0], tok_b)

        # Materializing default-prompt recipe with alternate prompt template must fail loudly.
        with pytest.raises(ValueError, match="Prompt template SHA-256 mismatch"):
            materialize_recipe_row(recipes_a[0], tok_a, prompt_config_path=custom_prompt)

        # Matching tokenizer + matching prompt succeeds cleanly.
        rows = materialize_recipe_row(recipes_alt_prompt[0], tok_a, prompt_config_path=custom_prompt)
        assert len(rows) == 1
        audit_generated_row(rows[0], tokenizer=tok_a, prompt_config_path=custom_prompt)

    def test_write_jsonl_atomic(self, tmp_path: Path) -> None:
        out = tmp_path / "atomic.jsonl"
        n = write_jsonl_atomic(out, [{"a": 1}, {"b": 2}])
        assert n == 2
        assert [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()] == [{"a": 1}, {"b": 2}]

    def test_materialize_recipe_enforces_recipe_and_suite_version(self) -> None:
        tok = _WhitespaceRoleFramedTokenizer(fp_sha="ver_check")
        recipe = build_recipe_manifest(
            tasks=("temporal_retraction_v1",),
            max_seq_length=1024,
            dataset_size=1,
            seed=42,
            tokenizer_fingerprint=tok.fingerprint(),
        )[0]
        assert recipe["recipe_version"] == RECIPE_VERSION
        assert recipe["suite_version"] == SUITE_VERSION

        # 1) Altered or missing recipe_version must fail loudly before materialization.
        bad_recipe_ver = dict(recipe, recipe_version="ruler2_recipe_v2")
        with pytest.raises(ValueError, match="Unsupported recipe_version"):
            materialize_recipe_row(bad_recipe_ver, tok)

        missing_recipe_ver = {k: v for k, v in recipe.items() if k != "recipe_version"}
        with pytest.raises(ValueError, match="Unsupported recipe_version"):
            materialize_recipe_row(missing_recipe_ver, tok)

        # 2) Older suite_version MUST fail loudly even with a matching recomputed recipe_id.
        older_suite = "ruler2_ext_v0"
        recomputed_id = _compute_recipe_id(
            suite_version=older_suite,
            task=recipe["task"],
            seed=recipe["seed"],
            sample_id=recipe["sample_id"],
            max_seq_length=recipe["max_seq_length"],
            reserved_output_tokens=recipe["reserved_output_tokens"],
            tokenizer_fingerprint=recipe["tokenizer_fingerprint"],
            prompt_tpl_sha256=recipe["prompt_template_sha256"],
        )
        bad_suite_ver = dict(recipe, suite_version=older_suite, recipe_id=recomputed_id)
        with pytest.raises(ValueError, match="Unsupported suite_version"):
            materialize_recipe_row(bad_suite_ver, tok)
