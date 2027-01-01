# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the ruler2 resources server.

Task fields ride at the row top level; there is no verifier_metadata. Rows are heterogeneous
within one file on the documented in-band discriminator ``eval_type``: soft string-match rows
(eval_type="ruler2") carry ``expected_answer`` as a list of reference strings, multichoice rows
(eval_type="multichoice") carry a bare single-letter string, and opt-in strict exact-match
extension rows (eval_type="ruler2_exact") carry a single expected answer string with
``match_type="exact_single"`` and a required extension ``task`` literal. Hence the discriminated
union; any single strict type for ``expected_answer`` is wrong.

``Ruler2RunRequest`` (app.py) types ``eval_type`` as an open ``str = "ruler2"`` and
``expected_answer`` as ``Any``, while ``verify()`` fails closed with ``ValueError`` on any
unknown ``eval_type`` or mismatched ``(task, eval_type, match_type)`` tuple. Every committed row
carries an explicit ``eval_type`` of one of the documented values, so the union dispatches on the
documented contract; the per-variant ``expected_answer``, ``task``, and ``match_type`` typing
enforces strict cross-route isolation.
"""

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


_RULER2_EXTENSION_SUBTASKS = (
    "perturbation_niah_v1",
    "temporal_retraction_v1",
    "abstention_qa_v1",
    "multihop_chain_v1",
)

Ruler2ExtensionSubtask = Literal[
    "perturbation_niah_v1",
    "temporal_retraction_v1",
    "abstention_qa_v1",
    "multihop_chain_v1",
]


class _Ruler2TaskBase(BaseModel):
    model_config = ConfigDict(extra="allow")

    question: str | None = Field(
        default=None,
        description="Plain prompt text interpolated into the prompt_config template at collation time.",
        json_schema_extra={"consumed_by": ["prompt"]},
    )
    match_type: str = Field(
        default="all",
        description=(
            "Soft string-match dispatch on the eval_type='ruler2' route: 'all' (avg over refs), "
            "'part' (max over refs, Document-N headers stripped), or '2steps' (avg, last paragraph "
            "only). Any other value raises ValueError in verify(). Ignored on the multichoice route."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    task: Optional[str] = Field(
        default=None,
        description=(
            "RULER2 subtask name (e.g. 'mk_niah_basic', 'qa_basic'); not scored — consumed by "
            "compute_metrics() as the per-task subset key and the 12-subtask suite mean."
        ),
        json_schema_extra={"consumed_by": ["metrics"]},
    )
    length: Optional[int] = Field(
        default=None,
        description="Context-length bucket of the row; ride-along only, echoed through the verify response.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    index: int | None = Field(
        default=None,
        description="Zero-based per-subtask sample index emitted by prepare.py; provenance only.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )


class Ruler2StringMatchTaskData(_Ruler2TaskBase):
    """Soft string-match rows: score = match_type aggregation of max(substring, 1 - WER) per ref."""

    eval_type: Literal["ruler2"] = Field(
        default="ruler2",
        description="Route selector: the default soft string-match route.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_answer: List[str] = Field(
        description=(
            "Reference strings the soft string match aggregates over; always a list by construction "
            "in prepare.py (single-answer tasks wrap the answer in a one-element list). Wire type is "
            "Any — verify() defensively wraps a non-list as [str(...)]."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )

    @field_validator("task")
    @classmethod
    def _forbid_extension_task_on_canonical_route(cls, value: str | None) -> str | None:
        if value in _RULER2_EXTENSION_SUBTASKS:
            raise ValueError(
                f"Extension task {value!r} cannot use eval_type='ruler2'; expected eval_type='ruler2_exact'."
            )
        return value

    @field_validator("match_type")
    @classmethod
    def _forbid_exact_single_match_type(cls, value: str) -> str:
        if value == "exact_single":
            raise ValueError("match_type='exact_single' is valid only with eval_type='ruler2_exact'.")
        return value


class Ruler2MultichoiceTaskData(_Ruler2TaskBase):
    """Multichoice rows: exact match of the extracted answer against a single uppercase letter."""

    eval_type: Literal["multichoice"] = Field(
        description="Route selector: exact single-letter match.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_answer: str = Field(
        description=("Gold answer letter (e.g. 'C'); verify() applies str(...).strip().upper(). Wire type is Any."),
        json_schema_extra={"consumed_by": ["verify"]},
    )

    @field_validator("task")
    @classmethod
    def _forbid_extension_task_on_multichoice_route(cls, value: str | None) -> str | None:
        if value in _RULER2_EXTENSION_SUBTASKS:
            raise ValueError(
                f"Extension task {value!r} cannot use eval_type='multichoice'; expected eval_type='ruler2_exact'."
            )
        return value

    @field_validator("match_type")
    @classmethod
    def _forbid_exact_single_match_type(cls, value: str) -> str:
        if value == "exact_single":
            raise ValueError("match_type='exact_single' is valid only with eval_type='ruler2_exact'.")
        return value


class Ruler2ExactSingleTaskData(_Ruler2TaskBase):
    """Opt-in strict single-answer exact-match rows for stress extension tasks."""

    eval_type: Literal["ruler2_exact"] = Field(
        description="Route selector: strict single-answer exact-match route.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    match_type: Literal["exact_single"] = Field(
        default="exact_single",
        description="Strict single-answer match mode required on the eval_type='ruler2_exact' route.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    task: Ruler2ExtensionSubtask = Field(
        description=(
            "Required opt-in extension subtask name (one of the four RULER2 extension tasks); "
            "enforces cross-route isolation from canonical RULER v2 tasks."
        ),
        json_schema_extra={"consumed_by": ["verify", "metrics"]},
    )
    expected_answer: str = Field(
        description="Single gold answer string (or 'NONE' for abstention/retracted cases).",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    extension_suite: str | None = Field(
        default=None,
        description="Version tag identifying the opt-in extension suite that produced this row.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    target_prompt_tokens: int | None = Field(
        default=None,
        description="Target raw question token budget after subtracting template overhead and output reserve.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    actual_prompt_tokens: int | None = Field(
        default=None,
        description="Token count of the raw question text reported by the local tokenizer adapter.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    rendered_input_tokens: int | None = Field(
        default=None,
        description="Token count after rendering the prompt_config template and chat framing.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    max_seq_length: int | None = Field(
        default=None,
        description="Enforced total sequence token ceiling (rendered_input_tokens + reserved_output_tokens).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    reserved_output_tokens: int | None = Field(
        default=None,
        description="Output token reserve deducted from max_seq_length during prompt construction.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    prompt_template_overhead_tokens: int | None = Field(
        default=None,
        description="Measured prompt template and chat-framing overhead in tokens.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    token_delta: int | None = Field(
        default=None,
        description="Difference between rendered_input_tokens and (max_seq_length - reserved_output_tokens).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    realized_token_depth_fractions: list[float] | None = Field(
        default=None,
        description=(
            "Rendered token-offset depth fractions in [0, 1] mapped via fast-tokenizer offset_mapping, "
            "or null when offset_mapping is unavailable."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    realized_char_depth_fractions: list[float] | None = Field(
        default=None,
        description="Measured character-offset depth fractions in [0, 1] for each placed evidence block.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    haystack_source: str | None = Field(
        default=None,
        description="Identifier for the synthetic filler generator used to construct the haystack.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    prompt_sha256: str | None = Field(
        default=None,
        description="Hex SHA-256 digest of the UTF-8 question text for reproducibility auditing.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    tokenizer_fingerprint: dict[str, str] | None = Field(
        default=None,
        description="Deterministic metadata and local config SHA-256 for the tokenizer used in preparation.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    pair_id: str | None = Field(
        default=None,
        description="Shared identifier linking clean/perturbed or answerable/unanswerable row pairs.",
        json_schema_extra={"consumed_by": ["metrics", "provenance"]},
    )
    perturbation_kind: str | None = Field(
        default=None,
        description="Query perturbation transform applied to perturbation_niah_v1 rows.",
        json_schema_extra={"consumed_by": ["metrics", "provenance"]},
    )
    temporal_case: str | None = Field(
        default=None,
        description="Ledger replay scenario label for temporal_retraction_v1 rows.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    answerable: bool | None = Field(
        default=None,
        description="Whether the queried asset has supporting evidence in abstention_qa_v1 rows.",
        json_schema_extra={"consumed_by": ["metrics", "provenance"]},
    )
    hop_count: int | None = Field(
        default=None,
        description="Required directed path length in multihop_chain_v1 rows.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )


TaskData = Annotated[
    Ruler2StringMatchTaskData | Ruler2MultichoiceTaskData | Ruler2ExactSingleTaskData,
    Field(discriminator="eval_type"),
]
