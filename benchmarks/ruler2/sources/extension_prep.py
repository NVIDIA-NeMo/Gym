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
"""Chunked prompt assembly, offline compact recipes, and opt-in stress extensions for RULER v2.

Designed for opt-in exact-scored extension tasks across short through ultra-long
context budgets (16K through 16M tokens).

Scope and invariants:
- Default canonical 12-task preparation in ``benchmarks/ruler2/prepare.py`` is
  untouched unless opt-in flags are passed.
- Per-sample RNG streams are derived from SHA-256 digests of
  ``(suite_version, task, seed, sample_id, max_seq_length, stream)`` so outputs
  are independent of ``PYTHONHASHSEED``.
- Adapter-reported rendered token budgets require a local tokenizer advertising
  both ``supports_exact_token_count = True`` and ``supports_exact_rendered_count = True``
  (for example, ``HFTokenizer`` with a ``chat_template``). Tokenizers without
  role-framed rendering (such as ``OpenAITokenizer`` tiktoken plain-text joins,
  template-less HF tokenizers, or ``GeminiTokenizer``) fail loudly with ``ValueError``.
- Exact token counting allocates the prompt's token-ID list in memory during
  verification; chunked assembly and at most four convergence passes avoid
  repeated full-prompt re-tokenization, while ``--recipe-only`` stores KiB-scale
  offline manifests that materialize into Gym JSONL on demand via
  ``--materialize-recipes`` or ``materialize_recipe_row()``.
- Prompt construction enforces ``rendered_input_tokens + reserved_output_tokens
  <= max_seq_length``, accounting for ``benchmarks/ruler2/prompts/default.yaml``
  (or caller-specified ``prompt_config``) and chat-template framing.
- ``realized_token_depth_fractions`` is computed from one rendered
  offset-mapping tokenization (verified against a direct chat-template
  tokenization for parity) using ``return_offsets_mapping=True`` on fast HF
  tokenizers, and
  set cleanly to ``None`` (preserving ``realized_char_depth_fractions``) whenever
  ``offset_mapping`` is unavailable.
- Exceeding ``max_buffer_mib``, dropping evidence, or failing an independent
  oracle check raises ``ValueError`` loudly (never silently truncates).
- Opt-in stress tasks live strictly outside the 12 canonical ``ruler2``
  sub-tasks and route to ``eval_type="ruler2_exact"`` /
  ``match_type="exact_single"``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


SUITE_VERSION = "ruler2_ext_v1"
RECIPE_VERSION = "ruler2_recipe_v1"
DEFAULT_RESERVED_OUTPUT_TOKENS = 64
DEFAULT_PROMPT_CONFIG = Path(__file__).resolve().parents[1] / "prompts" / "default.yaml"
_CHUNK_DOCS = 256
_MAX_CONVERGENCE_PASSES = 4

# Opt-in harder extension tasks (strictly excluded from canonical 12-task ruler2_suite_avg).
EXTENSION_TASKS: tuple[str, ...] = (
    "perturbation_niah_v1",
    "temporal_retraction_v1",
    "abstention_qa_v1",
    "multihop_chain_v1",
)

EXTENSION_TASK_TO_ROUTING: dict[str, tuple[str, str]] = {
    "perturbation_niah_v1": ("ruler2_exact", "exact_single"),
    "temporal_retraction_v1": ("ruler2_exact", "exact_single"),
    "abstention_qa_v1": ("ruler2_exact", "exact_single"),
    "multihop_chain_v1": ("ruler2_exact", "exact_single"),
}

# Selected nominal scaling rungs (16K through 16M) plus the published 1,000,000-token point.
DEFAULT_EVAL_RUNG_GRID: tuple[int, ...] = (
    16_384,
    65_536,
    131_072,
    262_144,
    524_288,
    1_000_000,
    1_048_576,
    2_097_152,
    4_194_304,
    8_388_608,
    16_777_216,
)

# Neutral procedural filler vocabulary (explicitly labeled as synthetic filler;
# does not claim natural-document diversity).
_FILLER_TOPICS: tuple[str, ...] = (
    "logistics",
    "hydrology",
    "cartography",
    "metallurgy",
    "acoustics",
    "botany",
    "astronomy",
    "geology",
    "typography",
    "optics",
    "climatology",
    "oceanography",
    "navigation",
    "archival",
    "mineralogy",
    "telemetry",
)
_FILLER_VERBS: tuple[str, ...] = (
    "recorded",
    "cataloged",
    "measured",
    "verified",
    "archived",
    "inspected",
    "calibrated",
    "indexed",
    "surveyed",
    "summarized",
)
_FILLER_REGIONS: tuple[str, ...] = (
    "northern basin",
    "coastal ridge",
    "eastern plateau",
    "highland valley",
    "western terrace",
    "central corridor",
    "alpine shelf",
    "southern delta",
)

_ROUTING_LINK_RE = re.compile(r"Routing Link: (NODE-\d+) forwards directly to (NODE-\d+)\.")
_LEDGER_SET_RE = re.compile(
    r"Ledger Entry \[Revision (\d+) \| Effective (\d{4}-\d{2}-\d{2})\]: SET (ENT-\d+) = (CODE-\d+)\."
)
_LEDGER_RETRACT_RE = re.compile(
    r"Ledger Entry \[Revision (\d+) \| Effective (\d{4}-\d{2}-\d{2})\]: RETRACT (ENT-\d+) \(cancels Revision (\d+)\)\."
)


def derive_rng(
    suite_version: str,
    task: str,
    seed: int,
    sample_id: int,
    max_seq_length: int,
    stream: str = "main",
) -> random.Random:
    """Return a deterministic RNG seeded via SHA-256 (independent of PYTHONHASHSEED)."""
    material = f"{suite_version}|{task}|{seed}|{sample_id}|{max_seq_length}|{stream}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def load_prompt_template(prompt_config_path: Path | None = None) -> tuple[str | None, str]:
    """Load ``(system_template, user_template)`` from a Gym prompt_config YAML file."""
    path = Path(prompt_config_path) if prompt_config_path is not None else DEFAULT_PROMPT_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"Prompt config not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    try:
        import yaml
    except ImportError as exc:
        # Minimal fallback solely for the default `user: "{question}"` file when PyYAML is absent.
        non_comment = [ln.strip() for ln in raw_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if non_comment == ['user: "{question}"'] or non_comment == ["user: '{question}'"]:
            return None, "{question}"
        raise RuntimeError(f"PyYAML is required to parse custom prompt config {path}") from exc

    data = yaml.safe_load(raw_text)
    if not isinstance(data, Mapping) or "user" not in data or not isinstance(data["user"], str):
        raise ValueError(f"Prompt config {path} must define a string 'user' template")
    system_tpl = data.get("system")
    if system_tpl is not None and not isinstance(system_tpl, str):
        raise ValueError(f"Prompt config {path} 'system' field must be a string or null")
    return system_tpl, data["user"]


def render_prompt_messages(
    question: str,
    prompt_config_path: Path | None = None,
) -> list[dict[str, str]]:
    """Render a row's ``question`` through the prompt_config YAML into Responses API messages."""
    system_tpl, user_tpl = load_prompt_template(prompt_config_path)
    row_map = {"question": question}
    messages: list[dict[str, str]] = []
    if system_tpl is not None:
        messages.append({"role": "system", "content": system_tpl.format_map(row_map)})
    messages.append({"role": "user", "content": user_tpl.format_map(row_map)})
    return messages


def _synthetic_filler_doc(doc_num: int, rng: random.Random) -> str:
    """Generate a unique neutral synthetic document with no leaked gold markers."""
    topic = _FILLER_TOPICS[rng.randrange(len(_FILLER_TOPICS))]
    verb = _FILLER_VERBS[rng.randrange(len(_FILLER_VERBS))]
    region = _FILLER_REGIONS[rng.randrange(len(_FILLER_REGIONS))]
    batch_code = f"LOG-{doc_num:07d}-{rng.randrange(1000, 9999)}"
    s1 = f"Document {doc_num}: Field report {batch_code} covers routine {topic} notes collected across the {region}."
    s2 = (
        f"Observers {verb} baseline readings across sector {rng.randrange(10, 99)} "
        f"with ambient index {rng.randrange(100, 999)} and stability flag nominal."
    )
    s3 = (
        f"No unresolved anomalies were logged during inspection cycle {rng.randrange(1, 52)} "
        f"for station {rng.randrange(1000, 9999)}."
    )
    return f"{s1} {s2} {s3}"


def _sample_depth_fractions(n_items: int, rng: random.Random) -> list[float]:
    """Sample stratified depths spanning beginning, middle, and end in [0.02, 0.98]."""
    if n_items <= 0:
        return []
    if n_items == 1:
        return [round(rng.uniform(0.05, 0.95), 4)]
    bins = [(i / n_items, (i + 1) / n_items) for i in range(n_items)]
    depths = [round(rng.uniform(max(0.02, lo), min(0.98, hi)), 4) for lo, hi in bins]
    return sorted(depths)


def _require_exact_tokenizer(tokenizer: Any) -> None:
    if not getattr(tokenizer, "supports_exact_token_count", False):
        raise ValueError(
            f"Tokenizer {type(tokenizer).__name__} does not support exact local token counting "
            "(supports_exact_token_count=False). Use a pinned local HF tokenizer."
        )


def _require_exact_rendered_tokenizer(tokenizer: Any) -> None:
    _require_exact_tokenizer(tokenizer)
    if not getattr(tokenizer, "supports_exact_rendered_count", False):
        raise ValueError(
            f"Tokenizer {type(tokenizer).__name__} does not support role-framed exact rendered token counting "
            "(supports_exact_rendered_count=False). Use an HFTokenizer with a chat_template."
        )


def _count_tokens_exact(tokenizer: Any, text: str) -> int:
    _require_exact_tokenizer(tokenizer)
    if hasattr(tokenizer, "count_tokens"):
        return int(tokenizer.count_tokens(text))
    return len(tokenizer.text_to_tokens(text))


def _count_rendered_tokens_exact(
    tokenizer: Any,
    question: str,
    prompt_config_path: Path | None = None,
) -> int:
    _require_exact_rendered_tokenizer(tokenizer)
    messages = render_prompt_messages(question, prompt_config_path)
    if not hasattr(tokenizer, "count_rendered_tokens"):
        raise ValueError(
            f"Tokenizer {type(tokenizer).__name__} declares supports_exact_rendered_count=True "
            "but does not implement count_rendered_tokens(messages)."
        )
    return int(tokenizer.count_rendered_tokens(messages))


def _count_rendered_tokens_and_depths(
    tokenizer: Any,
    question: str,
    ordered_evidence: Sequence[str],
    prompt_config_path: Path | None = None,
) -> tuple[int, list[float] | None]:
    """Count rendered tokens and map evidence blocks onto rendered token indices in a single pass.

    Returns ``(rendered_tokens, tok_depths)`` where ``tok_depths`` is computed from
    ``offset_mapping`` on fast tokenizers, or ``None`` when ``offset_mapping`` is unavailable.
    """
    _require_exact_rendered_tokenizer(tokenizer)
    messages = render_prompt_messages(question, prompt_config_path)
    if hasattr(tokenizer, "count_rendered_tokens_and_evidence_depths"):
        total_toks, depths = tokenizer.count_rendered_tokens_and_evidence_depths(messages, ordered_evidence)
        return int(total_toks), (list(depths) if depths is not None else None)
    return _count_rendered_tokens_exact(tokenizer, question, prompt_config_path), None


def _measure_char_depths(
    parts: Sequence[str],
    ev_part_indices: Sequence[int],
    prompt: str,
) -> list[float]:
    """Compute exact character-offset depth fractions in [0, 1] for each placed evidence block."""
    ev_char_offsets: list[int] = []
    ev_idx_set = set(ev_part_indices)
    cursor = 0
    for idx, part in enumerate(parts):
        if idx in ev_idx_set:
            ev_char_offsets.append(cursor)
        cursor += len(part) + 2
    prompt_len_chars = max(1, len(prompt))
    return [round(min(1.0, off / prompt_len_chars), 4) for off in ev_char_offsets]


def _assemble_chunked_haystack(
    *,
    header: str,
    footer: str,
    evidence_blocks: Sequence[tuple[float, str]],
    max_seq_length: int,
    reserved_output_tokens: int,
    tokenizer: Any,
    rng: random.Random,
    max_buffer_mib: int = 256,
    doc_id_start: int = 100_000,
    prompt_config_path: Path | None = None,
    budget_footer: str | None = None,
    extra_fixed_token_margin: int = 0,
) -> tuple[list[str], list[int], str, dict[str, Any]]:
    """Assemble a neutral haystack with placed evidence via chunked token accounting.

    Guarantees:
    - Raises ``ValueError`` loudly if ``max_buffer_mib`` would be exceeded (never truncates
      or drops evidence).
    - Uses chunked filler token accounting plus bounded proportional/binary convergence
      (at most four full-prompt rendered count passes).
    - Enforces ``rendered_input_tokens + reserved_output_tokens <= max_seq_length`` across
      the rendered ``prompt_config`` template and chat framing.
    """
    if max_seq_length < 256:
        raise ValueError(f"max_seq_length must be >= 256, got {max_seq_length}")
    if reserved_output_tokens < 0:
        raise ValueError(f"reserved_output_tokens must be >= 0, got {reserved_output_tokens}")
    if max_buffer_mib <= 0:
        raise ValueError(f"max_buffer_mib must be > 0, got {max_buffer_mib}")
    if extra_fixed_token_margin < 0:
        raise ValueError(f"extra_fixed_token_margin must be >= 0, got {extra_fixed_token_margin}")

    max_rendered_input_tokens = max_seq_length - reserved_output_tokens
    if max_rendered_input_tokens <= 0:
        raise ValueError(
            f"reserved_output_tokens ({reserved_output_tokens}) must be strictly less than "
            f"max_seq_length ({max_seq_length})."
        )

    _require_exact_rendered_tokenizer(tokenizer)
    effective_footer = budget_footer if budget_footer is not None else footer
    sorted_ev = sorted(evidence_blocks, key=lambda x: x[0])
    ordered_ev_texts = [blk for _, blk in sorted_ev]

    # Measure prompt_config + chat template overhead on a tiny probe.
    probe = "Probe benchmark content."
    template_overhead = max(
        0,
        _count_rendered_tokens_exact(tokenizer, probe, prompt_config_path) - _count_tokens_exact(tokenizer, probe),
    )

    # Verify minimal prompt (0 filler docs) fits both token budget and byte guard.
    min_prompt = "\n\n".join([header] + ordered_ev_texts + [effective_footer])
    min_rendered = _count_rendered_tokens_exact(tokenizer, min_prompt, prompt_config_path)
    target_limit = max_rendered_input_tokens - extra_fixed_token_margin
    if min_rendered > target_limit:
        raise ValueError(
            f"Fixed prompt + evidence + template ({min_rendered} tokens, margin={extra_fixed_token_margin}) "
            f"+ reserved_output_tokens ({reserved_output_tokens}) exceeds max_seq_length ({max_seq_length})."
        )

    max_bytes = max_buffer_mib * 1024 * 1024
    max_footer_bytes = max(len(footer.encode("utf-8")), len(effective_footer.encode("utf-8")))
    fixed_bytes = (
        len(header.encode("utf-8"))
        + sum(len(blk.encode("utf-8")) + 2 for blk in ordered_ev_texts)
        + max_footer_bytes
        + 2
    )
    if fixed_bytes > max_bytes:
        raise ValueError(
            f"Fixed prompt size ({fixed_bytes / (1024 * 1024):.2f} MiB) exceeds max_buffer_mib={max_buffer_mib} MiB."
        )

    # Calibrate average tokens per synthetic filler document on 16 deterministic docs.
    calib_docs = [
        _synthetic_filler_doc(doc_id_start + i, derive_rng(SUITE_VERSION, "calib", 0, i, 0)) for i in range(16)
    ]
    avg_doc_tokens = max(1.0, _count_tokens_exact(tokenizer, "\n\n".join(calib_docs)) / len(calib_docs))

    remaining_tokens = max(0, target_limit - min_rendered)
    est_filler_docs = max(0, int(remaining_tokens / avg_doc_tokens))

    # Build filler docs with chunked token-table accounting and fail-loud byte guard.
    filler_docs: list[str] = []
    filler_doc_bytes: list[int] = []
    chunk_token_table: list[tuple[int, int]] = []  # (num_docs_in_chunk, tokens_in_chunk)
    filler_bytes = 0
    approx_filler_tokens = 0

    def _append_filler_docs(count: int) -> None:
        nonlocal filler_bytes, approx_filler_tokens
        if count <= 0:
            return
        start_idx = len(filler_docs)
        new_docs: list[str] = []
        for offset in range(count):
            doc = _synthetic_filler_doc(doc_id_start + start_idx + offset, rng)
            doc_b = len(doc.encode("utf-8")) + 2
            if fixed_bytes + filler_bytes + doc_b > max_bytes:
                needed_mib = (fixed_bytes + filler_bytes + doc_b) / (1024 * 1024)
                raise ValueError(
                    f"Assembled prompt exceeds max_buffer_mib={max_buffer_mib} MiB "
                    f"({needed_mib:.2f} MiB > {max_buffer_mib} MiB) for max_seq_length={max_seq_length}. "
                    "Increase --max-buffer-mib or use --recipe-only."
                )
            filler_bytes += doc_b
            filler_docs.append(doc)
            filler_doc_bytes.append(doc_b)
            new_docs.append(doc)

        # Tokenize newly generated filler docs in fixed-size chunks for linear-time accounting.
        for pos in range(0, len(new_docs), _CHUNK_DOCS):
            chunk = new_docs[pos : pos + _CHUNK_DOCS]
            toks = _count_tokens_exact(tokenizer, "\n\n".join(chunk))
            chunk_token_table.append((len(chunk), toks))
            approx_filler_tokens += toks

    _append_filler_docs(est_filler_docs)

    if filler_docs:
        exact_avg_doc_tokens = max(1.0, approx_filler_tokens / len(filler_docs))
    else:
        exact_avg_doc_tokens = avg_doc_tokens

    # One-shot chunk-table adjustment BEFORE entering full-prompt verification.
    n_docs = len(filler_docs)
    if approx_filler_tokens > remaining_tokens and n_docs > 0:
        drop = min(n_docs, int(math.ceil((approx_filler_tokens - remaining_tokens) / exact_avg_doc_tokens)))
        n_docs = max(0, n_docs - drop)
    elif remaining_tokens - approx_filler_tokens > exact_avg_doc_tokens * 1.25:
        add = max(1, int((remaining_tokens - approx_filler_tokens) / exact_avg_doc_tokens))
        _append_filler_docs(add)
        n_docs = len(filler_docs)
        exact_avg_doc_tokens = max(1.0, approx_filler_tokens / max(1, len(filler_docs)))

    def _build_interleaved(doc_count: int, use_footer: str) -> tuple[list[str], list[int], str]:
        placements: dict[int, list[str]] = {}
        for frac, blk in sorted_ev:
            slot = min(doc_count, max(0, int(round(frac * doc_count))))
            placements.setdefault(slot, []).append(blk)

        built_parts: list[str] = [header]
        ev_indices: list[int] = []
        for slot in range(doc_count + 1):
            if slot in placements:
                for blk in placements[slot]:
                    ev_indices.append(len(built_parts))
                    built_parts.append(blk)
            if slot < doc_count:
                built_parts.append(filler_docs[slot])
        built_parts.append(use_footer)
        built_prompt = "\n\n".join(built_parts)
        prompt_bytes = len(built_prompt.encode("utf-8"))
        if prompt_bytes > max_bytes:
            raise ValueError(
                f"Assembled prompt exceeds max_buffer_mib={max_buffer_mib} MiB "
                f"({prompt_bytes / (1024 * 1024):.2f} MiB > {max_buffer_mib} MiB)."
            )
        return built_parts, ev_indices, built_prompt

    # Proportional/binary convergence capped strictly at _MAX_CONVERGENCE_PASSES (at most 4 passes).
    lo_valid: int | None = None
    hi_over: int | None = None
    best_valid: tuple[list[str], list[int], str, int, list[float] | None] | None = None
    convergence_passes = 0

    for pass_idx in range(_MAX_CONVERGENCE_PASSES):
        parts, ev_part_indices, prompt = _build_interleaved(n_docs, effective_footer)
        rendered_tokens, tok_depths = _count_rendered_tokens_and_depths(
            tokenizer, prompt, ordered_ev_texts, prompt_config_path
        )
        convergence_passes += 1

        if rendered_tokens <= target_limit:
            if best_valid is None or n_docs >= (lo_valid or 0):
                best_valid = (parts, ev_part_indices, prompt, rendered_tokens, tok_depths)
            lo_valid = n_docs if lo_valid is None else max(lo_valid, n_docs)
            deficit = target_limit - rendered_tokens
            if deficit <= int(exact_avg_doc_tokens * 1.5) or pass_idx == _MAX_CONVERGENCE_PASSES - 1:
                break
            if hi_over is not None:
                cand = (lo_valid + hi_over) // 2
                if cand <= lo_valid:
                    break
                n_docs = cand
            else:
                step = max(1, int(deficit / exact_avg_doc_tokens))
                n_docs = n_docs + step
                if n_docs > len(filler_docs):
                    _append_filler_docs(n_docs - len(filler_docs))
        else:
            hi_over = n_docs if hi_over is None else min(hi_over, n_docs)
            over = rendered_tokens - target_limit
            if n_docs == 0:
                raise ValueError(
                    f"Prompt with 0 filler docs ({rendered_tokens} rendered tokens) exceeds budget {target_limit}."
                )
            if lo_valid is not None:
                cand = (lo_valid + hi_over) // 2
                if cand <= lo_valid:
                    break
                n_docs = cand
            else:
                safety = 1 if pass_idx >= 1 else 0
                drop = max(1, int(math.ceil(over / exact_avg_doc_tokens)) + safety)
                n_docs = max(0, n_docs - drop)

    if best_valid is None:
        raise ValueError(
            f"Prompt failed to converge within max_seq_length={max_seq_length} "
            f"(reserved_output_tokens={reserved_output_tokens}) after {convergence_passes} passes."
        )

    parts, ev_part_indices, prompt, rendered_tokens, tok_depths = best_valid

    # If budget_footer differed from footer, swap back to requested footer and re-verify in one pass.
    if footer != effective_footer:
        parts = list(parts)
        parts[-1] = footer
        prompt = "\n\n".join(parts)
        if len(prompt.encode("utf-8")) > max_bytes:
            raise ValueError(f"Assembled prompt exceeds max_buffer_mib={max_buffer_mib} MiB after footer swap.")
        rendered_tokens, tok_depths = _count_rendered_tokens_and_depths(
            tokenizer, prompt, ordered_ev_texts, prompt_config_path
        )

    if rendered_tokens + reserved_output_tokens > max_seq_length:
        raise ValueError(
            f"Budget violation: rendered_input_tokens ({rendered_tokens}) + "
            f"reserved_output_tokens ({reserved_output_tokens}) > max_seq_length ({max_seq_length})."
        )

    # Verify every placed evidence block exists verbatim in the final prompt.
    for blk in ordered_ev_texts:
        if blk not in prompt:
            raise ValueError("Evidence block missing from assembled prompt")

    actual_prompt_tokens = _count_tokens_exact(tokenizer, prompt)
    char_depths = _measure_char_depths(parts, ev_part_indices, prompt)

    meta: dict[str, Any] = {
        "max_seq_length": max_seq_length,
        "reserved_output_tokens": reserved_output_tokens,
        "prompt_template_overhead_tokens": template_overhead,
        "target_prompt_tokens": max(0, max_rendered_input_tokens - template_overhead),
        "actual_prompt_tokens": actual_prompt_tokens,
        "rendered_input_tokens": rendered_tokens,
        "token_delta": rendered_tokens - max_rendered_input_tokens,
        "realized_token_depth_fractions": tok_depths,
        "realized_char_depth_fractions": char_depths,
        "haystack_source": "synthetic_neutral_v1",
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    return parts, ev_part_indices, prompt, meta


# ---------------------------------------------------------------------------
# Independent Oracles & Prompt Parsers for the 4 Opt-In Extension Tasks
# ---------------------------------------------------------------------------


def extract_temporal_events_from_prompt(prompt: str) -> list[dict[str, Any]]:
    """Parse ledger SET/RETRACT events directly from a rendered temporal_retraction_v1 prompt."""
    matches: list[tuple[int, dict[str, Any]]] = []
    for m in _LEDGER_SET_RE.finditer(prompt):
        matches.append(
            (
                m.start(),
                {
                    "revision": int(m.group(1)),
                    "effective_date": m.group(2),
                    "entity": m.group(3),
                    "op": "SET",
                    "value": m.group(4),
                },
            )
        )
    for m in _LEDGER_RETRACT_RE.finditer(prompt):
        matches.append(
            (
                m.start(),
                {
                    "revision": int(m.group(1)),
                    "effective_date": m.group(2),
                    "entity": m.group(3),
                    "op": "RETRACT",
                    "target_revision": int(m.group(4)),
                },
            )
        )
    matches.sort(key=lambda item: item[0])
    return [ev for _, ev in matches]


def extract_routing_edges_from_prompt(prompt: str) -> list[tuple[str, str]]:
    """Parse directed routing links directly from a rendered multihop_chain_v1 prompt."""
    return [(m.group(1), m.group(2)) for m in _ROUTING_LINK_RE.finditer(prompt)]


def replay_temporal_events(events: Sequence[Mapping[str, Any]], entity: str) -> str:
    """Independent event-replay oracle returning current value or 'NONE'."""
    live: dict[int, tuple[str, str]] = {}
    for ev in sorted(events, key=lambda e: (e["effective_date"], e["revision"])):
        if ev["entity"] != entity:
            continue
        if ev["op"] == "SET":
            live[ev["revision"]] = (ev["effective_date"], ev["value"])
        elif ev["op"] == "RETRACT":
            live.pop(ev["target_revision"], None)
    if not live:
        return "NONE"
    latest_rev = max(live.keys(), key=lambda r: (live[r][0], r))
    return live[latest_rev][1]


def verify_unique_hop_path(
    edges: Sequence[tuple[str, str]],
    start_node: str,
    target_hops: int,
) -> tuple[str, bool]:
    """Independent BFS oracle verifying a unique path of length target_hops and edge necessity."""

    def _paths_of_len(edge_list: Sequence[tuple[str, str]], k: int) -> list[list[str]]:
        g: dict[str, list[str]] = {}
        for u, v in edge_list:
            g.setdefault(u, []).append(v)
        found: list[list[str]] = []
        q: deque[list[str]] = deque([[start_node]])
        while q:
            path = q.popleft()
            if len(path) - 1 == k:
                found.append(path)
                continue
            for nxt in g.get(path[-1], []):
                if nxt not in path:
                    q.append(path + [nxt])
        return found

    paths = _paths_of_len(edges, target_hops)
    if len(paths) != 1:
        raise ValueError(f"Expected strictly 1 path of length {target_hops}, found {len(paths)}")
    path = paths[0]
    goal = path[-1]

    # Verify removing ANY required edge breaks reachability to goal.
    required = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
    for req_edge in required:
        reduced = [e for e in edges if e != req_edge]
        g: dict[str, list[str]] = {}
        for u, v in reduced:
            g.setdefault(u, []).append(v)
        seen = {start_node}
        dq = deque([start_node])
        while dq:
            cur = dq.popleft()
            for nxt in g.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append(nxt)
        if goal in seen:
            raise ValueError(f"Removing required edge {req_edge} still reaches {goal}")

    return goal, True


def audit_generated_row(
    row: Mapping[str, Any],
    *,
    required_evidence: Sequence[str] | None = None,
    tokenizer: Any | None = None,
    prompt_config_path: Path | None = None,
) -> None:
    """Audit a generated extension row for leakage, verbatim evidence, budget, and SHA-256."""
    prompt = row.get("question")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Missing or empty question in generated row")
    if "Document GOLD" in prompt or "GOLD:" in prompt or "[GOLD]" in prompt:
        raise ValueError("Gold leakage marker detected in model-visible prompt")

    expected = row.get("expected_answer")
    if not isinstance(expected, str) or not expected.strip():
        raise ValueError("Missing or non-string expected_answer in generated row")

    if row.get("eval_type") != "ruler2_exact" or row.get("match_type") != "exact_single":
        raise ValueError(
            f"Extension row must route to eval_type='ruler2_exact' / match_type='exact_single'; "
            f"got eval_type={row.get('eval_type')!r}, match_type={row.get('match_type')!r}"
        )

    expected_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if row.get("prompt_sha256") != expected_sha:
        raise ValueError("prompt_sha256 does not match generated prompt")

    max_seq = int(row["max_seq_length"])
    reserved_out = int(row["reserved_output_tokens"])
    rendered_in = int(row["rendered_input_tokens"])
    actual_in = int(row["actual_prompt_tokens"])
    if actual_in <= 0 or rendered_in <= 0:
        raise ValueError(f"Invalid token counts: actual={actual_in}, rendered={rendered_in}")
    if rendered_in + reserved_out > max_seq:
        raise ValueError(
            f"Budget overflow in generated row: rendered_input_tokens ({rendered_in}) + "
            f"reserved_output_tokens ({reserved_out}) > max_seq_length ({max_seq})"
        )

    if tokenizer is not None:
        exact_actual = _count_tokens_exact(tokenizer, prompt)
        if exact_actual != actual_in:
            raise ValueError(f"actual_prompt_tokens mismatch: recorded={actual_in}, measured={exact_actual}")
        exact_rendered = _count_rendered_tokens_exact(tokenizer, prompt, prompt_config_path)
        if exact_rendered != rendered_in:
            raise ValueError(f"rendered_input_tokens mismatch: recorded={rendered_in}, measured={exact_rendered}")

    char_depths = row.get("realized_char_depth_fractions")
    if not isinstance(char_depths, list) or not char_depths:
        raise ValueError("Missing or empty realized_char_depth_fractions list")
    for d in char_depths:
        if not (0.0 <= float(d) <= 1.0):
            raise ValueError(f"Invalid char depth fraction {d}")

    tok_depths = row.get("realized_token_depth_fractions")
    if tok_depths is not None:
        if not isinstance(tok_depths, list) or len(tok_depths) != len(char_depths):
            raise ValueError("Mismatched realized_token_depth_fractions list")
        for d in tok_depths:
            if not (0.0 <= float(d) <= 1.0):
                raise ValueError(f"Invalid token depth fraction {d}")

    if required_evidence is not None:
        if len(char_depths) != len(required_evidence):
            raise ValueError(
                f"Depth fraction count ({len(char_depths)}) does not match placed evidence count "
                f"({len(required_evidence)})"
            )
        for blk in required_evidence:
            occurrences = prompt.count(blk)
            if occurrences != 1:
                raise ValueError(
                    f"Evidence uniqueness contract violated: expected 1 verbatim occurrence, found {occurrences}"
                )


# ---------------------------------------------------------------------------
# Generators for the 4 Opt-In Extension Tasks
# ---------------------------------------------------------------------------


def _apply_perturbation(key_label: str, kind: str) -> str:
    if kind == "none":
        return f"What is the assigned passcode for record {key_label}?"
    if kind == "case_fold":
        return f"what is the assigned passcode for record {key_label.lower()}?"
    if kind == "punctuation_strip":
        return f"Provide the assigned passcode for record {key_label}"
    if kind == "constrained_paraphrase":
        return f"Retrieve the exact passcode registered under identifier {key_label}."
    raise ValueError(f"Unknown perturbation kind: {kind}")


def generate_extension_rows(
    *,
    task: str,
    sample_id: int,
    max_seq_length: int,
    tokenizer: Any,
    seed: int = 42,
    max_buffer_mib: int = 256,
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    prompt_config_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Generate 1 (or 2 paired) audited Gym rows for an opt-in extension task."""
    _require_exact_rendered_tokenizer(tokenizer)
    rng = derive_rng(SUITE_VERSION, task, seed, sample_id, max_seq_length)
    tok_fp = tokenizer.fingerprint() if hasattr(tokenizer, "fingerprint") else {}
    max_bytes = max_buffer_mib * 1024 * 1024
    max_rendered_input_tokens = max_seq_length - reserved_output_tokens

    if task == "perturbation_niah_v1":
        # Generate unique target + 3 non-colliding distractors; assemble the shared haystack ONCE
        # and swap ONLY the query footer so clean and perturbed pairs share byte-identical haystacks.
        key_nums = rng.sample(range(100_000, 999_999), 4)
        vals = rng.sample(range(1_000_000, 9_999_999), 4)
        target_key = f"REC-{key_nums[0]}"
        target_val = f"VAL-{vals[0]}"
        depths = _sample_depth_fractions(4, rng)
        ev_blocks = [
            (depths[i], f"Record REC-{key_nums[i]}: The assigned passcode is VAL-{vals[i]}.") for i in range(4)
        ]
        perturb_kinds = ("case_fold", "punctuation_strip", "constrained_paraphrase")
        chosen_kind = perturb_kinds[sample_id % len(perturb_kinds)]
        header = (
            "Read the records below carefully. Record identifiers are case-insensitive "
            "(for example, REC-123456 and rec-123456 refer to the same record). "
            "Answer the final query with ONLY the exact passcode (no explanation, no extra text)."
        )
        clean_footer = f"{_apply_perturbation(target_key, 'none')}\nFinal Answer:"
        pert_footer = f"{_apply_perturbation(target_key, chosen_kind)}\nFinal Answer:"
        clean_footer_toks = _count_tokens_exact(tokenizer, clean_footer)
        pert_footer_toks = _count_tokens_exact(tokenizer, pert_footer)
        budget_footer = pert_footer if pert_footer_toks >= clean_footer_toks else clean_footer

        hay_rng = derive_rng(SUITE_VERSION, task, seed, sample_id, max_seq_length, stream="haystack")
        shared_parts, ev_part_indices, _, base_meta = _assemble_chunked_haystack(
            header=header,
            footer=clean_footer,
            budget_footer=budget_footer,
            evidence_blocks=ev_blocks,
            max_seq_length=max_seq_length,
            reserved_output_tokens=reserved_output_tokens,
            tokenizer=tokenizer,
            rng=hay_rng,
            max_buffer_mib=max_buffer_mib,
            doc_id_start=200_000 + sample_id * 100,
            prompt_config_path=prompt_config_path,
            extra_fixed_token_margin=2,
        )

        pair_id = f"pair_{task}_{seed}_{sample_id}"
        required_ev = [blk for _, blk in sorted(ev_blocks, key=lambda x: x[0])]
        out_rows: list[dict[str, Any]] = []
        for variant_kind, variant_footer in (("none", clean_footer), (chosen_kind, pert_footer)):
            var_parts = list(shared_parts)
            var_parts[-1] = variant_footer
            prompt = "\n\n".join(var_parts)
            if len(prompt.encode("utf-8")) > max_bytes:
                raise ValueError(f"Perturbation variant exceeds max_buffer_mib={max_buffer_mib} MiB")
            actual_tokens = _count_tokens_exact(tokenizer, prompt)
            rendered_tokens, tok_depths = _count_rendered_tokens_and_depths(
                tokenizer, prompt, required_ev, prompt_config_path
            )
            if rendered_tokens + reserved_output_tokens > max_seq_length:
                raise ValueError(
                    f"Variant {variant_kind!r} exceeded max_seq_length={max_seq_length} "
                    f"({rendered_tokens} + {reserved_output_tokens})"
                )
            char_depths = _measure_char_depths(var_parts, ev_part_indices, prompt)
            meta = {
                **base_meta,
                "actual_prompt_tokens": actual_tokens,
                "rendered_input_tokens": rendered_tokens,
                "token_delta": rendered_tokens - max_rendered_input_tokens,
                "realized_token_depth_fractions": tok_depths,
                "realized_char_depth_fractions": char_depths,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
            row = {
                "question": prompt,
                "expected_answer": target_val,
                "eval_type": "ruler2_exact",
                "match_type": "exact_single",
                "task": task,
                "extension_suite": SUITE_VERSION,
                "pair_id": pair_id,
                "perturbation_kind": variant_kind,
                "length": rendered_tokens,
                "index": sample_id,
                "tokenizer_fingerprint": tok_fp,
                **meta,
            }
            audit_generated_row(row, required_evidence=required_ev)
            out_rows.append(row)
        return out_rows

    if task == "temporal_retraction_v1":
        entity = f"ENT-{rng.randrange(100_000, 999_999)}"
        vals = [f"CODE-{v}" for v in rng.sample(range(100_000, 999_999), 3)]
        mode = sample_id % 4  # 0=latest update, 1=retracted->NONE, 2=retract_then_set, 3=absent->NONE
        events: list[dict[str, Any]] = []
        if mode == 0:
            events = [
                {"revision": 1, "effective_date": "2026-01-10", "entity": entity, "op": "SET", "value": vals[0]},
                {"revision": 2, "effective_date": "2026-02-18", "entity": entity, "op": "SET", "value": vals[1]},
                {"revision": 3, "effective_date": "2026-03-15", "entity": entity, "op": "SET", "value": vals[2]},
            ]
        elif mode == 1:
            events = [
                {"revision": 1, "effective_date": "2026-01-20", "entity": entity, "op": "SET", "value": vals[0]},
                {"revision": 2, "effective_date": "2026-02-14", "entity": entity, "op": "SET", "value": vals[1]},
                {
                    "revision": 3,
                    "effective_date": "2026-03-10",
                    "entity": entity,
                    "op": "RETRACT",
                    "target_revision": 2,
                },
                {
                    "revision": 4,
                    "effective_date": "2026-04-20",
                    "entity": entity,
                    "op": "RETRACT",
                    "target_revision": 1,
                },
            ]
        elif mode == 2:
            events = [
                {"revision": 1, "effective_date": "2026-01-05", "entity": entity, "op": "SET", "value": vals[0]},
                {"revision": 2, "effective_date": "2026-02-14", "entity": entity, "op": "SET", "value": vals[1]},
                {
                    "revision": 3,
                    "effective_date": "2026-02-20",
                    "entity": entity,
                    "op": "RETRACT",
                    "target_revision": 2,
                },
                {"revision": 4, "effective_date": "2026-05-01", "entity": entity, "op": "SET", "value": vals[2]},
            ]
        else:
            # Distractor entity only; queried entity has no active record -> NONE.
            other = f"ENT-{rng.randrange(100_000, 999_999)}"
            while other == entity:
                other = f"ENT-{rng.randrange(100_000, 999_999)}"
            events = [
                {"revision": 1, "effective_date": "2026-01-12", "entity": other, "op": "SET", "value": vals[0]},
                {"revision": 2, "effective_date": "2026-03-04", "entity": other, "op": "SET", "value": vals[1]},
            ]

        expected = replay_temporal_events(events, entity)
        # Shuffle event placement inside the haystack so document position never leaks revision order.
        placed_events = list(events)
        rng.shuffle(placed_events)
        depths = _sample_depth_fractions(len(placed_events), rng)
        ev_blocks: list[tuple[float, str]] = []
        for depth, ev in zip(depths, placed_events):
            if ev["op"] == "SET":
                txt = (
                    f"Ledger Entry [Revision {ev['revision']} | Effective {ev['effective_date']}]: "
                    f"SET {ev['entity']} = {ev['value']}."
                )
            else:
                txt = (
                    f"Ledger Entry [Revision {ev['revision']} | Effective {ev['effective_date']}]: "
                    f"RETRACT {ev['entity']} (cancels Revision {ev['target_revision']})."
                )
            ev_blocks.append((depth, txt))

        header = (
            "The archive below contains timestamped ledger entries (SET and RETRACT) placed in arbitrary "
            "document order. Apply entries in chronological order of effective date and revision (not "
            "document position). Respond with ONLY the single current active value, or NONE if retracted or absent."
        )
        footer = f"What is the current active value for {entity}?\nFinal Answer:"
        _, _, prompt, meta = _assemble_chunked_haystack(
            header=header,
            footer=footer,
            evidence_blocks=ev_blocks,
            max_seq_length=max_seq_length,
            reserved_output_tokens=reserved_output_tokens,
            tokenizer=tokenizer,
            rng=rng,
            max_buffer_mib=max_buffer_mib,
            doc_id_start=300_000 + sample_id * 100,
            prompt_config_path=prompt_config_path,
        )
        parsed_events = extract_temporal_events_from_prompt(prompt)
        if len(parsed_events) != len(events):
            raise ValueError(f"Expected {len(events)} ledger events in final prompt, parsed {len(parsed_events)}")
        replayed = replay_temporal_events(parsed_events, entity)
        if replayed != expected:
            raise ValueError(f"Temporal oracle mismatch on final prompt: expected {expected!r}, got {replayed!r}")

        row = {
            "question": prompt,
            "expected_answer": expected,
            "eval_type": "ruler2_exact",
            "match_type": "exact_single",
            "task": task,
            "extension_suite": SUITE_VERSION,
            "temporal_case": ("latest", "retracted", "retract_then_set", "absent")[mode],
            "length": meta["rendered_input_tokens"],
            "index": sample_id,
            "tokenizer_fingerprint": tok_fp,
            **meta,
        }
        audit_generated_row(row, required_evidence=[blk for _, blk in sorted(ev_blocks, key=lambda x: x[0])])
        return [row]

    if task == "abstention_qa_v1":
        # Matched answerable/unanswerable pair sharing an identical haystack assembled ONCE;
        # only the target Registry Note is swapped for an identically formatted distractor note.
        entity = f"ASSET-{rng.randrange(100_000, 999_999)}"
        val = f"SERIAL-{rng.randrange(1_000_000, 9_999_999)}"
        distractor_entity = f"ASSET-{rng.randrange(100_000, 999_999)}"
        while distractor_entity == entity:
            distractor_entity = f"ASSET-{rng.randrange(100_000, 999_999)}"
        distractor_val = f"SERIAL-{rng.randrange(1_000_000, 9_999_999)}"
        while distractor_val == val:
            distractor_val = f"SERIAL-{rng.randrange(1_000_000, 9_999_999)}"
        d2 = f"ASSET-{rng.randrange(100_000, 999_999)}"
        while d2 in (entity, distractor_entity):
            d2 = f"ASSET-{rng.randrange(100_000, 999_999)}"
        v2 = f"SERIAL-{rng.randrange(1_000_000, 9_999_999)}"
        while v2 in (val, distractor_val):
            v2 = f"SERIAL-{rng.randrange(1_000_000, 9_999_999)}"

        depths = _sample_depth_fractions(2, rng)
        ans_blk = f"Registry Note: {entity} is assigned serial number {val}."
        unans_blk = f"Registry Note: {d2} is assigned serial number {v2}."
        shared_dist_blk = f"Registry Note: {distractor_entity} is assigned serial number {distractor_val}."

        header = (
            "Review the asset registry below. Answer ONLY with the exact serial number if it is "
            "explicitly stated in the documents; otherwise answer NONE."
        )
        footer = f"What is the serial number assigned to {entity}?\nFinal Answer:"
        pair_id = f"pair_{task}_{seed}_{sample_id}"

        swap_margin = max(0, _count_tokens_exact(tokenizer, unans_blk) - _count_tokens_exact(tokenizer, ans_blk)) + 2
        hay_rng = derive_rng(SUITE_VERSION, task, seed, sample_id, max_seq_length, stream="haystack")
        ans_ev_blocks = [(depths[0], ans_blk), (depths[1], shared_dist_blk)]
        base_parts, ev_part_indices, ans_prompt, ans_meta = _assemble_chunked_haystack(
            header=header,
            footer=footer,
            evidence_blocks=ans_ev_blocks,
            max_seq_length=max_seq_length,
            reserved_output_tokens=reserved_output_tokens,
            tokenizer=tokenizer,
            rng=hay_rng,
            max_buffer_mib=max_buffer_mib,
            doc_id_start=400_000 + sample_id * 100,
            prompt_config_path=prompt_config_path,
            extra_fixed_token_margin=swap_margin,
        )

        # Build unanswerable variant by swapping only ans_blk -> unans_blk in-place.
        unans_parts = list(base_parts)
        replaced = 0
        for idx in ev_part_indices:
            if unans_parts[idx] == ans_blk:
                unans_parts[idx] = unans_blk
                replaced += 1
        if replaced != 1:
            raise ValueError(f"Expected 1 target evidence block to replace for abstention pair, found {replaced}")

        unans_prompt = "\n\n".join(unans_parts)
        if len(unans_prompt.encode("utf-8")) > max_bytes:
            raise ValueError(f"Unanswerable prompt exceeds max_buffer_mib={max_buffer_mib} MiB")
        unans_prefix = "\n\n".join(unans_parts[:-1])
        if val in unans_prompt or entity in unans_prefix:
            raise ValueError("Unanswerable row unexpectedly contains target asset or serial number")

        unans_actual = _count_tokens_exact(tokenizer, unans_prompt)
        unans_rendered, unans_tok_depths = _count_rendered_tokens_and_depths(
            tokenizer, unans_prompt, [unans_blk, shared_dist_blk], prompt_config_path
        )
        if unans_rendered + reserved_output_tokens > max_seq_length:
            raise ValueError(
                f"Unanswerable variant exceeded max_seq_length={max_seq_length} "
                f"({unans_rendered} + {reserved_output_tokens})"
            )
        unans_char_depths = _measure_char_depths(unans_parts, ev_part_indices, unans_prompt)
        unans_meta = {
            **ans_meta,
            "actual_prompt_tokens": unans_actual,
            "rendered_input_tokens": unans_rendered,
            "token_delta": unans_rendered - max_rendered_input_tokens,
            "realized_token_depth_fractions": unans_tok_depths,
            "realized_char_depth_fractions": unans_char_depths,
            "prompt_sha256": hashlib.sha256(unans_prompt.encode("utf-8")).hexdigest(),
        }

        out_rows = []
        for answerable, prompt_txt, expected_val, meta_dict, req_ev in (
            (True, ans_prompt, val, ans_meta, [ans_blk, shared_dist_blk]),
            (False, unans_prompt, "NONE", unans_meta, [unans_blk, shared_dist_blk]),
        ):
            row = {
                "question": prompt_txt,
                "expected_answer": expected_val,
                "eval_type": "ruler2_exact",
                "match_type": "exact_single",
                "task": task,
                "extension_suite": SUITE_VERSION,
                "pair_id": pair_id,
                "answerable": answerable,
                "length": meta_dict["rendered_input_tokens"],
                "index": sample_id,
                "tokenizer_fingerprint": tok_fp,
                **meta_dict,
            }
            audit_generated_row(row, required_evidence=req_ev)
            out_rows.append(row)
        return out_rows

    if task == "multihop_chain_v1":
        hops = 3
        # 4 chain nodes + 3 near-miss branch nodes + 1 backward distractor + 4 disconnected decoy chain nodes.
        node_ids = [f"NODE-{n}" for n in rng.sample(range(100_000, 999_999), 12)]
        chain = node_ids[: hops + 1]  # c0 -> c1 -> c2 -> c3
        branch_nodes = node_ids[4:7]  # b0, b1, b2
        back_distractor = node_ids[7]  # d0 -> c2
        decoy_chain = node_ids[8:12]  # d1 -> d2 -> d3 -> d4 (disconnected 3-hop decoy)

        edges: list[tuple[str, str]] = [
            # True 3-hop path
            (chain[0], chain[1]),
            (chain[1], chain[2]),
            (chain[2], chain[3]),
            # Near-miss shared-prefix dead-end branches (stop short of 3 hops)
            (chain[0], branch_nodes[0]),
            (branch_nodes[0], branch_nodes[1]),
            (chain[1], branch_nodes[2]),
            # Backward-search distractor feeding into hop-2 node
            (back_distractor, chain[2]),
            # Disconnected 3-hop decoy chain (prevents solving without grounding at chain[0])
            (decoy_chain[0], decoy_chain[1]),
            (decoy_chain[1], decoy_chain[2]),
            (decoy_chain[2], decoy_chain[3]),
        ]
        expected, verified = verify_unique_hop_path(edges, chain[0], hops)
        if not verified:
            raise ValueError("Multihop graph failed unique-path verification")

        depths = _sample_depth_fractions(len(edges), rng)
        rng.shuffle(edges)
        ev_blocks = [(d, f"Routing Link: {u} forwards directly to {v}.") for d, (u, v) in zip(depths, edges)]
        header = (
            "The network archive below records directed routing links (A forwards directly to B). "
            "Some nodes branch into shorter dead ends and some chains are unrelated. "
            "Follow the exact directed chain from the start node and output ONLY the final destination node ID."
        )
        footer = f"Starting at {chain[0]}, which node is reached after exactly {hops} hops?\nFinal Answer:"
        _, _, prompt, meta = _assemble_chunked_haystack(
            header=header,
            footer=footer,
            evidence_blocks=ev_blocks,
            max_seq_length=max_seq_length,
            reserved_output_tokens=reserved_output_tokens,
            tokenizer=tokenizer,
            rng=rng,
            max_buffer_mib=max_buffer_mib,
            doc_id_start=500_000 + sample_id * 100,
            prompt_config_path=prompt_config_path,
        )

        # Verify unique recoverability via BFS oracle directly on the final assembled prompt.
        parsed_edges = extract_routing_edges_from_prompt(prompt)
        if len(parsed_edges) != len(edges):
            raise ValueError(f"Expected {len(edges)} routing links in final prompt, parsed {len(parsed_edges)}")
        recovered_goal, ok = verify_unique_hop_path(parsed_edges, chain[0], hops)
        if not ok or recovered_goal != expected:
            raise ValueError(f"Final-prompt BFS oracle mismatch: expected {expected!r}, recovered {recovered_goal!r}")

        row = {
            "question": prompt,
            "expected_answer": expected,
            "eval_type": "ruler2_exact",
            "match_type": "exact_single",
            "task": task,
            "extension_suite": SUITE_VERSION,
            "hop_count": hops,
            "length": meta["rendered_input_tokens"],
            "index": sample_id,
            "tokenizer_fingerprint": tok_fp,
            **meta,
        }
        audit_generated_row(row, required_evidence=[blk for _, blk in sorted(ev_blocks, key=lambda x: x[0])])
        return [row]

    raise ValueError(f"Unknown extension task: {task!r}. Expected one of {EXTENSION_TASKS}")


def prompt_template_sha256(prompt_config_path: Path | None = None) -> str:
    """Return SHA-256 hex digest of the canonicalized (system, user) prompt template pair."""
    system_tpl, user_tpl = load_prompt_template(prompt_config_path)
    canonical = json.dumps({"system": system_tpl, "user": user_tpl}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compute_recipe_id(
    *,
    suite_version: str,
    task: str,
    seed: int,
    sample_id: int,
    max_seq_length: int,
    reserved_output_tokens: int,
    tokenizer_fingerprint: Mapping[str, Any],
    prompt_tpl_sha256: str,
) -> str:
    fp_canonical = json.dumps(dict(tokenizer_fingerprint), sort_keys=True, ensure_ascii=False)
    payload = (
        f"{suite_version}|{task}|{seed}|{sample_id}|{max_seq_length}|"
        f"{reserved_output_tokens}|{prompt_tpl_sha256}|{fp_canonical}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_recipe_manifest(
    *,
    tasks: Sequence[str],
    max_seq_length: int,
    dataset_size: int,
    seed: int,
    tokenizer_fingerprint: Mapping[str, str],
    reserved_output_tokens: int = DEFAULT_RESERVED_OUTPUT_TOKENS,
    prompt_config_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Build compact offline deterministic recipe rows for opt-in extension tasks only.

    Binds ``tokenizer_fingerprint`` and ``prompt_template_sha256`` into both each recipe row
    and ``recipe_id`` so materialization fails loudly if tokenizer or prompt template drifts.
    Raises ``ValueError`` if ``tasks`` is empty or includes any non-extension task.
    """
    if not tasks:
        raise ValueError(
            f"At least one extension task is required for recipe manifests (valid: {list(EXTENSION_TASKS)})"
        )
    unsupported = [t for t in tasks if t not in EXTENSION_TASKS]
    if unsupported:
        raise ValueError(
            f"Offline recipes support only opt-in extension tasks {list(EXTENSION_TASKS)}; "
            f"unsupported tasks requested: {unsupported}"
        )
    if max_seq_length < 256:
        raise ValueError(f"max_seq_length must be >= 256, got {max_seq_length}")
    if reserved_output_tokens < 0 or reserved_output_tokens >= max_seq_length:
        raise ValueError(
            f"reserved_output_tokens ({reserved_output_tokens}) must satisfy 0 <= r < max_seq_length ({max_seq_length})"
        )
    if not isinstance(tokenizer_fingerprint, Mapping) or not tokenizer_fingerprint:
        raise ValueError("tokenizer_fingerprint must be a non-empty mapping for reproducible recipes")

    tpl_sha = prompt_template_sha256(prompt_config_path)
    fp_dict = dict(tokenizer_fingerprint)
    recipes: list[dict[str, Any]] = []
    for task in tasks:
        for sample_id in range(dataset_size):
            recipe_id = _compute_recipe_id(
                suite_version=SUITE_VERSION,
                task=task,
                seed=seed,
                sample_id=sample_id,
                max_seq_length=max_seq_length,
                reserved_output_tokens=reserved_output_tokens,
                tokenizer_fingerprint=fp_dict,
                prompt_tpl_sha256=tpl_sha,
            )
            recipes.append(
                {
                    "recipe_version": RECIPE_VERSION,
                    "recipe_id": recipe_id,
                    "suite_version": SUITE_VERSION,
                    "task": task,
                    "sample_id": sample_id,
                    "max_seq_length": max_seq_length,
                    "reserved_output_tokens": reserved_output_tokens,
                    "seed": seed,
                    "prompt_template_sha256": tpl_sha,
                    "tokenizer_fingerprint": fp_dict,
                }
            )
    return recipes


def materialize_recipe_row(
    recipe: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_buffer_mib: int = 256,
    prompt_config_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministically materialize a single offline extension recipe row into Gym JSONL row(s).

    Strictly validates ``recipe_version``, ``suite_version``, ``tokenizer.fingerprint()``,
    ``prompt_template_sha256``, and ``recipe_id`` before materialization, raising ``ValueError``
    loudly on version or environment drift.
    """
    recipe_version = recipe.get("recipe_version")
    if recipe_version != RECIPE_VERSION:
        raise ValueError(
            f"Unsupported recipe_version={recipe_version!r} for recipe {recipe.get('recipe_id')!r}; "
            f"expected {RECIPE_VERSION!r}"
        )

    suite_version = recipe.get("suite_version")
    if suite_version != SUITE_VERSION:
        raise ValueError(
            f"Unsupported suite_version={suite_version!r} for recipe {recipe.get('recipe_id')!r}; "
            f"expected {SUITE_VERSION!r}"
        )

    task = recipe["task"]
    if task not in EXTENSION_TASKS:
        raise ValueError(f"materialize_recipe_row supports only extension tasks {EXTENSION_TASKS}; got {task!r}")

    recipe_fp = recipe.get("tokenizer_fingerprint")
    if not isinstance(recipe_fp, Mapping) or not recipe_fp:
        raise ValueError("Recipe is missing a valid non-empty tokenizer_fingerprint")
    active_fp = tokenizer.fingerprint() if hasattr(tokenizer, "fingerprint") else {}
    if dict(active_fp) != dict(recipe_fp):
        raise ValueError(
            f"Tokenizer fingerprint mismatch for recipe {recipe.get('recipe_id')!r}: "
            f"recipe={dict(recipe_fp)!r}, active={dict(active_fp)!r}"
        )

    recipe_tpl_sha = recipe.get("prompt_template_sha256")
    if not isinstance(recipe_tpl_sha, str) or not recipe_tpl_sha.strip():
        raise ValueError("Recipe is missing a valid prompt_template_sha256")
    active_tpl_sha = prompt_template_sha256(prompt_config_path)
    if active_tpl_sha != recipe_tpl_sha:
        raise ValueError(
            f"Prompt template SHA-256 mismatch for recipe {recipe.get('recipe_id')!r}: "
            f"recipe={recipe_tpl_sha!r}, active={active_tpl_sha!r}"
        )

    max_seq = int(recipe["max_seq_length"])
    reserved_out = int(recipe.get("reserved_output_tokens", DEFAULT_RESERVED_OUTPUT_TOKENS))
    seed = int(recipe["seed"])
    sample_id = int(recipe["sample_id"])
    expected_recipe_id = _compute_recipe_id(
        suite_version=suite_version,
        task=task,
        seed=seed,
        sample_id=sample_id,
        max_seq_length=max_seq,
        reserved_output_tokens=reserved_out,
        tokenizer_fingerprint=recipe_fp,
        prompt_tpl_sha256=recipe_tpl_sha,
    )
    if recipe.get("recipe_id") != expected_recipe_id:
        raise ValueError(
            f"Recipe digest mismatch: recorded recipe_id={recipe.get('recipe_id')!r}, expected {expected_recipe_id!r}"
        )

    return generate_extension_rows(
        task=task,
        sample_id=sample_id,
        max_seq_length=max_seq,
        tokenizer=tokenizer,
        seed=seed,
        max_buffer_mib=max_buffer_mib,
        reserved_output_tokens=reserved_out,
        prompt_config_path=prompt_config_path,
    )


def materialize_recipes_file(
    manifest_path: Path,
    output_path: Path,
    tokenizer: Any,
    *,
    max_buffer_mib: int = 256,
    prompt_config_path: Path | None = None,
) -> int:
    """Materialize every recipe row in ``manifest_path`` into an atomic Gym JSONL file."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Recipe manifest not found: {manifest}")

    def _iter_rows() -> Iterable[dict[str, Any]]:
        with manifest.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                recipe = json.loads(line)
                yield from materialize_recipe_row(
                    recipe,
                    tokenizer,
                    max_buffer_mib=max_buffer_mib,
                    prompt_config_path=prompt_config_path,
                )

    return write_jsonl_atomic(Path(output_path), _iter_rows())


def write_jsonl_atomic(output_path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows incrementally into a temporary file in the same directory, then atomically rename."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp_name = tempfile.mkstemp(prefix=".ruler2_tmp_", suffix=".jsonl", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fout:
            for row in rows:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return count
