# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Attribute a finished rollout's verified terminal model call.

Every agent's ``/run`` result carries ``response``: the object the verifier
scored. Capture, by contrast, records every call the model server served,
including auxiliary calls, abandoned retries, and sub-agent branches. Terminal
attribution joins the verified response to exactly one captured call, so the
builder can deliver the chain that earned the reward instead of guessing among
chains or masking a healthy rollout.

The join is **independent witnesses with corroboration**, not a trust
hierarchy. A witness here is one independent reading of the response that can
name the captured call. The fact "which call was kept" is emitted in different
places by different agent classes, so up to five witnesses testify:

  explicit     — the caller names the kept call directly (a gate seal or an
                 agent-declared terminal id). Soft: a miss is an abstention
                 and other witnesses may still attribute.
  declared     — the harness reports the response id it retained. Selection
                 stops if that id does not match exactly one captured row.
  response_id  — the ``/run`` response's ``id`` equals the served id recorded
                 on exactly one entry. Possession of the id proves which
                 response the client actually received.
  item_id      — the ``/run`` response's last model-authored item carries the
                 id the model server assigned to it (a message's ``id``, or a
                 tool call's ``call_id``), and exactly one entry's recorded
                 output holds that id. A harness that rebuilds its transcript
                 from its own session files keeps these per-item ids even when
                 it never saw the response id, and the last model-authored item
                 names the terminal call even when tool outputs follow it.
                 OpenCode's unavailable-tool placeholder keeps the served id
                 but replaces the call's name and arguments, so it matches a
                 recorded call to the tool it names, or to the placeholder
                 tool itself, without comparing arguments, unless another
                 model-authored item reuses its id or reasoning follows it.
  content      — the fingerprint of the response's model-authored items
                 matches one entry. Three readings are pooled: the entry's
                 cumulative ``continuation_fingerprint`` when a lineage-aware
                 writer recorded one (a full-transcript response), the
                 fingerprint of the entry's own output (a final-turn-only
                 response), and the transcript's trailing model-authored
                 block (a merged multi-turn transcript). When none of them
                 matches, the trailing block must match one entry's complete
                 output apart from tool arguments: IDs, names, order, and
                 non-tool content still agree when a harness rewrites arguments.
                 For a terminal text reply split by the harness, match the
                 served text's fingerprint bound to the scored final message.

External staging rows omit token arrays because those tokens remain in framework storage.
They carry a ``staging_key`` and precomputed content fingerprints instead.
This module identifies external staging rows by the presence of ``staging_key``.

Each witness abstains rather than guesses (ambiguity inside a witness is an
abstention, not a vote). The verdict then follows the stack's rule that claims
are verified, never ranked: witnesses that agree — or that name calls with
identical full token sequences — attribute; witnesses that contradict each
other attribute nothing and persist the disagreement, because a contradiction
is evidence of a real defect (a stale seal mapping, backend id reuse, a
transcript-synthesis bug) that outranking would silently bury. If no terminal
response ID is declared, a rollout with no witness or with disagreeing witnesses
falls back to the builder's strict single-chain policy. If a declared terminal
response ID cannot be attributed, the consumer masks the rollout instead.

The content witness deliberately uses ``assistant_fingerprint`` alone, without
a request-context digest. Attribution selects a chain whose tokens the builder
verifies independently; it never reuses tokens across the matched boundary.
Requiring context verification would spuriously refuse synthesized transcripts
that reformat tool output, without adding safety.
"""

from __future__ import annotations

from dataclasses import dataclass

from nemo_gym.models.token_capture.fingerprint import (
    _UNAVAILABLE_TOOL_PLACEHOLDER,
    FINGERPRINT_VERSION,
    _content_of,
    _is_assistant_authored,
    _served_tool_name,
    _tools_of,
    assistant_fingerprint,
    canonicalize_tool_arguments,
    echoed_tool_call_turn_fingerprints,
    tool_call_turn_fingerprint,
)
from nemo_gym.models.token_capture.records import (
    FINISH_REASON_DISAGREEMENT_REASON,
    NAMESPACE_TOOL_DELIMITER,
    TokenEntry,
)


_TERMINAL_TEXT_KEY = "ng_terminal_text_fingerprint"


def terminal_text_metadata(*, served_text: str | None, scored_text: str) -> dict[str, str]:
    """Bind the scored message to the original reply. An absent source rules out a bare-text match."""
    scored = assistant_fingerprint([{"role": "assistant", "content": scored_text}])
    served = assistant_fingerprint([{"role": "assistant", "content": served_text}]) if served_text is not None else ""
    return {_TERMINAL_TEXT_KEY: f"{FINGERPRINT_VERSION}:{scored}:{served}"}


@dataclass(frozen=True)
class TerminalAttribution:
    """The joined terminal call, or the reasons no witness could name one."""

    model_call_id: str | None
    # The first agreeing witness naming a uniquely identified serving, or
    # the first token-equivalent witness if none does; "" when unattributed.
    method: str = ""
    # The abstention/disagreement trail, kept on success and failure alike,
    # plus corroboration notes when several witnesses agreed.
    reason: str = ""
    # Whether the named call's recorded finish reason is the kept serving's.
    # Identical retries carry the same tokens, so any of them is the same
    # delivered chain, but they can record different finish reasons (one cut
    # at the output budget, a retry under a larger budget complete). When the
    # call was chosen among such twins by call-id order alone and their finish
    # reasons differ, the truncation verdict would depend on that order, so
    # the consumer withholds it. Witnesses that identify different servings
    # must also agree on the finish reason before it can be reported.
    finish_reason_resolved: bool = True

    @property
    def attributed(self) -> bool:
        return self.model_call_id is not None


def resolve_terminal(
    entries: list[TokenEntry],
    response: dict | None,
    explicit_call_id: str | None = None,
    *,
    declared_response_id: str | None = None,
) -> TerminalAttribution:
    """Join the verified ``/run`` response to one captured model call.

    ``entries`` is the frozen snapshot (``TokenEntry`` records or token-free
    custody rows). ``response`` is the result's scored response object (or
    ``None`` when the record carries none). This function never raises:
    malformed content is an abstention, not an error.
    """
    reasons: list[str] = []
    by_call_id = {entry.model_call_id: entry for entry in entries}
    # Witnesses in precedence order for *naming* only (which call id and
    # method label an agreeing verdict reports) — never for outranking.
    witnesses: list[tuple[str, TokenEntry]] = []
    # Calls a witness singled out as the one entry it matched, as opposed to
    # one of several token-identical entries collapsed to the smallest call id.
    identified: set[str] = set()

    if explicit_call_id:
        named = by_call_id.get(explicit_call_id)
        if named is not None:
            witnesses.append(("explicit", named))
            identified.add(named.model_call_id)
        else:
            reasons.append("explicit_terminal_not_captured")

    if declared_response_id:
        declared_matches = [entry for entry in entries if entry.response_id == declared_response_id]
        declared_winner = _collapse_identical(declared_matches)
        if declared_winner is None:
            # The harness reported a specific response ID.
            # Do not select a different call when that ID has no unique match.
            reasons.append("declared_ambiguous" if declared_matches else "declared_terminal_not_captured")
            return TerminalAttribution(None, reason=",".join(reasons))
        witnesses.append(("declared", declared_winner))
        if len(declared_matches) == 1:
            identified.add(declared_winner.model_call_id)

    if isinstance(response, dict):
        response_id = str(response.get("id") or "")
        if response_id:
            id_matches = [entry for entry in entries if entry.response_id and entry.response_id == response_id]
            if id_matches:
                winner = _collapse_identical(id_matches)
                if winner is not None:
                    witnesses.append(("response_id", winner))
                    if len(id_matches) == 1:
                        identified.add(winner.model_call_id)
                else:
                    reasons.append("response_id_ambiguous")
            else:
                reasons.append("response_id_no_match")
        else:
            reasons.append("response_has_no_id")
        item = _item_id_witness(entries, response, reasons, identified)
        if item is not None:
            witnesses.append(item)
        content = _content_witness(entries, response, reasons, identified)
        if content is not None:
            witnesses.append(content)
    else:
        reasons.append("no_response_object")

    if not witnesses:
        return TerminalAttribution(None, reason=",".join(reasons))

    # Corroborate: all witnesses must name the same call, or calls whose full
    # token sequences are identical (interchangeable for training). A
    # contradiction attributes nothing — it is evidence of a stale mapping or
    # a synthesis defect, and outranking would bury it.
    if _collapse_identical([entry for _, entry in witnesses]) is None:
        detail = ";".join(f"{method}={entry.model_call_id}" for method, entry in witnesses)
        reasons.append(f"witness_disagreement[{detail}]")
        return TerminalAttribution(None, reason=",".join(reasons))

    # Token-equivalent witnesses can name different servings. Prefer one a
    # witness identified uniquely over a twin chosen only by call-id order.
    # This preserves that serving's finish reason when an earlier witness
    # matched several identical retries (for example a reused response id).
    identified_witnesses = [(method, entry) for method, entry in witnesses if entry.model_call_id in identified]
    method, named = (identified_witnesses or witnesses)[0]
    if len(witnesses) > 1:
        reasons.append("corroborated_by=" + "+".join(other for other, _ in witnesses if other != method))
    # Identical retries are one delivered chain but not necessarily one finish
    # reason. All uniquely identified servings must agree on the reason; one
    # identifying witness cannot overrule another. Without such a witness,
    # every token-identical twin must agree instead.
    identity = _sequence_identity(named)
    twins = [entry for entry in entries if _sequence_identity(entry) == identity]
    reason_candidates = [entry for _, entry in identified_witnesses] or twins
    finish_reason_resolved = len({getattr(entry, "finish_reason", None) for entry in reason_candidates}) == 1
    if not finish_reason_resolved:
        reasons.append(FINISH_REASON_DISAGREEMENT_REASON)
    # The trail is kept even on success: a witness that abstained (e.g. a
    # duplicated response id) is a diagnosable defect even when another
    # witness attributes the rollout.
    return TerminalAttribution(
        named.model_call_id,
        method=method,
        reason=",".join(reasons),
        finish_reason_resolved=finish_reason_resolved,
    )


def _is_custody_row(entry: TokenEntry) -> bool:
    """A token-free custody row stages its tokens externally under a key."""
    return getattr(entry, "staging_key", None) is not None


def _sequence_identity(entry: TokenEntry) -> tuple:
    """Identify an entry by its full token sequence.

    A custody row identifies by the worker's whole-sequence
    ``cumulative_hash`` (with the chained ``chain_hash`` as a secondary key)
    plus the cumulative length. A lineage-aware ``TokenEntry`` writer records
    a cumulative digest and length; records without one compare their token
    arrays directly. All identify the delivered sequence, which is what
    training consumes.
    """
    if _is_custody_row(entry):
        return (entry.cumulative_hash, entry.chain_hash, entry.cum_len)
    digest = getattr(entry, "digest", None)
    cum_len = getattr(entry, "cum_len", None)
    if digest and cum_len is not None:
        return (digest, cum_len)
    return (tuple(entry.prompt_token_ids), tuple(entry.generation_token_ids))


def _collapse_identical(candidates: list[TokenEntry]) -> TokenEntry | None:
    """Reduce candidates that carry the same full token sequence to one.

    Identical retries produce entries whose sequences match; any of them
    yields the same delivered chain, so the smallest call id wins
    deterministically (``resolve_terminal`` separately decides whether that
    call's finish reason may stand for the group). Candidates with different
    sequences are genuinely ambiguous and collapse to ``None``.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    identities = {_sequence_identity(entry) for entry in candidates}
    if len(identities) == 1:
        return min(candidates, key=lambda entry: entry.model_call_id)
    return None


def _served_item_id(item: dict) -> str:
    """Return the id the model server assigned to an output item, or "" when it carries none.

    A tool call is identified by its ``call_id``, the id the serving engine
    assigned to the call; both the chat and the Responses formats keep that
    id. Any other item is identified by its ``id``.
    """
    if item.get("type") in ("function_call", "custom_tool_call"):
        return str(item.get("call_id") or "")
    return str(item.get("id") or "")


def _tool_name_key(name: object) -> str:
    """Return a tool name without the namespace prefix the streaming sanitizer flattens in.

    A namespaced Responses tool reaches the chat backend as
    ``<namespace>__<name>`` and is recorded that way in the entry, while the
    client, and a transcript rebuilt from the client's files, keeps the bare
    name with the namespace in a separate field. Two bare names that differ
    only before their own last ``__`` compare equal here; the witness also
    requires the served id (and, except for OpenCode's placeholder, the
    canonical arguments) to match, so such a pair cannot be confused on its own.
    """
    return str(name or "").rsplit(NAMESPACE_TOOL_DELIMITER, 1)[-1]


def _item_content_key(item: dict) -> tuple:
    """Return the content of one model-authored item in a dialect-independent form.

    A tool call is its name (without any namespace prefix) and canonical
    arguments; a message is its typed content parts (``_content_of`` reads a
    plain string and a list of typed parts alike).
    """
    if item.get("type") == "function_call":
        return ("function_call", _tool_name_key(item.get("name")), canonicalize_tool_arguments(item.get("arguments")))
    if item.get("type") == "custom_tool_call":
        return ("custom_tool_call", _tool_name_key(item.get("name")), canonicalize_tool_arguments(item.get("input")))
    return ("message", tuple(_content_of(item.get("content"))))


def _entry_items_by_served_id(entry: TokenEntry) -> dict[str, tuple]:
    """Map every served id in an entry's recorded output to that item's content key.

    The map covers Responses items (a message's ``id``, a tool call's
    ``call_id``) and the tool calls nested in a chat assistant message's
    ``tool_calls`` list.
    """
    keyed: dict[str, tuple] = {}
    for item in entry.output_items:
        if not isinstance(item, dict):
            continue
        served = _served_item_id(item)
        if served:
            keyed[served] = _item_content_key(item)
        for call in item.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("id"):
                function = call.get("function") or {}
                keyed[str(call["id"])] = (
                    "function_call",
                    _tool_name_key(function.get("name")),
                    canonicalize_tool_arguments(function.get("arguments")),
                )
    return keyed


def _placeholder_tool_names(output: list, last: dict) -> frozenset[str]:
    """Return the recorded tool names ``last`` can stand for when it is OpenCode's unavailable-tool placeholder.

    The served call was the tool the placeholder names, or the placeholder tool itself when the model called it
    and OpenCode rewrote its error. Only ``last``'s own name, namespace, call id and arguments are read. The set is
    empty for any other item; when a reasoning item follows ``last``, because a later call whose only output is
    reasoning produced it; and when another model-authored item in the transcript carries the same call id,
    because once arguments are not compared a reused id cannot name one call.
    """
    if (
        last.get("type") != "function_call"
        or last.get("namespace")
        or last.get("name") != _UNAVAILABLE_TOOL_PLACEHOLDER
    ):
        return frozenset()
    served = _served_tool_name(_UNAVAILABLE_TOOL_PLACEHOLDER, last.get("arguments"))
    call_id = last.get("call_id")
    if served == _UNAVAILABLE_TOOL_PLACEHOLDER or not isinstance(call_id, str) or not call_id:
        return frozenset()
    for item in reversed(output):
        if item is last:
            break
        if isinstance(item, dict) and item.get("type") == "reasoning":
            return frozenset()
    for item in output:
        if item is last or not isinstance(item, dict) or not _is_assistant_authored(item):
            continue
        try:
            if any(other == call_id for other, _, _ in _tools_of(item)):
                return frozenset()
        except (TypeError, ValueError):
            return frozenset()
    return frozenset({_tool_name_key(served), _UNAVAILABLE_TOOL_PLACEHOLDER})


def _item_id_witness(
    entries: list[TokenEntry], response: dict, reasons: list[str], identified: set[str]
) -> tuple[str, TokenEntry] | None:
    """The item-id witness: the served id of the response's last model-authored item.

    The model server assigns an id to every output item it returns. A harness
    that rebuilds its transcript from its own session files keeps those ids
    even when it never records the response id, so the transcript's last
    model-authored item names the call that produced it. Tool outputs or user
    turns that follow it are not model output, so they do not change which
    item is last.

    An id alone does not name a call. The entry's item with that id must also
    carry the same content (the tool's name and canonical arguments, or the
    message's content parts), so that a reused or colliding id cannot name a
    call whose output the transcript does not end with. OpenCode's
    unavailable-tool placeholder replaces the served call's name and arguments,
    so it may instead match a recorded call to either name in
    ``_placeholder_tool_names`` whatever its arguments. An item whose id no
    entry recorded, such as a message the harness composed itself, abstains
    rather than naming an earlier call. A call matched as the single entry is
    added to ``identified``: the witness singled it out rather than collapsing
    token-identical twins to the smallest call id.
    """
    output = response.get("output")
    if not isinstance(output, list):
        return None
    last = next((item for item in reversed(output) if isinstance(item, dict) and _is_assistant_authored(item)), None)
    if last is None:
        return None
    item_id = _served_item_id(last)
    if not item_id:
        reasons.append("last_item_has_no_id")
        return None
    try:
        wanted = _item_content_key(last)
        placeholder_names = _placeholder_tool_names(output, last)
    except ValueError:
        reasons.append("last_item_unfingerprintable")
        return None
    matches: list[TokenEntry] = []
    content_mismatch = False
    for entry in entries:
        # A token-free custody row records fingerprints and ids, not output
        # items, so this witness cannot read it and abstains from it.
        if _is_custody_row(entry):
            continue
        try:
            recorded = _entry_items_by_served_id(entry).get(item_id)
        except ValueError:
            continue
        if recorded is None:
            continue
        if recorded == wanted or (recorded[0] == "function_call" and recorded[1] in placeholder_names):
            matches.append(entry)
        else:
            content_mismatch = True
    if not matches:
        reasons.append("item_id_content_mismatch" if content_mismatch else "item_id_no_match")
        return None
    winner = _collapse_identical(matches)
    if winner is None:
        reasons.append("item_id_ambiguous")
        return None
    if len(matches) == 1:
        identified.add(winner.model_call_id)
    return ("item_id", winner)


def _content_witness(
    entries: list[TokenEntry], response: dict, reasons: list[str], identified: set[str]
) -> tuple[str, TokenEntry] | None:
    """The content witness: fingerprint the response's model-authored items.

    The first three readings of one response must compete, not race. A
    full transcript matches an entry's cumulative fingerprint (the
    model-authored spine of request context + that call's output); a
    final-turn-only response matches the fingerprint of one entry's own
    output; a merged transcript's trailing model-authored block matches the
    terminal call's own output. The readings can name different calls — a
    first call's cumulative fingerprint IS its own-output fingerprint, because
    non-model turns never contribute — so candidates from all keys pool before
    the ambiguity decision. A call matched as the single entry is added to
    ``identified``, as in ``_item_id_witness``.

    If those readings find no candidates, the fourth compares the complete
    trailing turn with each entry's output, ignoring only tool arguments.
    A unique sequence reports ``content_tool_ids``; distinct matching sequences
    abstain as ``tool_ids_ambiguous``. IDs reused in earlier transcript turns
    abstain as ``tool_ids_reused`` because those IDs cannot identify a call.
    Custody rows have no output items and cannot supply this fourth reading.
    """
    output = response.get("output")
    if not isinstance(output, list) or not output:
        reasons.append("response_has_no_output")
        return None
    items = [item for item in output if isinstance(item, dict)]
    try:
        target = assistant_fingerprint(items)
    except (TypeError, ValueError):
        reasons.append("response_output_unfingerprintable")
        return None
    if not target:
        reasons.append("no_model_authored_output")
        return None

    # Third reading: the transcript's trailing model-authored block.
    # A merged multi-turn transcript hashes over every model turn, so it can
    # only match a cumulative fingerprint — which requires a lineage-aware
    # writer. The final block of consecutive model-authored items is the
    # terminal call's own output, matchable on any base. A transcript ending
    # in a non-model item (a pending tool result) has no trailing block and
    # skips this reading rather than matching the wrong call.
    trailing: list[dict] = []
    for item in reversed(items):
        if not _is_assistant_authored(item) and item.get("type") != "reasoning":
            break
        trailing.append(item)
    trailing.reverse()
    tail = ""
    if trailing and len(trailing) != len(items):
        try:
            tail = assistant_fingerprint(trailing)
        except (TypeError, ValueError):
            tail = ""

    matches: dict[str, TokenEntry] = {}
    # The adapter sets this response field. Ordinary response metadata can echo caller-supplied values.
    split_text = _TERMINAL_TEXT_KEY in response
    if split_text:
        # The bare answer may also be the entire output of an unrelated call. Once bound to
        # the final message, the original text identifies an own output, never a continuation.
        hint = response[_TERMINAL_TEXT_KEY]
        last = next((item for item in reversed(items) if item.get("type") != "reasoning"), {})
        prefix = f"{FINGERPRINT_VERSION}:{assistant_fingerprint([last])}:"
        if last.get("type") != "message" or not isinstance(hint, str) or not hint.startswith(prefix):
            reasons.append("terminal_text_mismatch")
            return None
        target = hint[len(prefix) :]
        if not target:
            reasons.append("terminal_text_source_unknown")
            return None
        tail = ""
    cumulative_hit = False
    custody_hit = False
    for entry in entries:
        continuation = getattr(entry, "continuation_fingerprint", None)
        version = getattr(entry, "fingerprint_version", None)
        if _is_custody_row(entry):
            # Custody rows record both fingerprints at commit time, so a row
            # stamped with a different canonicalization version never matches.
            if version != FINGERPRINT_VERSION:
                continue
            output_fingerprint = getattr(entry, "output_fingerprint", None)
            if not split_text and continuation and continuation == target:
                matches[entry.model_call_id] = entry
                custody_hit = True
            if output_fingerprint and (output_fingerprint == target or (tail and output_fingerprint == tail)):
                matches[entry.model_call_id] = entry
                custody_hit = True
            continue
        if (
            not split_text
            and continuation
            and continuation == target
            and (version is None or version == FINGERPRINT_VERSION)
        ):
            matches[entry.model_call_id] = entry
            cumulative_hit = True
        if entry.output_items:
            try:
                own = assistant_fingerprint(list(entry.output_items))
            except (TypeError, ValueError):
                continue
            if own and (own == target or (tail and own == tail)):
                matches[entry.model_call_id] = entry
    winner = _collapse_identical(list(matches.values()))
    if winner is not None:
        if len(matches) == 1:
            identified.add(winner.model_call_id)
        if custody_hit:
            # Custody manifests label all three readings as one witness.
            return ("content", winner)
        return ("content_cumulative" if cumulative_hit else "content_output", winner)
    if not matches and not split_text:
        # Fourth reading: the complete trailing model turn, ignoring only tool
        # arguments. Tool IDs alone cannot corroborate changed/missing output
        # or an uncaptured final assistant message (the #3972 witness contract).
        target_turns = echoed_tool_call_turn_fingerprints(trailing)
        if target_turns:
            trailing_ids = {call_id for item in trailing for call_id, _, _ in _tools_of(item)}
            earlier_ids = {
                call_id
                for item in items[: len(items) - len(trailing)]
                if _is_assistant_authored(item)
                for call_id, _, _ in _tools_of(item)
            }
            if trailing_ids & earlier_ids:
                reasons.append("tool_ids_reused")
                return None
            id_matches: dict[str, TokenEntry] = {}
            for entry in entries:
                if _is_custody_row(entry) or not entry.output_items:
                    continue
                try:
                    own_turn = tool_call_turn_fingerprint(list(entry.output_items))
                except (TypeError, ValueError):
                    continue
                if own_turn in target_turns:
                    id_matches[entry.model_call_id] = entry
            winner = _collapse_identical(list(id_matches.values()))
            if winner is not None:
                if len(id_matches) == 1:
                    identified.add(winner.model_call_id)
                return ("content_tool_ids", winner)
            if id_matches:
                reasons.append("tool_ids_ambiguous")
                return None
    reasons.append("content_ambiguous" if matches else "no_content_match")
    return None
