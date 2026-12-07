# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/workflow_encoding.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/workflow_encoding.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Lossless workflow-only interning of JSON embedded inside evidence strings."""

import difflib
import json

from .common import require
from .judge_text import expand_shared_text, shared_text


def encode_workflow_evidence(value, *, dense=False, sequence_prefixes=False):
    # A private tag cannot collide with any original literal/key.
    literal = json.dumps(value, ensure_ascii=False)
    tag = "__saas_workflow_string__"
    while tag in literal:
        tag += "_"

    def visit(item, depth=0):
        if isinstance(item, dict):
            return {k: visit(v, depth) for k, v in item.items()}
        if isinstance(item, list):
            return [visit(v, depth) for v in item]
        if not isinstance(item, str) or len(item) < 256 or depth >= 12:
            return item
        # JSON observations may have an evidence-marker prefix. Preserve it,
        # all whitespace, string escaping and the original serializer exactly.
        candidates = [0]
        candidates += [i for i, c in enumerate(item[:256]) if c in "{[" and i]
        for start in candidates:
            prefix = item[:start]
            body = item[start:]
            stripped = body.strip()
            if not stripped or stripped[0] not in '{["':
                continue
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                continue
            if not isinstance(parsed, (dict, list, str)):
                continue
            for ascii_only in (False, True):
                for compact in (False, True):
                    kwargs = {"ensure_ascii": ascii_only}
                    if compact:
                        kwargs["separators"] = (",", ":")
                    if json.dumps(parsed, **kwargs) == stripped:
                        lead = body[: len(body) - len(body.lstrip())]
                        trail = body[len(body.rstrip()) :]
                        return {
                            tag: "json",
                            "prefix": prefix + lead,
                            "suffix": trail,
                            "ascii": ascii_only,
                            "compact": compact,
                            "value": visit(parsed, depth + 1),
                        }
        # A tool result often contains multiple JSON observation lines.
        lines = item.splitlines(keepends=True)
        if len(lines) > 1:
            encoded = [visit(line, depth + 1) for line in lines]
            if any(not isinstance(line, str) for line in encoded):
                return {tag: "concat", "parts": encoded}
        return item

    packet = shared_text(
        visit(value),
        preserve_object_order=True,
        minimum_length=32 if dense else 256,
        minimum_object_size=128 if dense else 512,
        compact_references=dense,
    )
    # Consecutive DOM snapshots commonly differ by only a few lines. Keep
    # their exact contents via backwards-only line-copy references.
    originals = dict(packet["text_blobs"])
    previous = []
    for name, text in originals.items():
        if len(text) < 1024:
            continue
        lines = text.splitlines(keepends=True)
        best = text
        best_size = len(json.dumps(text, ensure_ascii=False))
        for base in reversed(previous[-24:]):
            other = originals[base]
            if not 0.4 < len(other) / len(text) < 2.5:
                continue
            source = other.splitlines(keepends=True)
            if other[:40] != text[:40] and len(set(source[:12]) & set(lines[:12])) < 3:
                continue
            matcher = difflib.SequenceMatcher(None, source, lines)
            parts = []
            for op, a, b, c, d in matcher.get_opcodes():
                if op == "equal":
                    parts.append([a, b])
                elif op in ("insert", "replace"):
                    parts.append("".join(lines[c:d]))
            delta = {tag: "line_copy", "base": base, "parts": parts}
            size = len(json.dumps(delta, ensure_ascii=False))
            if size < best_size * 0.8 and best_size - size > 256:
                best, best_size = delta, size
        packet["text_blobs"][name] = best
        previous.append(name)
    packet["encoding"] = "lossless_workflow_json_text_v2" if dense else "lossless_workflow_json_text_v1"
    packet["string_encoding_key"] = tag
    packet["reference_instruction"] += (
        " After resolving shared references, an object with the string_encoding_key"
        " tag represents original STRING content: json means prefix + JSON(value)"
        " + suffix (ascii selects ensure_ascii, compact selects compact separators);"
        " concat means join all decoded parts in order. Decode recursively."
        " In text_blobs, line_copy means reconstruct the base text blob, split"
        " into lines KEEPING line endings, and join parts in order: [a,b] copies"
        " base lines a through b-1 (zero-based); a string part is literal text."
        " These strings and their structured counterparts contain identical evidence."
        " All original values, ordering, actions and screenshots are retained."
    )
    require(expand_workflow_evidence(packet) == value, "workflow encoding lost evidence")
    if sequence_prefixes:
        packet = encode_sequence_prefixes(packet)
        require(expand_workflow_evidence(packet) == value, "sequence encoding changed evidence")
    return packet


def encode_sequence_prefixes(value):
    """Factor growing history arrays using exact, backwards-only prefix copies."""
    literal = json.dumps(value, ensure_ascii=False)
    tag = "__sequence_ref__"
    while tag in literal:
        tag += "_"
    dtag = "__dictionary_ref__"
    while dtag in literal:
        dtag += "_"
    table = {}
    groups = {}
    dictionaries = {}
    dictionary_groups = {}
    exact_dictionaries = {}

    def compact(v):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))

    def visit(item):
        if isinstance(item, dict):
            values = {k: visit(v) for k, v in item.items()}
            raw = compact(values)
            if not 2 <= len(values) <= 64 or len(raw) < 128:
                return values
            if raw in exact_dictionaries:
                return {dtag: exact_dictionaries[raw]}
            shape = tuple(values)
            signatures = {k: compact(v) for k, v in values.items()}
            best = {"value": values}
            size = len(compact(best))
            for base, previous in dictionary_groups.get(shape, [])[-32:]:
                changes = {k: values[k] for k in values if signatures[k] != previous[k]}
                candidate = {"base": base, "set": changes}
                candidate_size = len(compact(candidate))
                if candidate_size + 32 < size:
                    best = candidate
                    size = candidate_size
            name = str(len(dictionaries))
            dictionaries[name] = best
            dictionary_groups.setdefault(shape, []).append((name, signatures))
            exact_dictionaries[raw] = name
            return {dtag: name}
        if not isinstance(item, list):
            return item
        values = [visit(v) for v in item]
        if len(values) < 8 or len(compact(values)) < 256:
            return values
        signatures = [compact(v) for v in values]
        group = tuple(signatures[:4])
        best = values
        size = len(compact(values))
        for base, previous in groups.get(group, [])[-32:]:
            count = 0
            for left, right in zip(signatures, previous):
                if left != right:
                    break
                count += 1
            if count < 4:
                continue
            candidate = {"base": base, "take": count, "tail": values[count:]}
            candidate_size = len(compact(candidate))
            if candidate_size + 32 < size:
                best = candidate
                size = candidate_size
        name = str(len(table))
        table[name] = best
        groups.setdefault(group, []).append((name, signatures))
        return {tag: name}

    packet = visit(value)
    result = {
        "encoding": "lossless_workflow_json_text_v3",
        "sequence_reference_key": tag,
        "dictionary_reference_key": dtag,
        "sequence_instruction": "Resolve sequence references using sequence_blobs: a blob is either an array or {base,take,tail}, copying the first take elements of the decoded earlier base array then appending tail. Resolve dictionary references using dictionary_blobs: {value:dictionary} is literal; {base,set} copies the earlier base dictionary, replacing exactly the keys in set while preserving key order. Both types may contain the other. References are acyclic and backwards within each table. Then resolve the inner packet workflow text/object/JSON encoding normally. No original history, text, action, field or screenshot is omitted.",
        "sequence_blobs": table,
        "dictionary_blobs": dictionaries,
        "packet": packet,
    }
    # Compact the frequent one-key reference objects without changing literals.
    import re

    marker = "~"
    while re.search(re.escape(marker) + r"[osdq][0-9]+", literal):
        marker += "~"
    tokens = {
        marker + "o": value["object_reference_key"],
        marker + "s": value["reference_key"],
        marker + "d": dtag,
        marker + "q": tag,
    }
    reverse = {v: k for k, v in tokens.items()}

    def short(item):
        if isinstance(item, dict):
            if len(item) == 1:
                key = next(iter(item))
                v = item[key]
                if key in reverse and isinstance(v, str) and v.isdigit():
                    return reverse[key] + v
            return {k: short(v) for k, v in item.items()}
        if isinstance(item, list):
            return [short(v) for v in item]
        return item

    result = short(result)
    result["reference_tokens"] = tokens
    result["reference_token_instruction"] = (
        "First expand every string consisting of a reference_tokens prefix followed by decimal digits into the one-key object {mapped_key: digits_as_string}. Original literal strings cannot collide. Then resolve dictionary/sequence references and the inner packet exactly as instructed."
    )
    # A shared ordered-key schema avoids repeating long UI field names per row.
    shaped_literal = compact(result)
    shape_marker = "^"
    while re.search(re.escape(shape_marker) + r"[0-9]+", shaped_literal):
        shape_marker += "^"
    shapes = {}
    shape_ids = {}

    def shape(item):
        if isinstance(item, dict):
            keys = tuple(item)
            if keys not in shape_ids:
                name = str(len(shapes))
                shape_ids[keys] = name
                shapes[name] = list(keys)
            return [shape_marker + shape_ids[keys]] + [shape(v) for v in item.values()]
        if isinstance(item, list):
            return [shape(v) for v in item]
        return item

    body = shape(result)
    return {
        "encoding": "lossless_workflow_json_text_v3",
        "shape_marker": shape_marker,
        "shapes": shapes,
        "shape_instruction": "FIRST restore ordered dictionaries: any array whose first element is shape_marker immediately followed by a decimal schema ID represents a dictionary. Zip shapes[ID] keys with its remaining values, recursively restoring values. Other arrays remain arrays. No original array can collide with these markers. THEN follow the restored packet compact-reference, dictionary-delta, sequence-prefix and inner lossless workflow instructions. All keys and values are retained exactly.",
        "shaped_packet": body,
    }


def expand_sequence_prefixes(packet):
    if "shaped_packet" in packet:
        import re

        marker = packet["shape_marker"]
        shapes = packet["shapes"]

        def unshape(item):
            if isinstance(item, list):
                if (
                    item
                    and isinstance(item[0], str)
                    and item[0].startswith(marker)
                    and re.fullmatch(r"[0-9]+", item[0][len(marker) :])
                ):
                    name = item[0][len(marker) :]
                    require(name in shapes and len(shapes[name]) == len(item) - 1, "invalid dictionary shape")
                    return {k: unshape(v) for k, v in zip(shapes[name], item[1:])}
                return [unshape(v) for v in item]
            return item

        packet = unshape(packet["shaped_packet"])
    if "reference_tokens" in packet:
        import re

        tokens = packet["reference_tokens"]

        def restore(item):
            if isinstance(item, str):
                for prefix, key in tokens.items():
                    if item.startswith(prefix) and re.fullmatch(r"[0-9]+", item[len(prefix) :]):
                        return {key: item[len(prefix) :]}
                return item
            if isinstance(item, dict):
                return {k: restore(v) for k, v in item.items()}
            if isinstance(item, list):
                return [restore(v) for v in item]
            return item

        packet = restore({k: v for k, v in packet.items() if k != "reference_tokens"})
    tag = packet["sequence_reference_key"]
    table = packet["sequence_blobs"]
    cache = {}
    active = set()
    dtag = packet.get("dictionary_reference_key")
    dictionaries = packet.get("dictionary_blobs", {})
    dcache = {}
    dactive = set()

    def dictionary(name):
        if name in dcache:
            return dcache[name]
        require(name in dictionaries and name not in dactive, "invalid/cyclic dictionary reference")
        dactive.add(name)
        entry = dictionaries[name]
        if set(entry) == {"value"}:
            require(isinstance(entry["value"], dict), "invalid dictionary literal")
            value = {k: visit(v) for k, v in entry["value"].items()}
        else:
            require(
                set(entry) == {"base", "set"} and int(entry["base"]) < int(name) and isinstance(entry["set"], dict),
                "invalid dictionary delta",
            )
            base = dictionary(entry["base"])
            require(set(entry["set"]) <= set(base), "dictionary delta changes key order/scope")
            changes = {k: visit(v) for k, v in entry["set"].items()}
            value = {k: changes[k] if k in changes else v for k, v in base.items()}
        dactive.remove(name)
        dcache[name] = value
        return value

    def sequence(name):
        if name in cache:
            return cache[name]
        require(name in table and name not in active, "invalid/cyclic sequence reference")
        active.add(name)
        entry = table[name]
        if isinstance(entry, list):
            value = visit(entry)
        else:
            require(set(entry) == {"base", "take", "tail"} and type(entry["take"]) is int, "invalid prefix entry")
            require(int(entry["base"]) < int(name), "sequence prefix must reference an earlier array")
            base = sequence(entry["base"])
            require(0 <= entry["take"] <= len(base) and isinstance(entry["tail"], list), "invalid prefix range")
            value = base[: entry["take"]] + visit(entry["tail"])
        active.remove(name)
        cache[name] = value
        return value

    def visit(item):
        if isinstance(item, dict):
            if set(item) == {tag}:
                return sequence(item[tag])
            if dtag and set(item) == {dtag}:
                return dictionary(item[dtag])
            return {k: visit(v) for k, v in item.items()}
        if isinstance(item, list):
            return [visit(v) for v in item]
        return item

    return visit(packet["packet"])


def expand_workflow_evidence(packet):
    if packet.get("encoding") == "lossless_workflow_json_text_v3":
        packet = expand_sequence_prefixes(packet)
    tag = packet["string_encoding_key"]
    blobs = {}
    for name, text in packet["text_blobs"].items():
        if isinstance(text, dict) and text.get(tag) == "line_copy":
            lines = blobs[text["base"]].splitlines(keepends=True)
            text = "".join("".join(lines[p[0] : p[1]]) if isinstance(p, list) else p for p in text["parts"])
        blobs[name] = text

    def visit(item):
        if isinstance(item, dict):
            if item.get(tag) == "json":
                kwargs = {"ensure_ascii": item["ascii"]}
                if item["compact"]:
                    kwargs["separators"] = (",", ":")
                return item["prefix"] + json.dumps(visit(item["value"]), **kwargs) + item["suffix"]
            if item.get(tag) == "concat":
                return "".join(visit(part) for part in item["parts"])
            return {k: visit(v) for k, v in item.items()}
        if isinstance(item, list):
            return [visit(v) for v in item]
        return item

    return visit(expand_shared_text({**packet, "text_blobs": blobs}))
