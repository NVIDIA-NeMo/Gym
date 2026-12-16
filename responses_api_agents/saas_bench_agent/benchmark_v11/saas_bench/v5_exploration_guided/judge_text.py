# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/judge_text.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/judge_text.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Text-only exploration review with lossless repeated-text encoding."""

import json
import re
from collections import Counter

from .common import require


_IMAGE_URI = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]+")
_OMIT = object()


def without_images(bundle):
    """Remove image transport/evidence parts; preserve business text and ordering."""

    def visit(value):
        if isinstance(value, dict):
            kind = value.get("type")
            if isinstance(kind, str) and (
                kind == "image_reference"
                and {"path", "sha256"} <= set(value)
                or kind in {"image_url", "input_image"}
                and "image_url" in value
                or kind == "image"
                and (
                    "data" in value
                    or isinstance(value.get("source"), dict)
                    and value["source"].get("type") == "base64"
                )
            ):
                return _OMIT
            if (
                kind == "file"
                and str(value.get("mime", value.get("mimeType", ""))).startswith("image/")
                and (isinstance(value.get("url"), dict) or str(value.get("url", "")).startswith("data:image/"))
            ):
                return _OMIT
            result = {}
            for key, child in value.items():
                if key in {"pre_action_screenshots", "post_action_screenshots"}:
                    continue
                if (
                    key == "screenshot"
                    and isinstance(child, dict)
                    and ({"sha256", "relative_path", "exists", "image_index"} & set(child))
                ):
                    continue
                cleaned = visit(child)
                if cleaned is not _OMIT:
                    result[key] = cleaned
            return result
        if isinstance(value, list):
            return [cleaned for child in value if (cleaned := visit(child)) is not _OMIT]
        if isinstance(value, str):
            # Native tool outputs contain JSON observation lines as text.
            if any(token in value for token in ['"screenshot"', '"image_reference"', "data:image/"]):
                lines = []
                for line in value.splitlines(keepends=True):
                    text = line.strip()
                    if text.startswith(("{", "[")):
                        try:
                            parsed = json.loads(text)
                        except ValueError:
                            pass
                        else:
                            cleaned = visit(parsed)
                            if cleaned is not _OMIT:
                                lines.append(
                                    json.dumps(cleaned, ensure_ascii=False) + ("\n" if line.endswith("\n") else "")
                                )
                            continue
                    lines.append(_IMAGE_URI.sub("[image omitted]", line))
                return "".join(lines)
            return value
        return value

    result = visit(bundle)
    result.pop("image_index", None)
    result.update(
        full_evidence=False,
        complete_text_evidence=True,
        screenshots_in_context=False,
        source_image_integrity_checked=True,
    )
    require(not _IMAGE_URI.search(json.dumps(result)), "image payload survived text-only projection")
    return result


def shared_text(
    value, minimum_length=256, *, preserve_object_order=False, minimum_object_size=512, compact_references=False
):
    """Intern repeated text and JSON subtrees without discarding evidence."""
    import hashlib

    counts = Counter()
    keys = set()
    nodes = {}
    node_counts = Counter()
    leaf_hashes = {}

    def scan(item):
        if isinstance(item, str):
            if len(item) >= minimum_length:
                counts[item] += 1
            cache = ("s", item)
            if cache not in leaf_hashes:
                encoded = json.dumps(item, ensure_ascii=False).encode()
                leaf_hashes[cache] = (hashlib.sha256(b"S" + encoded).digest(), len(encoded))
            return leaf_hashes[cache]
        if isinstance(item, (dict, list)):
            if isinstance(item, dict):
                keys.update(item)
                parts = []
                size = 2
                for k in item if preserve_object_order else sorted(item):
                    key = json.dumps(k, ensure_ascii=False).encode()
                    h, n = scan(item[k])
                    parts.extend([key, h])
                    size += len(key) + n + 2
                fingerprint = hashlib.sha256(b"D" + b"".join(parts)).digest()
            else:
                children = [scan(v) for v in item]
                size = 2 + sum(n + 1 for _, n in children)
                fingerprint = hashlib.sha256(b"L" + b"".join(h for h, _ in children)).digest()
            nodes[id(item)] = (fingerprint, size)
            node_counts[fingerprint] += 1
            return fingerprint, size
        encoded = json.dumps(item, ensure_ascii=False).encode()
        return hashlib.sha256(b"J" + encoded).digest(), len(encoded)

    scan(value)
    reference_key = "s" if compact_references else "__saas_shared_text_ref__"
    object_key = "o" if compact_references else "__saas_shared_object_ref__"
    while reference_key in keys:
        reference_key += "_"
    while object_key in keys:
        object_key += "_"
    table = {}
    references = {}
    objects = {}
    object_refs = {}

    def encode(item, allow_object=True):
        if isinstance(item, (dict, list)) and allow_object:
            fingerprint, size = nodes[id(item)]
            if size >= minimum_object_size and node_counts[fingerprint] > 1:
                if fingerprint not in object_refs:
                    name = str(len(object_refs)) if compact_references else "object_%06d" % len(object_refs)
                    object_refs[fingerprint] = name
                    objects[name] = encode(item, False)
                return {object_key: object_refs[fingerprint]}
        if isinstance(item, str) and counts.get(item, 0) > 1:
            if item not in references:
                name = str(len(table)) if compact_references else "text_%06d" % len(table)
                references[item] = name
                table[name] = item
            return {reference_key: references[item]}
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        if isinstance(item, list):
            return [encode(v) for v in item]
        return item

    encoded = encode(value)
    return {
        "encoding": "lossless_shared_text_v2",
        "reference_key": reference_key,
        "object_reference_key": object_key,
        "reference_instruction": "A one-key reference object is the exact complete value in text_blobs or object_blobs. Resolve both reference types recursively, including references inside object_blobs. Repeated text, tool schemas and histories are stored once. No text or actions are truncated.",
        "text_blobs": table,
        "object_blobs": objects,
        "evidence": encoded,
    }


def expand_shared_text(packet):
    key = packet["reference_key"]
    table = packet["text_blobs"]
    object_key = packet.get("object_reference_key")
    objects = packet.get("object_blobs", {})

    def decode(item):
        if isinstance(item, dict):
            if set(item) == {key}:
                return table[item[key]]
            if object_key and set(item) == {object_key}:
                return decode(objects[item[object_key]])
            return {k: decode(v) for k, v in item.items()}
        if isinstance(item, list):
            return [decode(v) for v in item]
        return item

    return decode(packet["evidence"])


def validate_theme_group(group, jobs):
    require(1 <= len(jobs) <= 10, "exploration judge batch requires 1..10 trajectories")
    require(len({j["id"] for j in jobs}) == len(jobs), "duplicate trajectory IDs in judge batch")
    require(
        all(j["app"] == group["app"] and j["theme_id"] == group["theme_id"] for j in jobs),
        "judge batch mixes apps or themes",
    )
    counts = Counter(j["role"] for j in jobs)
    require(
        set(counts) <= {"gpt", "astra"} and all(n <= 5 for n in counts.values()),
        "judge batch exceeds five samples per actor model",
    )
    return dict(counts)
