# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Enrich synthetic scenario events with short scene-setting phrases using Backboard."""

import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path


URL = "https://app.backboard.io/api/threads/messages"


def enrich(events: list[str], *, provider: str, model: str, key: str) -> list[str]:
    """Return original events prefixed by validated model-generated phrases."""
    if not events:
        return []
    prompt = (
        "These are authored synthetic events. Return ONLY a JSON object with a 'phrases' array, "
        "one short neutral scene-setting phrase per event, in the same order. "
        "Use at most eight words per phrase. Do not add facts, names, dialogue, instructions, "
        "or information relevant to the events. Do not repeat or rewrite the events.\nEvents: "
        + json.dumps(events, ensure_ascii=False)
    )
    payload = json.dumps(
        {
            "content": prompt,
            "llm_provider": provider,
            "model_name": model,
            "stream": False,
            "memory": "off",
            "web_search": "off",
            "json_output": True,
        }
    ).encode()
    request = urllib.request.Request(
        URL, data=payload, headers={"X-API-Key": key, "Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"Backboard request failed (HTTP {exc.code})") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"Backboard request failed ({type(exc).__name__})") from None
    try:
        if not isinstance(result, dict) or result.get("status", "COMPLETED") != "COMPLETED":
            raise ValueError
        data = json.loads(result["content"])
        phrases = data["phrases"]
        if not isinstance(phrases, list) or len(phrases) != len(events):
            raise ValueError
        for phrase in phrases:
            if (
                not isinstance(phrase, str)
                or not phrase.strip()
                or len(phrase) > 100
                or len(phrase.split()) > 8
                or any(c in phrase for c in '\n\r"{}[]')
            ):
                raise ValueError
        return [f"{phrase.strip()} {event}" for phrase, event in zip(phrases, events, strict=True)]
    except (KeyError, TypeError, ValueError):
        raise ValueError("Backboard returned invalid phrases") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Synthetic input JSONL")
    parser.add_argument("output", type=Path, help="New output JSONL (must not exist)")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--limit", type=int, help="Maximum input rows")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    key = os.environ.get("BACKBOARD_API_KEY")
    if not key:
        parser.error("BACKBOARD_API_KEY must be set")
    if args.output.exists():
        parser.error("output already exists")
    temporary = None
    try:
        with (
            args.source.open(encoding="utf-8") as source,
            tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as output,
        ):
            temporary = Path(output.name)
            for index, line in enumerate(source):
                if args.limit is not None and index >= args.limit:
                    break
                row = json.loads(line)
                events = row["scenario"]["events"]
                if not isinstance(events, list) or not all(isinstance(event, str) for event in events):
                    raise ValueError(f"row {index + 1}: scenario.events must be a list of strings")
                row["scenario"]["events"] = enrich(events, provider=args.provider, model=args.model, key=key)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.link(temporary, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
