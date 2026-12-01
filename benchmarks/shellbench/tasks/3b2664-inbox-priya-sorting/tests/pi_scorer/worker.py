"""Judge execution inside Harbor's agent container; labels are never available here."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from contract import parse_verdict, unique_object
from evidence import validate_checks
from identity import runtime_identity
from prompts import correction_prompt, item_prompt, protocol_hash, verification_prompt, verification_timing


LOGS = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")) / "judge"
INPUT = Path("/tmp/shellbench-judge/input")
VERDICT = Path("/tmp/shellbench-judge/verdict.json")


def write(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def pi_command(config: dict[str, Any], prompt: str) -> list[str]:
    provider, model = config["model"].split("/", 1)
    return [
        "pi",
        "--mode",
        "json",
        "--offline",
        "-nc",
        "-ns",
        "-ne",
        "-np",
        "--no-themes",
        "--no-approve",
        "--session",
        str(LOGS / "judge-session.jsonl"),
        "--provider",
        "judge-endpoint" if config["base_url"] else provider,
        "--model",
        model,
        "--thinking",
        config["thinking"],
        "--tools",
        "read,grep,find,ls,bash,write",
        prompt,
    ]


def setup_pi(config: dict[str, Any]) -> dict[str, str]:
    version = subprocess.check_output(["pi", "--version"], text=True).strip()
    if version != config["pi_version"]:
        raise ValueError(f"Pi version mismatch: expected {config['pi_version']}, got {version}")
    root = Path("/tmp/judge-pi")
    root.mkdir(mode=0o700, exist_ok=True)
    if config.get("pi_settings"):
        write(root / "settings.json", config["pi_settings"])
    metadata = config.get("model_metadata", {})
    if config["base_url"]:
        write(
            root / "models.json",
            {
                "providers": {
                    "judge-endpoint": {
                        "baseUrl": config["base_url"],
                        "api": config.get("api", "openai-completions"),
                        "apiKey": "$" + config["api_key_env"],
                        "models": [
                            {
                                "id": config["model"].split("/", 1)[1],
                                "reasoning": config["thinking"] != "off",
                                **metadata,
                            }
                        ],
                    }
                }
            },
        )
    elif metadata:
        provider, model = config["model"].split("/", 1)
        write(root / "models.json", {"providers": {provider: {"modelOverrides": {model: metadata}}}})
    return {**os.environ, "PI_CODING_AGENT_DIR": str(root)}


def incomplete_json_tail(text: str, error: json.JSONDecodeError) -> bool:
    """Recognize an unfinished JSON prefix, not an already malformed record."""
    tail = text[error.pos :]
    if error.pos == len(text) or error.msg.startswith("Unterminated string"):
        return True
    if error.msg == "Expecting value":
        return tail == "-" or any(value.startswith(tail) for value in ("true", "false", "null"))
    if error.msg == "Expecting ',' delimiter":
        return tail in {".", "e", "E", "e+", "E+", "e-", "E-"}
    if error.msg == "Invalid \\uXXXX escape":
        digits = tail.removeprefix("u")
        return tail.startswith("u") and len(digits) < 4 and all(c in "0123456789abcdefABCDEF" for c in digits)
    return False


def pi_usage(paths: list[Path]) -> dict[str, Any]:
    usages, unsettled = [], 0
    for path in paths:
        pending = None
        raw = path.read_bytes()
        # A live writer can stop between bytes of a UTF-8 character. Decode
        # complete JSONL records strictly; leave only an incomplete final record
        # for the next poll. Never hide corruption in a completed record.
        lines = raw.split(b"\n")
        for index, encoded in enumerate(lines):
            try:
                line = encoded.decode("utf-8")
            except UnicodeDecodeError as error:
                if index == len(lines) - 1 and error.reason == "unexpected end of data" and error.end == len(encoded):
                    continue
                raise
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                if not line.strip() or (index == len(lines) - 1 and incomplete_json_tail(line, error)):
                    # The final record may still be in flight; newline-terminated
                    # records are complete and must never hide usage corruption.
                    continue
                raise
            message = event.get("message", {})
            kind = event.get("type")
            if kind == "message_start" and message.get("role") == "assistant":
                pending = message.get("usage", {})
            elif kind == "message_update" and "usage" in event:
                pending = event["usage"]
            elif kind == "message_end" and message.get("role") == "assistant":
                usages.append(message.get("usage", {}))
                pending = None
            elif kind == "compaction_end" and event.get("result", {}).get("usage"):
                usages.append(event["result"]["usage"])
        if pending is not None:
            usages.append(pending)
            unsettled += 1
    return {
        "cost_usd": sum(u.get("cost", {}).get("total", 0) for u in usages),
        "input_tokens": sum(u.get("input", 0) + u.get("cacheRead", 0) + u.get("cacheWrite", 0) for u in usages),
        "output_tokens": sum(u.get("output", 0) for u in usages),
        "unsettled_requests": unsettled,
    }


def pi_failed(path: Path) -> bool:
    """Require a settled successful turn, allowing Pi's own recovered retries."""
    last_stop, settled = None, False
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            return True
        if event.get("type") in {"agent_start", "message_start", "auto_retry_start"}:
            settled = False
        if event.get("type") == "agent_settled":
            settled = True
        message = event.get("message", {})
        if event.get("type") == "message_end" and message.get("role") == "assistant":
            last_stop = message.get("stopReason")
        if event.get("type") == "auto_retry_end" and event.get("success") is False:
            last_stop = "error"
    return not settled or last_stop != "stop"


def run_pi(config: dict[str, Any], items: list[dict]) -> None:
    """One item per user turn, one normal Pi session, host-owned aggregation."""
    if (LOGS / "judge-session.jsonl").exists():
        raise ValueError("Expected a fresh session for an independent judgment")
    timing = verification_timing(config)
    verify = timing is not None
    if verify:
        config["experimental_verification"] = True
        config["experimental_verification_timing"] = timing
    config["judge_contract_sha256"] = protocol_hash(config["instruction"], config.get("evidence_checks", False))
    write(LOGS / "judge-config.json", config)
    env = setup_pi(config)
    logs, judgments, ambiguous = [], [], []
    deadline = time.monotonic() + config.get("timeout_seconds", 1400)
    VERDICT.unlink(missing_ok=True)
    captured_files = sorted(str(path) for path in (INPUT / "output").rglob("*") if path.is_file())
    # Keep accepted draft bytes in memory so later model writes cannot replace them.
    retained_artifacts: dict[Path, bytes] = {}
    initials = []

    def retain_stage(index: int, stage: str) -> None:
        for name in ("verdict", "review", "checks"):
            retained_artifacts[LOGS / f"item-{index}-{stage}-{name}.raw"] = VERDICT.with_name(
                f"item-{name}.json"
            ).read_bytes()

    def accept(index: int, entry: dict, review: list[str]) -> None:
        judgments.append(entry)
        ambiguous.extend(review)
        write(LOGS / f"item-{index}.json", {"verdict": entry, "ambiguous_items": review})
        write(LOGS / "progress.json", {"completed": len(judgments), "total": len(items)})

    def verify_item(index: int, item: dict, initial: dict) -> tuple[dict, list[str]]:
        for path, data in retained_artifacts.items():
            path.write_bytes(data)
        result = judge_item(
            config,
            env,
            verification_prompt(config, item, index, len(items), captured_files, initial),
            item,
            index,
            logs,
            deadline,
            phase="verification",
        )
        retain_stage(index, "final")
        return result

    try:
        for index, item in enumerate(items):
            prompt = item_prompt(config, item, index, len(items), captured_files)
            entry, review = judge_item(config, env, prompt, item, index, logs, deadline)
            if verify:
                initial = {
                    "verdict": entry,
                    "ambiguous_items": review,
                    "checks": json.loads(VERDICT.with_name("item-checks.json").read_text()),
                }
                retained_artifacts[LOGS / f"item-{index}-initial.json"] = (
                    json.dumps(initial, indent=2) + "\n"
                ).encode()
                retain_stage(index, "initial")
                initials.append(initial)
                for path, data in retained_artifacts.items():
                    path.write_bytes(data)
                if timing == "after-all-items":
                    continue
                entry, review = verify_item(index, item, initial)
            accept(index, entry, review)
        if timing == "after-all-items":
            for index, (item, initial) in enumerate(zip(items, initials, strict=True)):
                entry, review = verify_item(index, item, initial)
                accept(index, entry, review)
    finally:
        # Also restore on provider/schema/deadline failure; never fall back to the draft.
        for path, data in retained_artifacts.items():
            path.write_bytes(data)
    combined = {"items": judgments}
    parse_verdict(json.dumps(combined), items)
    write(VERDICT, combined)
    write(VERDICT.with_name("label-review.json"), {"ambiguous_items": ambiguous})


def item_outputs(item: dict) -> tuple[dict, list[str]]:
    verdict = VERDICT.with_name("item-verdict.json").read_text()
    parse_verdict(verdict, [item])
    review = json.loads(VERDICT.with_name("item-review.json").read_text(), object_pairs_hook=unique_object)
    if not isinstance(review, dict) or set(review) != {"ambiguous_items"}:
        raise ValueError("Expected exactly ambiguous_items in item-review.json")
    if review["ambiguous_items"] not in ([], [item["id"]]):
        raise ValueError("Ambiguity list must be empty or contain only the current item ID")
    return json.loads(verdict)["items"][0], review["ambiguous_items"]


def judge_item(
    config: dict,
    env: dict,
    prompt: str,
    item: dict,
    index: int,
    logs: list[Path],
    deadline: float,
    *,
    phase: str = "initial",
) -> tuple[dict, list[str]]:
    if phase not in {"initial", "verification"}:
        raise ValueError("Unknown item turn phase")
    suffix = "" if phase == "initial" else "-verification"
    for attempt in range(config["max_nudges"] + 1):
        if config.get("stop_file") and Path(config["stop_file"]).exists():
            raise RuntimeError("Campaign stopped before the next paid turn")
        # A stale file from another item or attempt can never count as a submission.
        for name in ("item-verdict.json", "item-review.json", "item-checks.json"):
            VERDICT.with_name(name).unlink(missing_ok=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Judge deadline reached before next item")
        path = LOGS / f"turn-{index}{suffix}-{attempt}.jsonl"
        logs.append(path)
        path.with_suffix(".prompt.txt").write_text(prompt)
        try:
            with path.open("w") as stdout, path.with_suffix(".stderr").open("w") as stderr:
                result = subprocess.run(
                    pi_command(config, prompt),
                    cwd="/tmp/shellbench-judge",
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    stdin=subprocess.DEVNULL,
                    # Items share the session deadline. A slower source review
                    # must not get a shorter, separate per-item allowance.
                    timeout=remaining,
                )
        finally:
            write(LOGS / "judge-usage.json", pi_usage(logs))
            # The model does not own the final aggregate, including on failure.
            VERDICT.unlink(missing_ok=True)
        if result.returncode or pi_failed(path):
            raise RuntimeError("Pi process or provider failed; see agent event log")
        try:
            entry, review = item_outputs(item)
            if config.get("evidence_checks"):
                raw_checks = VERDICT.with_name("item-checks.json").read_text()
                (LOGS / f"item-{index}{suffix}-{attempt}-checks.raw").write_text(raw_checks)
                checks = json.loads(
                    raw_checks,
                    object_pairs_hook=unique_object,
                )
                write(LOGS / f"item-{index}{suffix}-{attempt}-checks.json", checks)
                validate_checks(checks, entry, INPUT / "output", document, cwd=INPUT.parent)
                write(LOGS / f"item-{index}-checks.json", checks)
            return entry, review
        except (ValueError, FileNotFoundError) as error:
            prompt = correction_prompt(config, item["id"], str(error))
    raise ValueError("Current item has no valid verdict after format corrections")


def document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
    if suffix == ".docx":
        from docx import Document

        doc = Document(path)
        return "\n".join(
            [p.text for p in doc.paragraphs]
            + [" | ".join(c.text for c in row.cells) for table in doc.tables for row in table.rows]
        )
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            return "\n".join(
                [
                    sheet.title
                    + "\n"
                    + "\n".join("\t".join("" if cell is None else str(cell) for cell in row) for row in sheet.values)
                    for sheet in book
                ]
            )
        finally:
            book.close()
    if suffix == ".pptx":
        from pptx import Presentation

        return "\n".join(
            shape.text for slide in Presentation(path).slides for shape in slide.shapes if shape.has_text_frame
        )
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp"}:
        raise ValueError("text-only candidate cannot inspect required image input")
    return path.read_text(encoding="utf-8")


def payload_files() -> dict[str, str]:
    files = {}
    for path in sorted(INPUT.rglob("*")):
        if path.is_file():
            files[path.relative_to(INPUT).as_posix()] = document(path)
    return files


def request_json(url: str, key: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def run_api(config: dict[str, Any], items: list[dict]) -> None:
    verification_timing(config)  # Fail before paid work for unsupported experimental mode.
    key = os.environ[config["api_key_env"]]
    files = payload_files()
    state = json.dumps(files, ensure_ascii=False)
    if config["mode"] == "jev":
        questions = {
            f"q{i}": {
                "type": "noul",
                "instructions": (
                    config["instruction"] + "\nDoes the submission pass this rubric item?\n" + json.dumps(item)
                ),
            }
            for i, item in enumerate(items)
        }
        response = request_json(
            "https://api.typesafe.ai/v1/systemone",
            key,
            {
                "model": config["model"],
                "state": state,
                "questions": questions,
            },
        )
        entries = []
        for i, item in enumerate(items):
            probability = response["answers"][f"q{i}"]["noul"]
            if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
                raise ValueError("invalid Jev probability")
            entries.append(
                {
                    "id": item["id"],
                    "pass": probability >= 0.5,
                    "reason": f"Jev probability: {probability}",
                }
            )
        write(VERDICT, {"items": entries})
    else:
        instruction = (
            config["instruction"] + '\nReturn JSON only: {"items":[{"id":"rubric_item_id",'
            '"pass":true,"reason":"Evidence-based explanation"}]}. '
            "Include every rubric item exactly once."
        )
        response = request_json(
            config["base_url"].rstrip("/") + "/chat/completions",
            key,
            {
                "model": config["model"],
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": state},
                ],
                "max_completion_tokens": 8192,
                "reasoning_effort": config["thinking"],
            },
        )
        VERDICT.write_text(response["choices"][0]["message"]["content"])
    write(LOGS / "api-response.json", response)
    write(LOGS / "judge-usage.json", {"cost_usd": None, "provider_usage": response.get("usage")})


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text())
    config["judge_runtime"] = runtime_identity(config)
    items = json.loads((INPUT / "rubric.json").read_text())["llm_as_judge"]["items"]
    LOGS.mkdir(parents=True, exist_ok=True)
    write(LOGS / "judge-config.json", config)
    try:
        if config["mode"] == "pi":
            run_pi(config, items)
        else:
            run_api(config, items)
    except Exception as error:
        # Exception bodies from providers can contain request material. Record only type.
        write(LOGS / "judge-error.json", {"type": type(error).__name__})
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
