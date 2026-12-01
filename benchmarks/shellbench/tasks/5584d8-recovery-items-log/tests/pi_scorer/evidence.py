"""Check output quotes and checklist arithmetic without reference labels."""

import re
import unicodedata
from pathlib import Path


def normalize(text: str, rendered: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans("‘’“”", "''\"\""))
    text = text.translate(str.maketrans({c: "-" for c in "‐‑‒–—―−"}))
    if not rendered:
        return " ".join(text.split())
    # Strip rendering marks, retaining paths, wildcard stars and arithmetic symbols.
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    text = re.sub(r"`+([^`\n]+)`+", r"\1", text)
    text = re.sub(r"(?m)^[ \t]*>[ \t]?", "", text)
    text = re.sub(r"(?m)^[ \t]*\|(.*?)\|[ \t]*$", lambda m: m[1].replace("|", " "), text)
    return " ".join(text.split())


def validate_checks(data: dict, verdict: dict, output: Path, read_document, *, cwd: Path | None = None) -> None:
    if not isinstance(data, dict) or set(data) != {"checks"}:
        raise ValueError("Expected exactly checks in item-checks.json")
    checks = data["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValueError("Expected a nonempty requirement checklist")
    files = {path.resolve(): path for path in output.rglob("*") if path.is_file()}
    texts = {}
    quote_errors = []

    def resolve(name: str) -> Path:
        path = Path(name)
        if not path.is_absolute() and cwd is not None:
            path = cwd / path
        return path.resolve()

    def readable(path: Path) -> str:
        if path not in texts:
            try:
                texts[path] = read_document(files[path])
            except Exception:
                raise ValueError("Captured file has no readable text; use an artifact check") from None
        return texts[path]

    for index, check in enumerate(checks):
        location = f"checks[{index}] (check {index + 1})"
        expected = {"requirement", "kind", "met", "quotes", "files"}
        if not isinstance(check, dict):
            raise ValueError(f"Invalid fields in {location}")
        if set(check) != expected:
            raise ValueError(
                f"{location}: missing={sorted(expected - set(check))}, "
                f"extra={sorted(set(check) - expected)}. Keep quotes/files as lists, even when empty."
            )
        if not isinstance(check["requirement"], str) or not check["requirement"].strip():
            raise ValueError(f"Missing requirement in {location}")
        if (
            not isinstance(check["kind"], str)
            or check["kind"] not in {"present", "absent", "artifact"}
            or type(check["met"]) is not bool
        ):
            raise ValueError(f"Invalid kind or boolean in {location}")
        if not isinstance(check["files"], list) or not isinstance(check["quotes"], list):
            raise ValueError(f"Expected file and quote lists in {location}")
        for name in check["files"]:
            if not isinstance(name, str) or resolve(name) not in files:
                raise ValueError(
                    f"{location} names a file outside the captured output: {name!r}. "
                    f"Use a captured file under {output}."
                )
        if check["kind"] == "present" and check["met"] and not check["quotes"]:
            raise ValueError(f"Present {location} needs an output quote when met")
        if check["kind"] == "artifact" and check["met"] and not check["files"]:
            raise ValueError(f"Artifact {location} needs a captured file when met")
        if check["kind"] == "artifact" and check["met"] and not check["quotes"]:
            for name in check["files"]:
                try:
                    text = readable(resolve(name))
                except ValueError:
                    continue
                if text:
                    raise ValueError(f"Artifact {location} has readable output; include a quote")
        for quote_index, quote in enumerate(check["quotes"]):
            quote_location = f"checks[{index}].quotes[{quote_index}] (check {index + 1}, quote {quote_index + 1})"
            if not isinstance(quote, dict) or set(quote) != {"file", "text"}:
                raise ValueError(
                    f"Invalid quote fields in {quote_location}; each quote must be an object "
                    'with exactly {"file":"captured file path", "text":"verbatim passage"}.'
                )
            if not isinstance(quote["file"], str) or not isinstance(quote["text"], str):
                raise ValueError(f"Invalid quote types in {quote_location}")
            path = resolve(quote["file"])
            if path not in files:
                raise ValueError(f"{quote_location} is not from a captured output file")
            text = readable(path)
            if not quote["text"].strip() or not any(
                normalize(quote["text"], rendered) in normalize(text, rendered) for rendered in (False, True)
            ):
                quote_errors.append(
                    f"checks[{index}].quotes[{quote_index}].text "
                    f"(check {index + 1}, quote {quote_index + 1}) is not in {quote['file']}: "
                    f"{quote['text'][:240]!r}; "
                    "copy a shorter contiguous span exactly as it appears in the file"
                )
    if quote_errors:
        raise ValueError("Invalid output quotes:\n" + "\n".join(quote_errors))
    if verdict["pass"] != all(check["met"] for check in checks):
        raise ValueError("Item boolean disagrees with the requirement checklist")
