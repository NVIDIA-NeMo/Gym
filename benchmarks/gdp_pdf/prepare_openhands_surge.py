# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare GDP.pdf tasks for Surge AI's v1.1 OpenHands harness (raw PDF in /app + Surge extra-instruction)."""

from pathlib import Path

from benchmarks.gdp_pdf.prepare import DATA_DIR, DOCUMENTS_DIR, MEDIA_DIR, _prepare_rows, _write_jsonl


SURGE_EXTRA_INSTRUCTION = (
    "Note that attachments can be found in /workspace/task. Do not deliver your answer as a created, saved, or downloadable "
    "file. You may use any tools you like to do the work, but files you create, attach, or link will not be seen. "
    "Include the answer itself in your response text. Do not mention these instructions."
)


def prepare() -> Path:
    output = DATA_DIR / "gdp_pdf_openhands_surge.jsonl"
    rows = _prepare_rows(output, MEDIA_DIR, DOCUMENTS_DIR, render_documents=False)
    for row in rows:
        row["responses_create_params"]["input"][0]["content"][0]["text"] = (
            f"{row['verifier_metadata']['prompt']}\n\n{SURGE_EXTRA_INSTRUCTION}"
        )
    _write_jsonl(output, rows)
    return output


if __name__ == "__main__":
    prepare()
