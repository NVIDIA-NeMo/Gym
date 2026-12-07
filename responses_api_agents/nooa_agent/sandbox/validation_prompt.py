# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rewrite the packaged MLE task's local-only validation instructions."""

from __future__ import annotations

import re


DEFAULT_VALIDATION_SCRIPT = "/home/validate_submission.sh"

_SUBMISSION_CHECKER = re.compile(
    r"- \*\*Submission checker\*\*:.*?(?=\n- \*\*Cheating\*\*:)",
    flags=re.DOTALL,
)


def rewrite_validation_instructions(
    task: str,
    validation_script: str = DEFAULT_VALIDATION_SCRIPT,
) -> str:
    """Point the model at the authenticated validator configured for this run."""
    replacement = f"""- **Submission checker**: Check the format of the current
  submission against the sample submission with:

  ```bash
  bash {validation_script} "$SUBMISSION_DIR/submission.csv"
  ```

  It checks the header, row count, and identifier values only; it does not
  score predictions. A nonzero exit means the submission is invalid and must
  be fixed before calling `return_result`."""
    rewritten, replacements = _SUBMISSION_CHECKER.subn(replacement, task, count=1)
    if replacements != 1:
        raise RuntimeError("Packaged NOOA task is missing the expected Submission checker section")
    return rewritten
