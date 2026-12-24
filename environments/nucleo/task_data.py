# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shape of every row of tasks.jsonl: one RNA target of the Agentic Folding benchmark.

The agent sees only `target`, `cutoff` and `description` (through the rendered instruction). The rest is for the
verifier and for reports: where the reference structure lives in the pinned Nucleo repository and its sha256, and the
published best-of-5 scores of the Nucleo CASP fleet and of Nucleo post-CASP on the same target (no agent), which an
agent's score is compared with. Keep this model the complete description of a task's fields.
"""

from typing import Literal

from pydantic import BaseModel, Field


class TaskData(BaseModel):
    # The benchmark's own label for the target, as the agentic benchmark names it (for example "9CFN", "MOL9").
    target: str = Field(min_length=1)
    # Template legality date and web-research knowledge cutoff of the run (YYYY-MM-DD).
    cutoff: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    # The one-line description the agent is given, as the paper's cells ran it.
    description: str = Field(min_length=1)
    # Which evaluation cell of the paper the target belongs to.
    eval_cell: Literal["external", "internal"]
    # The reference structure: its path in the Nucleo repository at `nucleo_commit`, and its sha256.
    reference_path: str = Field(pattern=r"^benchmark/data/[A-Za-z0-9_./-]+$")
    reference_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # The Nucleo commit that the images, the staged inputs and the references are pinned to.
    nucleo_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    # Published best-of-5 TM-score and OST lDDT of the same target without an agent (evals/paper_results).
    fleet_tm: float | None
    fleet_lddt: float | None
    postcasp_tm: float | None
    postcasp_lddt: float | None
