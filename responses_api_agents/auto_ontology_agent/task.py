# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Auto Ontology agent's task: what a benchmark puts in the seed's agent context.

It is apart from the server (``app.py``) so that a benchmark's preparation can check its rows against it without
importing the server.
"""

from pydantic import BaseModel, ConfigDict, Field


class AutoOntologyTask(BaseModel):
    """The task, from the seed's agent context."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    # The source database's name, as the catalog knows it (BIRD's db_id).
    database: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    evidence: str = ""
