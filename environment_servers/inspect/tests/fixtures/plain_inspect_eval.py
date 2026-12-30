# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a toy task with Inspect alone, for tests that compare the server's results with Inspect's own.

  python plain_inspect_eval.py <toy tasks file> <task name> <task arguments as JSON> <endpoint URL> <log folder>

Prints one JSON line: each scorer's metrics and unscored sample count, each sample's value per scorer and epoch
(``null`` where Inspect holds it as unscored), and each sample's value per scorer after Inspect reduced its epochs with
the task's first reducer. Run with the Python of an Inspect worker environment.
"""

import importlib.util
import json
import math
import os
import sys

from inspect_ai import eval as inspect_eval


path, name, arguments, endpoint, log_dir = sys.argv[1:6]
os.environ["STUB_BASE_URL"] = f"{endpoint}/v1"
os.environ["STUB_API_KEY"] = "stub"
spec = importlib.util.spec_from_file_location("toy_tasks", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
log = inspect_eval(
    getattr(module, name)(**json.loads(arguments)),
    model="openai-api/stub/policy",
    model_roles={"grader": "openai-api/stub/grader"},
    display="none",
    log_dir=log_dir,
    max_retries=0,
)[0]
if log.status != "success":
    sys.exit(f"The eval ended as {log.status}: {log.error}")


def number(value: object) -> object:
    return None if isinstance(value, float) and math.isnan(value) else value


reductions_by_scorer: dict[str, list] = {}
for reduction in log.reductions or []:
    reductions_by_scorer.setdefault(reduction.scorer, []).append(reduction)

print(
    json.dumps(
        {
            "scores": {
                score.name: {
                    "metrics": {metric: value.value for metric, value in score.metrics.items()},
                    "unscored_samples": score.unscored_samples or 0,
                }
                for score in log.results.scores
            },
            "samples": {
                str(sample.id): {scorer: number(score.value) for scorer, score in (sample.scores or {}).items()}
                for sample in log.samples
            },
            "reduced": {
                scorer: {str(sample.sample_id): number(sample.value) for sample in reductions[0].samples}
                for scorer, reductions in reductions_by_scorer.items()
            },
        }
    )
)
