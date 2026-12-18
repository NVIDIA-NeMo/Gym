# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Evidence-only evaluator for post-close WebVoyager judging."""

from __future__ import annotations

import logging

from nemo_gym.web import (
    EvaluatorConfigurationError,
    VisualBrowserEvaluationContext,
    WebBenchmark,
    WebObservation,
    WebTask,
    WebVerifierResult,
)


LOG = logging.getLogger("nemo_gym.resources_servers.visual_browser")


class WebVoyagerEvidenceEvaluator:
    """Return immutable browser evidence for the standard judge resource server."""

    def prepare(
        self,
        *,
        task: WebTask,
        observation: WebObservation,
        browser_context: VisualBrowserEvaluationContext,
    ) -> None:
        del observation, browser_context
        if task.benchmark != WebBenchmark.WEBVOYAGER:
            raise EvaluatorConfigurationError(f"WebVoyager evaluator received benchmark {task.benchmark.value!r}")

    def evaluate(
        self,
        *,
        task: WebTask,
        observation: WebObservation,
        final_answer: str | None,
        browser_context: VisualBrowserEvaluationContext,
    ) -> WebVerifierResult:
        del observation
        evidence = list(browser_context.evidence)
        LOG.info(
            "event=webvoyager_evidence_complete benchmark=%s task=%s screenshots=%d final_answer_present=%s",
            task.benchmark.value,
            task.task_id,
            len(evidence),
            bool(final_answer),
        )
        return WebVerifierResult(
            valid_sample=False,
            failure_kind="web:external_judge_required",
            evidence=evidence,
            verifier_version="visual-browser-webvoyager-gemini-v1",
            metadata={"final_answer": final_answer or "", "screenshots": len(evidence)},
        )

    def close(self) -> None:
        return None
