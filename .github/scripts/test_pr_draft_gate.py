# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise Gym's draft policy against paginated GitHub responses."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def page(bodies=(), **fields):
    """Build one GraphQL page with an open, non-draft PR by default."""
    pull_request = {
        "state": "OPEN",
        "isDraft": False,
        "baseRefName": "main",
        "comments": {"nodes": [{"body": body} for body in bodies]},
        "timelineItems": {"nodes": []},
    }
    pull_request.update(fields)
    return {"data": {"repository": {"pullRequest": pull_request}}}


class DraftGateTest(unittest.TestCase):
    """Check observable gate decisions with a stub GitHub CLI."""

    def gate(self, pages, action="ready_for_review", exit_code=0):
        """Execute the real gate against supplied API pages and exit status."""
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "gh"
            stub.write_text('#!/bin/sh\ncat "$FIXTURE"\nexit "$GH_EXIT_CODE"\n')
            stub.chmod(0o755)
            fixture = Path(directory) / "response.json"
            fixture.write_text("\n".join(json.dumps(item) for item in pages))
            return subprocess.run(
                ["bash", str(ROOT / ".github/scripts/pr_draft_gate.sh")],
                env={
                    **os.environ,
                    "PATH": f"{directory}:{os.environ['PATH']}",
                    "FIXTURE": str(fixture),
                    "GH_EXIT_CODE": str(exit_code),
                    "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
                    "PR_NUMBER": "123",
                    "PR_ACTION": action,
                },
                capture_output=True,
                text=True,
                check=False,
            )

    def test_opened_pr_starts_in_draft_even_with_review_command(self):
        """Opening a non-draft PR requires the initial draft transition."""
        result = self.gate([page(["/review abc"])], action="opened")
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "draft"))

    def test_prior_command_suffices_without_approval_or_current_sha(self):
        """Accept command variants and commands on any comments page."""
        for command in ("/review", "/review old-sha", "/review-approve old-sha", " /review mode=strict"):
            with self.subTest(command=command):
                result = self.gate([page([command]), page(["Later comment"])])
                self.assertEqual((result.returncode, result.stdout.strip()), (0, "ready"))

    def test_mentions_and_embedded_examples_do_not_count(self):
        """Require a command at the start, rather than a mention in prose."""
        result = self.gate([page(["Use `/review`", "```\n/review\n```", "/reviewing", "/ci abc"])])
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "draft"))

    def test_ignore_inapplicable_or_already_processed_events(self):
        """Do not redraft closed PRs, other bases, or delayed opening events."""
        cases = [
            (page(state="CLOSED"), "ready_for_review"),
            (page(isDraft=True), "ready_for_review"),
            (page(baseRefName="release"), "ready_for_review"),
            (page(timelineItems={"nodes": [{"__typename": "ReadyForReviewEvent"}]}), "opened"),
        ]
        for fixture, action in cases:
            with self.subTest(fixture=fixture, action=action):
                result = self.gate([fixture], action)
                self.assertEqual((result.returncode, result.stdout.strip()), (0, "ignore"))

    def test_api_errors_fail_closed(self):
        """Reject missing PR data, GraphQL errors, and failed pagination."""
        cases = [
            ([{"data": {"repository": {"pullRequest": None}}}], 0),
            ([{"errors": [{"message": "Forbidden"}]}], 0),
            ([page(["/review"])], 1),
            ([], 0),
        ]
        for pages, exit_code in cases:
            with self.subTest(pages=pages, exit_code=exit_code):
                self.assertNotEqual(self.gate(pages, exit_code=exit_code).returncode, 0)


class CiCommandGateTest(unittest.TestCase):
    """Check CI cannot bypass an unsuccessful command gate."""

    def test_aggregate_rejects_failed_gate_even_for_docs(self):
        """Execute the aggregate job's shell against docs-only gate outcomes."""
        workflow = yaml.safe_load((ROOT / ".github/workflows/cicd-main.yml").read_text())
        job = workflow["jobs"]["Nemo_CICD_Test"]
        self.assertIn("cicd-wait-for-ci-command", job["needs"])
        script = job["steps"][0]["run"]
        for gate_result in ("success", "failure", "skipped", "cancelled"):
            with self.subTest(gate_result=gate_result):
                result = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", script],
                    env={
                        **os.environ,
                        "EVENT_NAME": "push",
                        "IS_NIGHTLY": "false",
                        "CI_COMMAND_RESULT": gate_result,
                        "CLASSIFY_RESULT": "success",
                        "DOCS_ONLY": "true",
                        "PREFLIGHT_RESULT": "success",
                        "COMPONENT_LOCKS_RESULT": "success",
                        "UNIT_TEST_RESULT": "skipped",
                        "CONTAINER_BUILD_RESULT": "skipped",
                        "GPU_E2E_TEST_RESULT": "skipped",
                        "PROVIDER_E2E_TEST_RESULT": "skipped",
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode == 0, gate_result == "success")


if __name__ == "__main__":
    unittest.main()
