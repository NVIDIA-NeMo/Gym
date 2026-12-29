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


ROOT = Path(__file__).resolve().parents[3]


def page(bodies: tuple[str, ...] | list[str] = (), **fields: object) -> dict[str, object]:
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

    def gate(
        self, pages: list[dict[str, object]], action: str = "ready_for_review", exit_code: int = 0
    ) -> subprocess.CompletedProcess[str]:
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

    def test_opened_pr_starts_in_draft_even_with_review_command(self) -> None:
        """Opening a non-draft PR requires the initial draft transition."""
        result = self.gate([page(["/review abc"])], action="opened")
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "draft"))

    def test_prior_command_suffices_without_approval_or_current_sha(self) -> None:
        """Accept command variants and commands on any comments page."""
        for command in ("/review", "/review old-sha", "/review-approve old-sha", " /review mode=strict"):
            with self.subTest(command=command):
                result = self.gate([page([command]), page(["Later comment"])])
                self.assertEqual((result.returncode, result.stdout.strip()), (0, "ready"))

    def test_mentions_and_embedded_examples_do_not_count(self) -> None:
        """Require a command at the start, rather than a mention in prose."""
        result = self.gate([page(["Use `/review`", "```\n/review\n```", "/reviewing", "/ci abc"])])
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "draft"))

    def test_ignore_inapplicable_or_already_processed_events(self) -> None:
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

    def test_api_errors_fail_closed(self) -> None:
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

    def test_dispatch_inputs_are_validated_before_the_gate_runs(self) -> None:
        """Run the gate only after the dispatched PR number and action pass validation."""
        workflow = yaml.safe_load((ROOT / ".github/workflows/force-draft-pr.yml").read_text())
        on = workflow.get("on", workflow.get(True))
        self.assertEqual(set(on), {"workflow_dispatch"})
        self.assertEqual(set(on["workflow_dispatch"]["inputs"]), {"pr_number", "action"})
        self.assertEqual(workflow["concurrency"]["group"], "draft-gate-${{ inputs.pr_number }}")
        self.assertEqual(workflow["permissions"], {})
        validate = workflow["jobs"]["validate-inputs"]
        self.assertNotIn("permissions", validate)
        force_draft = workflow["jobs"]["force-draft"]
        self.assertEqual(force_draft["needs"], ["validate-inputs"])
        self.assertEqual(force_draft["permissions"], {"contents": "read", "pull-requests": "write"})
        [step] = validate["steps"]
        cases = [
            ("123", "opened", True),
            ("123", "ready_for_review", True),
            ("0", "opened", False),
            ("12a", "opened", False),
            ("123; ls", "opened", False),
            ("1" * 19, "opened", False),
            ("123", "closed", False),
            ("123", "", False),
        ]
        for pr_number, action, accepted in cases:
            with self.subTest(pr_number=pr_number, action=action):
                result = subprocess.run(
                    ["bash", "-e", "-c", step["run"]],
                    env={**os.environ, "PR_NUMBER": pr_number, "PR_ACTION": action},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode == 0, accepted)
                if not accepted:
                    self.assertIn("::error::", result.stdout)
                    self.assertNotIn(pr_number, result.stdout)
                    self.assertNotIn("closed", result.stdout)

    def test_conversion_step_handles_failed_opening_retries(self) -> None:
        """Execute the workflow condition and conversion against each event outcome."""
        workflow = yaml.safe_load((ROOT / ".github/workflows/force-draft-pr.yml").read_text())
        step = next(
            step for step in workflow["jobs"]["force-draft"]["steps"] if step.get("name") == "Convert PR to draft"
        )
        condition = step["if"].removeprefix("${{").removesuffix("}}")
        for source, target in {
            "!cancelled()": "$CANCELLED != true",
            "inputs.action": "$PR_ACTION",
            "steps.gate.outputs.decision": "$DECISION",
            "steps.gate.outcome": "$GATE_OUTCOME",
        }.items():
            condition = condition.replace(source, target)
        cases = [
            ("opened", "draft", "success", False, True),
            ("opened", "ignore", "success", False, False),
            ("opened", "", "failure", False, False),
            ("ready_for_review", "", "failure", False, True),
            ("ready_for_review", "draft", "success", False, True),
            ("ready_for_review", "ready", "success", False, False),
            ("ready_for_review", "draft", "success", True, False),
        ]
        for action, decision, outcome, cancelled, expected in cases:
            with self.subTest(action=action, decision=decision, outcome=outcome, cancelled=cancelled):
                with tempfile.TemporaryDirectory() as directory:
                    stub = Path(directory) / "gh"
                    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$CONVERSION_LOG"\n')
                    stub.chmod(0o755)
                    log = Path(directory) / "conversion.log"
                    subprocess.run(
                        ["bash", "-euc", f"if [[ {condition} ]]; then\n{step['run']}\nfi"],
                        env={
                            **os.environ,
                            "PATH": f"{directory}:{os.environ['PATH']}",
                            "PR_ACTION": action,
                            "DECISION": decision,
                            "GATE_OUTCOME": outcome,
                            "CANCELLED": str(cancelled).lower(),
                            "CONVERSION_LOG": str(log),
                            "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
                            "PR_NUMBER": "123",
                        },
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(log.exists(), expected)

    def test_welcome_requires_complete_comment_pagination(self) -> None:
        """Post only after every comments page was read without an existing guide."""
        workflow = yaml.safe_load((ROOT / ".github/workflows/force-draft-pr.yml").read_text())
        step = next(
            step
            for step in workflow["jobs"]["force-draft"]["steps"]
            if step.get("name") == "Explain the draft review flow"
        )
        command = ["bash", "-e"]
        if step.get("shell") == "bash":
            command.extend(["-o", "pipefail"])
        command.extend(["-c", step["run"]])
        guide = {"user": {"login": "github-actions[bot]"}, "body": "<!-- gym-draft-review --> guide"}
        cases = [
            ([[], []], 0, True),
            ([[], [guide]], 0, False),
            ([[]], 1, False),
        ]
        for pages, exit_code, expected_comment in cases:
            with self.subTest(pages=pages, exit_code=exit_code):
                with tempfile.TemporaryDirectory() as directory:
                    stub = Path(directory) / "gh"
                    stub.write_text(
                        '#!/bin/sh\nif [ "$1" = api ]; then\n'
                        '  cat "$FIXTURE"\n  exit "$GH_EXIT_CODE"\n'
                        'fi\nprintf "%s\\n" "$*" > "$COMMENT_LOG"\n'
                    )
                    stub.chmod(0o755)
                    fixture = Path(directory) / "response.json"
                    fixture.write_text("\n".join(json.dumps(item) for item in pages))
                    log = Path(directory) / "comment.log"
                    result = subprocess.run(
                        command,
                        env={
                            **os.environ,
                            "PATH": f"{directory}:{os.environ['PATH']}",
                            "FIXTURE": str(fixture),
                            "GH_EXIT_CODE": str(exit_code),
                            "COMMENT_LOG": str(log),
                            "GITHUB_REPOSITORY": "NVIDIA-NeMo/Gym",
                            "PR_NUMBER": "123",
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, exit_code == 0)
                    self.assertEqual(log.exists(), expected_comment)


if __name__ == "__main__":
    unittest.main()
