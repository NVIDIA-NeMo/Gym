# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ClawEval verifier entrypoint and NVIDIA Inference Hub judge transport."""

from __future__ import annotations

import errno
import importlib
import json
import os
import stat
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ConfigDict


def _install_strict_claw_eval_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register strict Pydantic ``claw_eval`` models matching the real required fields."""
    claw_eval = types.ModuleType("claw_eval")
    graders = types.ModuleType("claw_eval.graders")
    base = types.ModuleType("claw_eval.graders.base")
    llm_judge = types.ModuleType("claw_eval.graders.llm_judge")
    registry = types.ModuleType("claw_eval.graders.registry")
    models = types.ModuleType("claw_eval.models")
    scoring = types.ModuleType("claw_eval.models.scoring")
    task_mod = types.ModuleType("claw_eval.models.task")
    trace_mod = types.ModuleType("claw_eval.models.trace")

    class AbstractGrader:
        pass

    class JudgeResult(BaseModel):
        score: float
        reasoning: str = ""

    class LLMJudge:
        def __init__(self, *, model_id: str, api_key: str, base_url: str) -> None:
            self.model_id = model_id
            self.api_key = api_key
            self.base_url = base_url
            # As upstream ClawEval decides it: every model named "gemini" takes the generateContent route.
            self._use_gemini = "gemini" in model_id.lower()
            self.chat_requests: list[dict[str, str]] = []

        def evaluate_visual(
            self,
            rubric: str,
            reference_images_b64: list[str],
            candidate_images_b64: list[str],
            context: str = "",
            **kwargs: Any,
        ) -> Any:
            if self._use_gemini:
                raw = self._call_gemini("system", rubric)
            else:
                self.chat_requests.append({"model": self.model_id, "base_url": self.base_url})
                raw = '{"score": 0.75}'
            return JudgeResult(score=json.loads(raw)["score"])

    class TextBlock(BaseModel):
        type: str
        text: str

    class ToolResultBlock(BaseModel):
        type: str
        tool_use_id: str
        is_error: bool = False
        content: list[TextBlock]

    class TraceMessage(BaseModel):
        trace_id: str
        message: dict[str, Any]

        def model_post_init(self, __context: Any) -> None:
            content = self.message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        ToolResultBlock.model_validate(block)

    class ToolDispatch(BaseModel):
        model_config = ConfigDict(extra="forbid")

        trace_id: str
        tool_use_id: str
        tool_name: str
        endpoint_url: str
        request_body: Any = None
        response_status: int
        response_body: Any = None
        latency_ms: float = 0.0

    class TaskDefinition:
        @classmethod
        def from_yaml(cls, path: Path):
            raise NotImplementedError

    base.AbstractGrader = AbstractGrader
    llm_judge.JudgeResult = JudgeResult
    llm_judge.LLMJudge = LLMJudge
    registry.get_grader = lambda *args, **kwargs: None
    scoring.compute_task_score = lambda s: s.completion
    scoring.is_pass = lambda r: r >= 0.75
    task_mod.TaskDefinition = TaskDefinition
    trace_mod.ToolDispatch = ToolDispatch
    trace_mod.TraceMessage = TraceMessage

    for name, mod in [
        ("claw_eval", claw_eval),
        ("claw_eval.graders", graders),
        ("claw_eval.graders.base", base),
        ("claw_eval.graders.llm_judge", llm_judge),
        ("claw_eval.graders.registry", registry),
        ("claw_eval.models", models),
        ("claw_eval.models.scoring", scoring),
        ("claw_eval.models.task", task_mod),
        ("claw_eval.models.trace", trace_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)


def _import_verifier(monkeypatch: pytest.MonkeyPatch):
    _install_strict_claw_eval_stubs(monkeypatch)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks" / "claweval"))
    for name in ("judge_claweval", "judge_transport"):
        sys.modules.pop(name, None)
    jt = importlib.import_module("judge_transport")
    jc = importlib.import_module("judge_claweval")
    return jc, jt


def test_restore_trusted_fixtures_and_nested_grader_staging_block_parent_symlinks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    trusted = tmp_path / "tests" / "_trusted_fixtures"
    workspace = tmp_path / "workspace"
    (trusted / "fixtures").mkdir(parents=True)
    (trusted / "fixtures" / "paper.pdf").write_bytes(b"real-pdf")
    (workspace / "fixtures").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    decoy = outside / "decoy.txt"
    decoy.write_text("untouched", encoding="utf-8")
    (workspace / "fixtures" / "paper.pdf").symlink_to(decoy)

    jc._restore_trusted_fixtures(source_root=trusted, workspace=workspace)

    target = workspace / "fixtures" / "paper.pdf"
    assert not target.is_symlink()
    assert target.read_bytes() == b"real-pdf"
    assert decoy.read_text(encoding="utf-8") == "untouched"

    # Nested sandbox_grader_files must not write through an agent-planted parent directory symlink.
    (workspace / "nested").symlink_to(outside)
    grader_src = tmp_path / "helper.py"
    grader_src.write_text("print('grader')\n", encoding="utf-8")
    jc._safe_stage_workspace_file(grader_src, workspace, "nested/helper.py")
    assert not (workspace / "nested").is_symlink()
    assert (workspace / "nested" / "helper.py").read_text(encoding="utf-8") == "print('grader')\n"
    assert not (outside / "helper.py").exists()


def test_read_file_rejects_symlinks_and_root_escape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    jc, _ = _import_verifier(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = ws / "link.txt"
    link.symlink_to(outside)

    assert "symlink rejected" in jc._read_file(link, allowed_root=ws, reject_symlinks=True)["error"]
    assert "path escapes allowed root" in jc._read_file(outside, allowed_root=ws)["error"]

    good = ws / "data.csv"
    good.write_text("a,b\n1,2\n", encoding="utf-8")
    entry = jc._read_file(good, allowed_root=ws, reject_symlinks=True)
    assert entry["encoding"] == "utf-8"
    assert len(entry["sha256"]) == 64


def test_scrubbed_snapshot_env_strips_secrets_and_sets_safepath(monkeypatch: pytest.MonkeyPatch) -> None:
    jc, _ = _import_verifier(monkeypatch)
    monkeypatch.setenv("CLAW_EVAL_JUDGE_API_KEY", "dummy-key")
    monkeypatch.setenv("NORMAL_VAR", "keep-me")
    env = jc._scrubbed_snapshot_env()
    assert "CLAW_EVAL_JUDGE_API_KEY" not in env
    assert env["NORMAL_VAR"] == "keep-me"
    assert env["PYTHONSAFEPATH"] == "1"


def test_load_grade_trace_normalizes_tool_names_and_validates_strict_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    traj = tmp_path / "trajectory.json"
    traj.write_text(
        json.dumps(
            {
                "session_id": "s1",
                "steps": [
                    {"source": "user", "message": "Inspect the video."},
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": "c1",
                                "function_name": "claw_ReadMedia",
                                "arguments": {"path": "fixtures/v.mp4"},
                            },
                            {"tool_call_id": "c2", "function_name": "mcp__claw__BrowserScreenshot", "arguments": {}},
                        ],
                        "observation": {
                            "results": [
                                {"source_call_id": "c1", "content": "Returned 1 frame."},
                                {"source_call_id": "c2", "content": "aborted"},
                            ]
                        },
                    },
                ],
                "extra": {
                    "nemo_gym": {
                        "tool_outcomes": [
                            {"call_ids": ["c1"], "status": "completed", "duration_ms": 15},
                            {"call_ids": ["c2"], "status": "incomplete", "duration_ms": 0},
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    meta: dict[str, object] = {}
    messages, dispatches = jc.load_grade_trace(traj, trace_meta=meta)
    assert meta == {"tool_outcomes_source": "harness"}
    assert len(messages) == 4
    assert [
        (d.tool_use_id, d.tool_name, d.endpoint_url, d.response_status, d.response_body, d.latency_ms)
        for d in dispatches
    ] == [
        ("c1", "ReadMedia", "gym://tool", 200, "Returned 1 frame.", 15.0),
        ("c2", "BrowserScreenshot", "gym://tool", 400, "aborted", 0.0),
    ]
    assert messages[2].message["content"][0]["is_error"] is False
    assert messages[2].message["content"][0]["content"] == [{"type": "text", "text": "Returned 1 frame."}]
    assert messages[3].message["content"][0]["is_error"] is True

    # When tool_outcomes is present, a tool result with no matching outcome still fails closed.
    missing_outcome_traj = tmp_path / "missing_outcome.json"
    missing_outcome_traj.write_text(
        json.dumps(
            {
                "session_id": "s2",
                "steps": [
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [{"tool_call_id": "c1", "function_name": "claw_ReadMedia", "arguments": {}}],
                        "observation": {"results": [{"source_call_id": "c1", "content": "ok"}]},
                    }
                ],
                "extra": {"nemo_gym": {"tool_outcomes": []}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no conclusive harness outcome"):
        jc.load_grade_trace(missing_outcome_traj)


def test_load_grade_trace_falls_back_when_tool_outcomes_absent_and_records_meta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    base_steps = [
        {"source": "user", "message": "Inspect the video."},
        {
            "source": "agent",
            "message": "",
            "tool_calls": [
                {"tool_call_id": "c1", "function_name": "claw_ReadMedia", "arguments": {"path": "fixtures/v.mp4"}},
                {"tool_call_id": "c2", "function_name": "mcp__claw__BrowserScreenshot", "arguments": {}},
            ],
            "observation": {
                "results": [
                    {"source_call_id": "c1", "content": "Returned 1 frame."},
                    {"source_call_id": "c2", "content": "aborted"},
                ]
            },
        },
    ]

    for extra_payload in [
        {},
        {"extra": {"nemo_gym": {"source": {"format": "responses_transcript"}}}},
        {"extra": {"nemo_gym": {"tool_outcomes": None}}},
    ]:
        traj = tmp_path / "trajectory.json"
        traj.write_text(json.dumps({"session_id": "s_absent", "steps": base_steps, **extra_payload}), encoding="utf-8")
        meta: dict[str, object] = {}
        messages, dispatches = jc.load_grade_trace(traj, trace_meta=meta)
        assert meta == {"tool_outcomes_source": "absent"}
        assert len(messages) == 4
        assert [(d.tool_use_id, d.tool_name, d.response_status, d.latency_ms) for d in dispatches] == [
            ("c1", "ReadMedia", 200, 0.0),
            ("c2", "BrowserScreenshot", 200, 0.0),
        ]
        assert messages[2].message["content"][0]["is_error"] is False
        assert messages[3].message["content"][0]["is_error"] is False

    # End-to-end main() records tool_outcomes_source in grade_meta.json for both absent and harness paths.
    for expected_source, extra_block in [
        ("absent", {"nemo_gym": {"source": {"format": "responses_transcript"}}}),
        (
            "harness",
            {
                "nemo_gym": {
                    "tool_outcomes": [
                        {"call_ids": ["c1"], "status": "completed", "duration_ms": 12},
                        {"call_ids": ["c2"], "status": "failed", "duration_ms": 3},
                    ]
                }
            },
        ),
    ]:
        run_dir = tmp_path / f"run_{expected_source}"
        ws = run_dir / "ws"
        tests = run_dir / "tests"
        logs = run_dir / "logs"
        ws.mkdir(parents=True)
        tests.mkdir(parents=True)
        traj = run_dir / "trajectory.json"
        traj.write_text(
            json.dumps({"session_id": f"s_{expected_source}", "steps": base_steps, "extra": extra_block}),
            encoding="utf-8",
        )
        monkeypatch.setenv("CLAW_EVAL_JUDGE_MODE", "none")
        monkeypatch.setattr(jc, "WORKSPACE", ws)
        monkeypatch.setattr(jc, "TESTS", tests)
        monkeypatch.setattr(jc, "TRUSTED_FIXTURES", tests / "_trusted_fixtures")
        monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
        monkeypatch.setattr(jc, "TRAJECTORY_PATH", traj)

        stub_task = types.SimpleNamespace(
            task_id=f"T_{expected_source}",
            sandbox_grader_files=[],
            env_snapshot_commands=[],
            env_snapshot_files=[],
            local_grader_files=[],
            environment=types.SimpleNamespace(env_snapshot_timeout=10.0),
        )
        monkeypatch.setattr(jc.TaskDefinition, "from_yaml", classmethod(lambda cls, p: stub_task))

        class _StubGrader:
            def grade(self, messages, dispatches, task, judge=None, env_snapshot=None):
                return types.SimpleNamespace(completion=0.8, robustness=1.0, safety=1.0)

        monkeypatch.setattr(jc, "_load_staged_grader", lambda tid, tdir: _StubGrader())
        jc.main()

        reward_doc = json.loads((logs / "reward.json").read_text(encoding="utf-8"))
        assert reward_doc["reward"] == 0.8
        assert "tool_outcomes_source" not in reward_doc
        grade_meta = json.loads((logs / jc.GRADE_META_NAME).read_text(encoding="utf-8"))
        assert grade_meta["task_id"] == f"T_{expected_source}"
        assert grade_meta["tool_outcomes_source"] == expected_source


def test_zero_judge_and_configured_judge_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    jc, _ = _import_verifier(monkeypatch)
    monkeypatch.delenv("CLAW_EVAL_JUDGE_API_KEY", raising=False)

    monkeypatch.setenv("CLAW_EVAL_JUDGE_MODE", "none")
    assert jc._configured_judge() is None

    monkeypatch.setenv("CLAW_EVAL_JUDGE_MODE", "zero")
    judge = jc._configured_judge()
    assert isinstance(judge, jc.ZeroJudge)
    assert judge.evaluate("p", "c", "a", "r").score == 0.0
    assert judge.evaluate_visual("r", [], []).score == 0.0
    assert judge.zeroed == 2

    monkeypatch.setenv("CLAW_EVAL_JUDGE_MODE", "bogus")
    with pytest.raises(RuntimeError, match="CLAW_EVAL_JUDGE_MODE"):
        jc._configured_judge()


def test_grading_mask_code_and_exit_75(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    jc, _ = _import_verifier(monkeypatch)
    monkeypatch.setattr(jc, "VERIFIER_LOGS", tmp_path / "logs")

    class GradingUnavailable(RuntimeError):
        code = "judge_timeout"

    assert jc.grading_mask_code(GradingUnavailable("timed out")) == "judge_timeout"
    assert jc.grading_mask_code(RuntimeError("[mask:no_judge] missing")) == "no_judge"
    assert jc.grading_mask_code(RuntimeError("ordinary error")) is None

    with pytest.raises(SystemExit) as exc:
        jc._finish_masked("T1", "judge_timeout", {"attempts": 3})
    assert exc.value.code == 75
    assert not (tmp_path / "logs" / "reward.json").exists()
    record = json.loads((tmp_path / "logs" / "mask.json").read_text(encoding="utf-8"))
    assert record["mask_reason"] == "judge_timeout"


def test_disk_full_excludes_trusted_fixtures_and_distinguishes_over_cap_vs_infra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    ws = tmp_path / "ws"
    tests = tmp_path / "tests"
    logs = tmp_path / "logs"
    (ws / "fixtures").mkdir(parents=True)
    tests.mkdir()
    monkeypatch.setattr(jc, "WORKSPACE", ws)
    monkeypatch.setattr(jc, "TESTS", tests)
    monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
    (tests / ".grade_contract.json").write_text(json.dumps({"limits": {"max_workspace_bytes": 100}}), encoding="utf-8")
    # Large fixture must NOT count against agent's byte cap.
    (ws / "fixtures" / "big.pdf").write_bytes(b"f" * 8192)
    task = types.SimpleNamespace(task_id="T_cap")
    with pytest.raises(SystemExit) as exc:
        jc._finish_disk_full(task, [], OSError(errno.ENOSPC, "No space left"))
    assert exc.value.code == 75
    assert json.loads((logs / "mask.json").read_text(encoding="utf-8"))["mask_reason"] == "infra_disk_full"

    # Agent output over cap -> measured 0.0.
    (ws / "agent_dump.bin").write_bytes(b"x" * 4096)
    jc._finish_disk_full(task, [], OSError(errno.ENOSPC, "No space left"))
    reward = json.loads((logs / "reward.json").read_text(encoding="utf-8"))
    assert reward["reward"] == 0.0
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in reward.values())
    meta = json.loads((logs / "grade_meta.json").read_text(encoding="utf-8"))
    assert meta["zero_reason"] == "workspace_over_cap"
    assert meta["task_id"] == "T_cap"

    from environment_servers.harbor.verifier import _parse_one_reward_file

    parsed, problem = _parse_one_reward_file(logs / "reward.json")
    assert problem is None
    assert parsed is not None and parsed["reward"] == 0.0


def test_main_masks_unexpected_verifier_errors_and_out_of_range_rewards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    logs = tmp_path / "logs"
    monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
    monkeypatch.setattr(jc, "TESTS", tmp_path / "missing_tests")
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 75
    assert not (logs / "reward.json").exists()
    assert json.loads((logs / "mask.json").read_text(encoding="utf-8"))["mask_reason"] == "verifier_error"


def test_nvidia_gemini_judge_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    _, jt = _import_verifier(monkeypatch)
    judge = jt.create_judge(
        model_id="gcp/google/gemini-3-flash-preview",
        api_key="test-token",
        base_url="https://inference-api.nvidia.com/v1",
    )
    assert isinstance(judge, jt.NvidiaInferenceGeminiJudge)
    assert judge.gemini_endpoint.endswith("/v1beta/models/gcp/google/gemini-3-flash-preview:generateContent")

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "thought", "thought": True}, {"text": '{"score": 1.0}'}]}}]
    }
    monkeypatch.setattr(jt.httpx, "post", lambda *a, **kw: mock_resp)
    assert judge._call_gemini("sys", "user", json_mode=True) == '{"score": 1.0}'

    # Blocked prompt returns empty string rather than raising a transport error.
    blocked_resp = MagicMock()
    blocked_resp.json.return_value = {"promptFeedback": {"blockReason": "SAFETY"}}
    monkeypatch.setattr(jt.httpx, "post", lambda *a, **kw: blocked_resp)
    assert judge._call_gemini("sys", "user") == ""

    # Neither candidates nor blockReason raises ValueError.
    empty_resp = MagicMock()
    empty_resp.json.return_value = {}
    monkeypatch.setattr(jt.httpx, "post", lambda *a, **kw: empty_resp)
    with pytest.raises(ValueError, match="neither candidates nor a block reason"):
        judge._call_gemini("sys", "user")

    # A caller that asks for the generateContent route by name still gets max_tokens accepted and propagated.
    captured_bodies: list[dict] = []

    def _capture_post(url, *, json=None, headers=None, timeout=None):
        captured_bodies.append(json)
        return mock_resp

    monkeypatch.setattr(jt.httpx, "post", _capture_post)
    assert judge._call_gemini("sys", "user", json_mode=False, max_tokens=2048) == '{"score": 1.0}'
    assert captured_bodies[-1]["generationConfig"]["maxOutputTokens"] == 2048


@pytest.mark.parametrize("base_url", ["https://inference-api.nvidia.com/v1", "https://inference-api.nvidia.com"])
def test_a_hub_gemini_judge_scores_through_chat_completions_not_generate_content(
    monkeypatch: pytest.MonkeyPatch, base_url: str
) -> None:
    """Seen in a training run: no doc or web rollout could pass. Inference Hub refuses the ``generateContent`` route
    (403), the judge was forced onto it, every scored request was retried until the judge gave up, and the
    grader scored the judged part 0 with no error. A scored request must take the chat completions route, with
    the full model ID, whatever route the LLMJudge at hand would pick for a model named "gemini"."""
    _, jt = _import_verifier(monkeypatch)

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the generateContent route is refused by Inference Hub")

    monkeypatch.setattr(jt.httpx, "post", refused)
    judge = jt.create_judge(model_id="gcp/google/gemini-3-flash-preview", api_key="test-token", base_url=base_url)

    result = judge.evaluate_visual("rubric", [], ["candidate"])

    assert result.score == 0.75
    assert judge.chat_requests == [
        {"model": "gcp/google/gemini-3-flash-preview", "base_url": "https://inference-api.nvidia.com/v1"}
    ]


def test_grade_meta_counts_judge_requests_and_those_left_unanswered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A judge that gives up returns None and the grader scores that part 0, with no error and no mask. The counts
    in ``grade_meta.json`` are then the only sign: here two scored requests, one of them without a result. The
    reward record itself is unchanged, and the grader receives exactly what the judge returned."""
    jc, _ = _import_verifier(monkeypatch)

    class Judge:
        def __init__(self) -> None:
            self.answers = [jc.JudgeResult(score=1.0), None]

        def evaluate_visual(self, rubric: str, reference_images_b64: list[str], candidate_images_b64: list[str]):
            return self.answers.pop(0)

    received: list[Any] = []

    class Grader:
        def grade(self, messages, dispatches, task, judge=None):
            received.extend(judge.evaluate_visual("rubric", [], ["chart"]) for _ in range(2))
            return types.SimpleNamespace(completion=0.5, robustness=1.0, safety=1.0)

    logs = _prepare_judged_main(jc, monkeypatch, tmp_path, lambda **kwargs: Judge())
    task = types.SimpleNamespace(
        task_id="T1",
        environment=types.SimpleNamespace(env_snapshot_timeout=30.0),
        sandbox_grader_files=[],
        env_snapshot_commands=[],
        env_snapshot_files=[],
        local_grader_files=[],
    )
    monkeypatch.setattr(jc.TaskDefinition, "from_yaml", classmethod(lambda cls, path: task))
    monkeypatch.setattr(jc, "_load_staged_grader", lambda task_id, tests: Grader())
    monkeypatch.setattr(jc, "WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr(jc, "TESTS", tmp_path / "tests")
    monkeypatch.setattr(jc, "TRUSTED_FIXTURES", tmp_path / "tests" / "_trusted_fixtures")
    (tmp_path / "workspace").mkdir()
    traj = tmp_path / "trajectory.json"
    traj.write_text(json.dumps({"session_id": "s1", "steps": []}), encoding="utf-8")
    monkeypatch.setattr(jc, "TRAJECTORY_PATH", traj)

    jc.main()

    assert [None if item is None else item.score for item in received] == [1.0, None]
    reward = json.loads((logs / "reward.json").read_text(encoding="utf-8"))
    assert reward["completion"] == 0.5 and "judge_requests" not in reward
    meta = json.loads((logs / jc.GRADE_META_NAME).read_text(encoding="utf-8"))
    assert meta["judge_requests"] == 2 and meta["judge_unanswered"] == 1


def test_strip_escaping_symlinks_blocks_snapshot_command_read_of_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    ws = tmp_path / "workspace"
    tests = tmp_path / "tests"
    ws.mkdir()
    tests.mkdir()
    secret_grader = tests / "grader.py"
    secret_grader.write_text("GROUND_TRUTH = 'secret_alias'\n", encoding="utf-8")
    (ws / "legit.txt").write_text("ok\n", encoding="utf-8")
    (ws / "intra_link.txt").symlink_to(ws / "legit.txt")
    (ws / "output.md").symlink_to(secret_grader)
    (ws / "tests_dir_link").symlink_to(tests)

    monkeypatch.setattr(jc, "WORKSPACE", ws)
    monkeypatch.setattr(jc, "TESTS", tests)

    task = types.SimpleNamespace(
        environment=types.SimpleNamespace(env_snapshot_timeout=10.0),
        env_snapshot_commands=["cat output.md"],
        env_snapshot_files=[],
        local_grader_files=[],
    )
    snap = jc.collect_snapshot(task)
    assert not (ws / "output.md").exists() and not (ws / "output.md").is_symlink()
    assert not (ws / "tests_dir_link").is_symlink()
    assert (ws / "intra_link.txt").is_symlink()
    assert "secret_alias" not in snap["cmd:cat output.md"]["stdout"]
    assert snap["cmd:cat output.md"]["exit_code"] != 0


# What every doc and web task's checker does first (`.grade_artifacts.py`, `main`): look for the contract under the
# tests folder, read it, write its report into the workspace. It also reports the modes it found, for the test.
_CHECKER = """\
import json, os, stat, sys
from pathlib import Path

tests, logs, workspace = (Path(arg) for arg in sys.argv[1:4])
contract_path = workspace / ".grade_contract.json"
ro_contract = tests / ".grade_contract.json"
if ro_contract.is_file():
    contract_path = ro_contract
contract = json.loads(contract_path.read_text(encoding="utf-8"))
reference = (tests / "grader_reference" / "gt.csv").read_text(encoding="utf-8")


def mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def writable(folder):
    try:
        (folder / ".planted").write_text("x")
    except OSError:
        return False
    return True


report = {
    "valid": contract["outputs"] == ["out.csv"] and reference == "a,b\\n",
    "contract_from": str(contract_path),
    "modes": {name: mode(tests / name) for name in (".", ".grade_contract.json", "grader_reference")},
    "logs_mode": mode(logs),
    "uid": os.geteuid(),
}
if os.environ.get("PROBE_WRITES"):
    report["tests_writable"] = writable(tests)
    report["logs_writable"] = writable(logs)
(workspace / ".grade_report.json").write_text(json.dumps(report), encoding="utf-8")
"""


def _checker_task(jc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, Path, Path, Path]:
    """A staged doc task as a host with a private umask leaves it: nothing under ``tests`` is open to others."""
    ws, tests, logs = tmp_path / "workspace", tmp_path / "tests", tmp_path / "logs"
    for folder in (ws, tests / "grader_reference", logs):
        folder.mkdir(parents=True)
    (tests / "task.yaml").write_text("task_id: T1\n", encoding="utf-8")
    (tests / ".grade_contract.json").write_text('{"outputs": ["out.csv"]}', encoding="utf-8")
    (tests / "grader_reference" / "gt.csv").write_text("a,b\n", encoding="utf-8")
    (tests / "checker.py").write_text(_CHECKER, encoding="utf-8")
    for path in (tests / "task.yaml", tests / ".grade_contract.json", tests / "grader_reference" / "gt.csv"):
        path.chmod(0o600)
    (tests / "grader_reference").chmod(0o700)
    tests.chmod(0o700)
    monkeypatch.setattr(jc, "WORKSPACE", ws)
    monkeypatch.setattr(jc, "TESTS", tests)
    monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
    task = types.SimpleNamespace(
        task_id="T1",
        environment=types.SimpleNamespace(env_snapshot_timeout=30.0),
        sandbox_grader_files=[],
        env_snapshot_commands=[f"{sys.executable} -I {tests / 'checker.py'} {tests} {logs} {ws}"],
        env_snapshot_files=[str(ws / ".grade_report.json")],
        local_grader_files=[],
    )
    return task, ws, tests, logs


def _modes(tests: Path) -> dict[str, int]:
    return {
        name: stat.S_IMODE(os.lstat(tests / name).st_mode)
        for name in (".", ".grade_contract.json", "grader_reference")
    }


@pytest.mark.parametrize("setting", [None, "", "verifier"])
def test_snapshot_commands_run_as_the_verifiers_own_user_and_change_no_mode_or_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setting: str | None
) -> None:
    """Unless a task asks for ``nobody``, its commands run as the verifier's own user, as its checker was written
    to run. Here the verifier is made to look like root, so the unprivileged user is on offer: it is not used, no
    mode under the tests folder or on the logs folder changes while the command runs, nothing is handed to
    another owner, the snapshot user is never probed, and so the sample cannot be masked for that user."""
    jc, _ = _import_verifier(monkeypatch)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    if setting is None:
        monkeypatch.delenv("CLAW_EVAL_SNAPSHOT_USER", raising=False)
    else:
        monkeypatch.setenv("CLAW_EVAL_SNAPSHOT_USER", setting)
    monkeypatch.setattr(jc, "_snapshot_unprivileged_identity", lambda: (os.getuid(), os.getgid()))

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the verifier's own user needs no mode change, owner change or probe")

    for name in ("_open_tests_for_snapshot", "_chown_workspace_for_snapshot", "_snapshot_user_probe"):
        monkeypatch.setattr(jc, name, forbidden)
    logs_mode = stat.S_IMODE(logs.stat().st_mode)
    before = _modes(tests)
    _checker_main(jc, monkeypatch, tmp_path, task)

    jc.main()

    report = json.loads((ws / ".grade_report.json").read_text(encoding="utf-8"))
    assert report["valid"] is True and report["contract_from"] == str(tests / ".grade_contract.json")
    assert report["uid"] == os.geteuid()
    assert report["modes"] == before == {".": 0o700, ".grade_contract.json": 0o600, "grader_reference": 0o700}
    assert report["logs_mode"] == logs_mode
    assert _modes(tests) == before and stat.S_IMODE(logs.stat().st_mode) == logs_mode
    assert not (logs / "mask.json").exists()
    assert json.loads((logs / "reward.json").read_text(encoding="utf-8"))["completion"] == 1.0
    assert json.loads((logs / jc.GRADE_META_NAME).read_text(encoding="utf-8"))["snapshot_exit_codes"] == [0]


def test_an_unknown_snapshot_user_setting_stops_the_verifier_before_any_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    monkeypatch.setenv("CLAW_EVAL_SNAPSHOT_USER", "root")

    with pytest.raises(RuntimeError, match="CLAW_EVAL_SNAPSHOT_USER"):
        jc.collect_snapshot(task)

    assert not (ws / ".grade_report.json").exists()


def test_a_checker_run_as_the_snapshot_user_can_read_the_tests_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Seen in a training run: every doc and web rollout scored a completion of 0. The tests folder was root-only
    for the time of the snapshot commands, the checker's first question (is the contract under the tests folder?)
    then raised ``PermissionError`` as the unprivileged user, and the grader scored a checker that never ran.

    Here the snapshot user is this test's own user, which cannot show the denial itself; the modes the checker sees
    do: the folder searchable and its files readable by others, none writable by them, the logs folder closed, and
    the modes the staged tree came with back in place afterwards."""
    jc, _ = _import_verifier(monkeypatch)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    monkeypatch.setenv("CLAW_EVAL_SNAPSHOT_USER", "nobody")
    monkeypatch.setattr(jc, "_snapshot_unprivileged_identity", lambda: (os.getuid(), os.getgid()))
    before = _modes(tests)

    snap = jc.collect_snapshot(task)

    assert snap[f"cmd:{task.env_snapshot_commands[0]}"]["exit_code"] == 0
    report = json.loads(snap[f"file:{ws / '.grade_report.json'}"]["content"])
    assert report["valid"] is True and report["contract_from"] == str(tests / ".grade_contract.json")
    assert report["modes"] == {".": 0o705, ".grade_contract.json": 0o604, "grader_reference": 0o705}
    assert report["logs_mode"] == 0o700
    assert _modes(tests) == before == {".": 0o700, ".grade_contract.json": 0o600, "grader_reference": 0o700}


@pytest.mark.skipif(os.geteuid() != 0, reason="switching to the unprivileged snapshot user needs root")
def test_a_checker_run_as_nobody_reads_the_tests_folder_and_cannot_write_it_or_the_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The same checker under the real switch, as the verifier sandbox runs it: root grades, ``nobody`` runs the
    command. It reads its contract and reference from the tests folder and can write neither that folder nor the
    verifier's logs."""
    jc, _ = _import_verifier(monkeypatch)
    for parent in (tmp_path, *tmp_path.parents):
        if stat.S_IMODE(parent.stat().st_mode) & 0o005 != 0o005:
            parent.chmod(stat.S_IMODE(parent.stat().st_mode) | 0o005)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    monkeypatch.setenv("CLAW_EVAL_SNAPSHOT_USER", "nobody")
    monkeypatch.setenv("PROBE_WRITES", "1")

    snap = jc.collect_snapshot(task)

    assert snap[f"cmd:{task.env_snapshot_commands[0]}"]["exit_code"] == 0
    report = json.loads(snap[f"file:{ws / '.grade_report.json'}"]["content"])
    assert report["valid"] is True and report["uid"] != 0
    assert report["tests_writable"] is False and report["logs_writable"] is False
    assert not (tests / ".planted").exists() and not (logs / ".planted").exists()


def _checker_main(jc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, task: Any) -> None:
    traj = tmp_path / "trajectory.json"
    traj.write_text(json.dumps({"session_id": "s1", "steps": []}), encoding="utf-8")
    monkeypatch.setattr(jc, "TRAJECTORY_PATH", traj)
    monkeypatch.setattr(jc, "TRUSTED_FIXTURES", jc.TESTS / "_trusted_fixtures")
    monkeypatch.setenv("CLAW_EVAL_JUDGE_MODE", "none")
    monkeypatch.setattr(jc.TaskDefinition, "from_yaml", classmethod(lambda cls, path: task))

    class Grader:
        def grade(self, messages, dispatches, task, env_snapshot=None):
            ran = all(env_snapshot[f"cmd:{command}"]["exit_code"] == 0 for command in task.env_snapshot_commands)
            return types.SimpleNamespace(completion=1.0 if ran else 0.0, robustness=1.0, safety=1.0)

    monkeypatch.setattr(jc, "_load_staged_grader", lambda task_id, tests: Grader())


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_a_snapshot_user_that_cannot_do_a_checkers_work_masks_the_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A snapshot user that cannot write the workspace (or read the tests folder) could only fail the task's
    commands, and the grader would score that failure as the agent's. The sample is masked before any command
    runs. A task with no commands never asks the snapshot user for anything and is graded as before."""
    jc, _ = _import_verifier(monkeypatch)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    monkeypatch.setenv("CLAW_EVAL_SNAPSHOT_USER", "nobody")
    monkeypatch.setattr(jc, "_snapshot_unprivileged_identity", lambda: (os.getuid(), os.getgid()))
    _checker_main(jc, monkeypatch, tmp_path, task)
    ws.chmod(0o500)
    try:
        with pytest.raises(SystemExit) as exc:
            jc.main()
        assert exc.value.code == 75
        assert not (logs / "reward.json").exists() and not (logs / "reward.txt").exists()
        assert json.loads((logs / "mask.json").read_text(encoding="utf-8")) == {
            "mask_reason": "snapshot_user_unusable",
            "task_id": "T1",
            "detail": {"probe_exit": 1},
        }

        (logs / "mask.json").unlink()
        task.env_snapshot_commands = []
        task.env_snapshot_files = []
        jc.main()
        assert json.loads((logs / "reward.json").read_text(encoding="utf-8"))["reward"] == 1.0
        assert "snapshot_exit_codes" not in json.loads((logs / jc.GRADE_META_NAME).read_text(encoding="utf-8"))
    finally:
        ws.chmod(0o700)


def test_grade_meta_records_how_each_snapshot_command_ended(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``grade_meta.json`` lists the exit status of the task's snapshot commands, in order, so a checker that died
    is visible beside the score it led to. Numbers only; the reward record itself is unchanged."""
    jc, _ = _import_verifier(monkeypatch)
    task, ws, tests, logs = _checker_task(jc, monkeypatch, tmp_path)
    task.env_snapshot_commands = [*task.env_snapshot_commands, "exit 3"]
    _checker_main(jc, monkeypatch, tmp_path, task)

    jc.main()

    reward = json.loads((logs / "reward.json").read_text(encoding="utf-8"))
    assert reward["completion"] == 0.0 and "snapshot_exit_codes" not in reward
    meta = json.loads((logs / jc.GRADE_META_NAME).read_text(encoding="utf-8"))
    assert meta["snapshot_exit_codes"] == [0, 3] and meta["task_id"] == "T1"


def test_clear_workspace_target_unlinks_fifo_and_staging_preserves_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    ws = tmp_path / "workspace"
    src_dir = tmp_path / "src"
    ws.mkdir()
    src_dir.mkdir()
    fifo = ws / "checker.sh"
    os.mkfifo(fifo)
    src = src_dir / "checker.sh"
    src.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    src.chmod(0o755)

    jc._safe_stage_workspace_file(src, ws, "checker.sh")
    assert (ws / "checker.sh").is_file()
    assert (ws / "checker.sh").stat().st_mode & 0o111


def test_main_masks_import_error_and_meta_write_failure_is_best_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jc, _ = _import_verifier(monkeypatch)
    logs = tmp_path / "logs"
    monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
    monkeypatch.setattr(jc, "_IMPORT_ERROR", ModuleNotFoundError("No module named 'claw_eval'"))
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 75
    assert not (logs / "reward.json").exists()
    assert json.loads((logs / "mask.json").read_text(encoding="utf-8"))["mask_reason"] == "verifier_error"

    monkeypatch.setattr(jc, "_IMPORT_ERROR", None)
    orig_atomic = jc._atomic_write_text

    def _fail_meta(path: Path, text: str) -> None:
        if path.name == jc.GRADE_META_NAME:
            raise OSError(errno.ENOSPC, "disk full on meta")
        orig_atomic(path, text)

    monkeypatch.setattr(jc, "_atomic_write_text", _fail_meta)
    jc._write_reward_record({"reward": 0.75, "passed": 1.0}, meta={"task_id": "T_meta"})
    assert json.loads((logs / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.75
    assert not (logs / jc.GRADE_META_NAME).exists()


_DUMMY_JUDGE_KEY = "nvdummy-9f3KqZ7hT2xWb8LmVc4RdYp6"  # pragma: allowlist secret
# What an echo of the key can look like: the whole value, and the two ends a "masked" quote keeps.
_DUMMY_KEY_FRAGMENTS = (_DUMMY_JUDGE_KEY, _DUMMY_JUDGE_KEY[:8], _DUMMY_JUDGE_KEY[-6:])


def _prepare_judged_main(jc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, create_judge: Any) -> Path:
    logs = tmp_path / "logs"
    monkeypatch.setattr(jc, "VERIFIER_LOGS", logs)
    monkeypatch.setattr(jc.TaskDefinition, "from_yaml", classmethod(lambda cls, path: SimpleNamespace(task_id="T1")))
    monkeypatch.setattr(jc, "_load_staged_grader", lambda task_id, tests: object())
    monkeypatch.setattr(jc, "create_judge", create_judge)
    monkeypatch.delenv("CLAW_EVAL_JUDGE_MODE", raising=False)
    monkeypatch.setenv("CLAW_EVAL_JUDGE_API_KEY", _DUMMY_JUDGE_KEY)
    monkeypatch.setenv("CLAW_EVAL_JUDGE_BASE_URL", "https://judge.invalid/v1")
    monkeypatch.setenv("CLAW_EVAL_JUDGE_MODEL", "dummy-model")
    return logs


@pytest.mark.parametrize("echo", ["whole", "partial"])
def test_main_never_records_or_prints_judge_error_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str], echo: str
) -> None:
    jc, _ = _import_verifier(monkeypatch)

    def reflecting_judge(*, model_id: str, api_key: str, base_url: str) -> None:
        quoted = api_key if echo == "whole" else f"{api_key[:8]}...{api_key[-6:]}"
        # Everything a client and its libraries can do with the text besides raising it.
        print(f"judge client: bad key {quoted}")
        print(f"judge client: bad key {quoted}", file=sys.stderr)
        os.write(2, f"low-level: {quoted}\n".encode())
        subprocess.run(["/bin/sh", "-c", 'echo "child: $1"; echo "child: $1" >&2', "sh", quoted], check=True)
        error = ValueError(f"Incorrect API key provided: {quoted}")
        error.add_note(f"request used {quoted}")
        raise error from RuntimeError(f"inner {quoted}")

    logs = _prepare_judged_main(jc, monkeypatch, tmp_path, reflecting_judge)
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 75
    assert not (logs / "reward.json").exists()

    mask_text = (logs / "mask.json").read_text(encoding="utf-8")
    assert json.loads(mask_text) == {
        "mask_reason": "verifier_error",
        "task_id": "T1",
        "detail": {"error": "ValueError"},
    }
    out, err = capfd.readouterr()
    for fragment in _DUMMY_KEY_FRAGMENTS:
        assert fragment not in mask_text
        assert fragment not in out
        assert fragment not in err
    # The script's own record still reaches stdout, and nothing else does.
    assert [json.loads(line) for line in out.splitlines()] == [json.loads(mask_text)]
    assert err == ""
    # Output is back for the caller afterwards.
    print("after")
    assert capfd.readouterr().out == "after\n"


def test_main_drops_text_exit_codes_and_odd_error_class_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    jc, _ = _import_verifier(monkeypatch)

    def exiting_judge(*, model_id: str, api_key: str, base_url: str) -> None:
        raise SystemExit(f"authentication failed for {api_key}")

    logs = _prepare_judged_main(jc, monkeypatch, tmp_path, exiting_judge)
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 1
    assert not (logs / "mask.json").exists() and not (logs / "reward.json").exists()

    def odd_class_judge(*, model_id: str, api_key: str, base_url: str) -> None:
        raise type(f"Rejected {api_key}", (RuntimeError,), {})(api_key)

    monkeypatch.setattr(jc, "create_judge", odd_class_judge)
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 75
    assert json.loads((logs / "mask.json").read_text(encoding="utf-8"))["detail"] == {"error": "Exception"}
    out, err = capfd.readouterr()
    assert _DUMMY_JUDGE_KEY not in out and _DUMMY_JUDGE_KEY not in err

    # A grader's own mask code still passes through unchanged, without its message.
    def masking_judge(*, model_id: str, api_key: str, base_url: str) -> None:
        raise RuntimeError(f"[mask:judge_unreachable] proxy said {api_key}")

    monkeypatch.setattr(jc, "create_judge", masking_judge)
    with pytest.raises(SystemExit) as exc:
        jc.main()
    assert exc.value.code == 75
    assert json.loads((logs / "mask.json").read_text(encoding="utf-8")) == {
        "mask_reason": "judge_unreachable",
        "task_id": "T1",
    }
    out, err = capfd.readouterr()
    assert _DUMMY_JUDGE_KEY not in out and _DUMMY_JUDGE_KEY not in err


def test_script_entry_point_discards_foreign_and_late_output(tmp_path: Path) -> None:
    """The real entry point on real file descriptors: a separate process whose stdout and stderr are files."""
    source = Path(__file__).resolve().parents[3] / "benchmarks" / "claweval" / "judge_claweval.py"
    logs = tmp_path / "logs"
    runner = tmp_path / "runner.py"
    runner.write_text(
        f"""
import atexit, importlib.util, logging, os, sys, types
from pathlib import Path

early = logging.StreamHandler(sys.stderr)  # holds the original stream object, as an imported library would
logging.getLogger().addHandler(early)
saved_stdout = sys.stdout

spec = importlib.util.spec_from_file_location("judge_claweval", {str(source)!r})
jc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jc)
jc._IMPORT_ERROR = None
jc.VERIFIER_LOGS = Path({str(logs)!r})
jc.TaskDefinition = types.SimpleNamespace(from_yaml=lambda path: types.SimpleNamespace(task_id="T1"))
jc._load_staged_grader = lambda task_id, tests: object()

def create_judge(*, model_id, api_key, base_url):
    quoted = api_key[:8] + "..." + api_key[-6:]
    saved_stdout.write("buffered, never flushed: " + quoted + "\\n")
    logging.getLogger().warning("retrying with %s", api_key)
    os.write(1, ("fd 1: " + quoted + "\\n").encode())
    os.system('echo "child: ' + quoted + '"; echo "child: ' + quoted + '" >&2')
    atexit.register(lambda: print("at exit: " + api_key))
    raise ValueError("Incorrect API key provided: " + quoted)

jc.create_judge = create_judge
jc.main(restore_output=False)
""",
        encoding="utf-8",
    )
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "CLAW_EVAL_JUDGE_API_KEY": _DUMMY_JUDGE_KEY,
        "CLAW_EVAL_JUDGE_BASE_URL": "https://judge.invalid/v1",
        "CLAW_EVAL_JUDGE_MODEL": "dummy-model",
    }
    stdout_path, stderr_path = tmp_path / "stdout.txt", tmp_path / "stderr.txt"
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        completed = subprocess.run(
            [sys.executable, "-I", "-B", str(runner)], stdout=out, stderr=err, env=env, check=False
        )
    assert completed.returncode == 75
    mask_text = (logs / "mask.json").read_text(encoding="utf-8")
    stdout, stderr = stdout_path.read_text(encoding="utf-8"), stderr_path.read_text(encoding="utf-8")
    assert json.loads(mask_text) == {
        "mask_reason": "verifier_error",
        "task_id": "T1",
        "detail": {"error": "ValueError"},
    }
    assert [json.loads(line) for line in stdout.splitlines()] == [json.loads(mask_text)]
    assert stderr == ""
    for fragment in _DUMMY_KEY_FRAGMENTS:
        assert fragment not in mask_text and fragment not in stdout and fragment not in stderr
