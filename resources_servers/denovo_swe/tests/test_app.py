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
"""Tests for the DeNovoSWE resources server's grading and script construction.

Grading itself (the per-file pytest collect-then-intersect-then-run sweep) is delegated to
``_denovoswe_eval.py``, a verbatim local copy of the already-validated in-container evaluator from
the SIF-based swe_agents harness; this file tests the stable contract app.py depends on
(seed_prep_script, build_eval_script, verification_files, run_verification's report.json parsing,
response shape, multi-worker entrypoint) -- and the golden/non-golden branching that is unique to
this server (no other SWE resources server here skips patch application on the golden path).

Two classes here pin bugs that were actually hit building the sibling SWE resources servers
(scale_swe, swe_rebench): a verify response missing the echoed request fields, and a
multi-worker entrypoint with no module-level `app`. Both looked fine locally and both only
failed once real traffic hit them, so the same tests are written here from the start.
"""

from types import SimpleNamespace

import pytest

from resources_servers.denovo_swe.verification import (
    CLEAN_SH_PATH,
    DOCUMENT_PATH,
    EVAL_PY_PATH,
    META_PATH,
    REPORT_BEGIN,
    REPORT_END,
    TEST_BINARY_PATH,
    TEST_PATCH_PATH,
    VerificationInputs,
    _slice,
    build_eval_script,
    drop_patch_sections,
    patch_section_path,
    run_verification,
    seed_prep_script,
    verification_files,
)


def _inputs(**overrides) -> VerificationInputs:
    base = dict(
        instance_id="langchain-ai_langgraph-supervisor-py_pr184",
        workdir="/workspace/langgraph-supervisor-py",
        base_commit="1bf5acae5966bec5b174a903be038c1d271dccd7",  # pragma: allowlist secret
        patch="diff --git a/a.py b/a.py\n",
        test_patch="diff --git a/tests/test_a.py b/tests/test_a.py\n",
        document="# langgraph-supervisor-py\n\nA spec the agent must implement.\n",
        pypi_name="langgraph-supervisor",
        passed_ptp=["tests/test_a.py::test_one"],
        failed_ptp=[],
    )
    base.update(overrides)
    return VerificationInputs(**base)


class TestPatchSectionPath:
    def test_extracts_the_b_path_from_a_simple_diff(self) -> None:
        section = "diff --git a/src/foo.py b/src/foo.py\n--- a/src/foo.py\n+++ b/src/foo.py\n@@ -1 +1 @@\n-x\n+y\n"
        assert patch_section_path(section) == "src/foo.py"

    def test_a_new_file_uses_the_b_path(self) -> None:
        section = "diff --git a/src/new.py b/src/new.py\n--- /dev/null\n+++ b/src/new.py\n@@ -0,0 +1 @@\n+x\n"
        assert patch_section_path(section) == "src/new.py"


class TestDropPatchSections:
    def test_drops_sections_matching_given_paths(self) -> None:
        patch = (
            "diff --git a/keep.py b/keep.py\n--- a/keep.py\n+++ b/keep.py\n@@ -1 +1 @@\n-x\n+y\n"
            "diff --git a/drop.py b/drop.py\n--- /dev/null\n+++ b/drop.py\n@@ -0,0 +1 @@\n+z\n"
        )
        result = drop_patch_sections(patch, {"drop.py"})
        assert "keep.py" in result
        assert "drop.py" not in result


class TestSeedPrepScript:
    def test_wipes_before_reinjecting_the_document(self) -> None:
        script = seed_prep_script("/workspace/pkg")
        clean_idx = script.index(CLEAN_SH_PATH)
        readme_idx = script.index("README.md")
        assert clean_idx < readme_idx

    def test_targets_the_given_workdir(self) -> None:
        script = seed_prep_script("/workspace/pkg")
        assert "/workspace/pkg" in script


class TestSeedPrepScriptRuns:
    """Run the generated script with bash. A failing step must reach the receipt, and the script must stay nonfatal."""

    @staticmethod
    def _run(tmp_path, *, cleaner_exit: int, workdir_exists: bool, git_repo: bool = False):
        import shutil
        import subprocess

        from resources_servers.denovo_swe.verification import DOCUMENT_PATH, seed_prep_script

        if shutil.which("bash") is None:
            pytest.skip("bash is not installed")
        workdir = tmp_path / "pkg"
        if workdir_exists:
            workdir.mkdir()
            (workdir / "source.py").write_text("print('the implementation')\n")
            if git_repo:
                subprocess.run(["git", "init", "-q", str(workdir)], check=True)
        cleaner = tmp_path / "clean.sh"
        cleaner.write_text(f'#!/bin/bash\nrm -f "$1/source.py"\nexit {cleaner_exit}\n')
        document = tmp_path / "document.md"
        document.write_text("# The spec\n")
        script = (
            seed_prep_script(str(workdir))
            .replace(CLEAN_SH_PATH, str(cleaner))
            .replace(DOCUMENT_PATH, str(document))
            .replace("/tmp/denovoswe_clean.log", str(tmp_path / "clean.log"))
        )
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
        return result, workdir

    def test_a_working_seed_prep_prints_no_failure_receipt(self, tmp_path) -> None:
        from resources_servers.denovo_swe.verification import seed_prep_failures

        result, workdir = self._run(tmp_path, cleaner_exit=0, workdir_exists=True)
        assert result.returncode == 0
        assert seed_prep_failures(result.stdout) == []
        assert (workdir / "README.md").read_text() == "# The spec\n" and not (workdir / "source.py").exists()

    def test_a_failing_cleaner_is_reported_and_the_script_stays_nonfatal(self, tmp_path) -> None:
        from resources_servers.denovo_swe.verification import seed_prep_failures

        result, workdir = self._run(tmp_path, cleaner_exit=3, workdir_exists=True)
        assert result.returncode == 0  # unchanged: the script never fails
        assert seed_prep_failures(result.stdout) == ["clean"]
        assert (workdir / "README.md").exists()  # seeding went on: the README was still injected

    def test_a_failing_readme_copy_is_reported(self, tmp_path) -> None:
        from resources_servers.denovo_swe.verification import seed_prep_failures

        result, _ = self._run(tmp_path, cleaner_exit=0, workdir_exists=False)
        assert result.returncode == 0
        assert seed_prep_failures(result.stdout) == ["readme"]

    def test_both_failures_are_reported(self, tmp_path) -> None:
        from resources_servers.denovo_swe.verification import seed_prep_failures

        result, _ = self._run(tmp_path, cleaner_exit=1, workdir_exists=False)
        assert result.returncode == 0
        assert seed_prep_failures(result.stdout) == ["clean", "readme"]

    def test_a_failed_amend_on_an_image_without_git_history_is_not_a_failure(self, tmp_path) -> None:
        # The repository is created after this script runs, so the amend failing here is expected.
        from resources_servers.denovo_swe.verification import seed_prep_failures

        result, workdir = self._run(tmp_path, cleaner_exit=0, workdir_exists=True, git_repo=False)
        assert seed_prep_failures(result.stdout) == [] and (workdir / "README.md").exists()

    def test_the_receipt_is_read_from_stdout_only_where_the_marker_starts_a_line(self) -> None:
        from resources_servers.denovo_swe.verification import SEED_PREP_FAILED_MARKER, seed_prep_failures

        assert seed_prep_failures(None) == [] and seed_prep_failures("") == []
        assert seed_prep_failures(f"noise\n{SEED_PREP_FAILED_MARKER} clean readme\n") == ["clean", "readme"]
        assert seed_prep_failures(f"echo {SEED_PREP_FAILED_MARKER} clean") == []


class TestBuildEvalScript:
    def test_golden_path_skips_the_wipe_and_patch_apply(self) -> None:
        script = build_eval_script(_inputs(), is_golden=True)
        assert CLEAN_SH_PATH not in script
        assert "nemo_gym_patch.diff" not in script

    def test_non_golden_path_wipes_and_reinjects_the_document(self) -> None:
        script = build_eval_script(_inputs(), is_golden=False)
        assert CLEAN_SH_PATH in script
        assert "README.md" in script

    def test_non_golden_path_applies_the_patch_when_present(self) -> None:
        script = build_eval_script(_inputs(patch="diff --git a/a.py b/a.py\n"), is_golden=False)
        assert "nemo_gym_patch.diff" in script

    def test_non_golden_path_omits_patch_apply_when_patch_is_empty(self) -> None:
        script = build_eval_script(_inputs(patch=""), is_golden=False)
        assert "nemo_gym_patch.diff" not in script

    def test_golden_path_never_applies_a_patch_even_if_one_is_present(self) -> None:
        # is_golden gates on the flag, not patch emptiness -- an agent that crashed/timed out
        # produces an empty patch too, and keying on emptiness would conflate the two.
        script = build_eval_script(_inputs(patch="diff --git a/a.py b/a.py\n"), is_golden=True)
        assert "nemo_gym_patch.diff" not in script

    def test_checks_out_the_base_commit(self) -> None:
        script = build_eval_script(_inputs(), is_golden=True)
        assert "1bf5acae5966bec5b174a903be038c1d271dccd7" in script  # pragma: allowlist secret

    def test_deletes_pre_existing_test_files(self) -> None:
        script = build_eval_script(_inputs(), is_golden=True)
        assert "-iname tests" in script
        assert "conftest.py" in script

    def test_applies_test_patch(self) -> None:
        script = build_eval_script(_inputs(), is_golden=True)
        assert TEST_PATCH_PATH in script

    def test_reinstalls_the_package_by_pypi_name(self) -> None:
        script = build_eval_script(_inputs(pypi_name="langgraph-supervisor"), is_golden=True)
        assert "langgraph-supervisor" in script
        assert "pip install -e ." in script

    def test_runs_the_eval_script_and_brackets_the_report(self) -> None:
        script = build_eval_script(_inputs(), is_golden=True)
        assert EVAL_PY_PATH in script
        assert REPORT_BEGIN in script
        assert REPORT_END in script

    def test_slice_extracts_between_markers(self) -> None:
        log = f'noise before\n{REPORT_BEGIN}\n{{"reward": "1"}}\n{REPORT_END}\nnoise after'
        sliced = _slice(log, REPORT_BEGIN, REPORT_END)
        assert "noise before" not in sliced
        assert "noise after" not in sliced
        assert '"reward": "1"' in sliced


class TestVerificationFiles:
    def test_always_ships_the_clean_and_eval_scripts_and_meta(self) -> None:
        files = verification_files(_inputs(), is_golden=True)
        assert CLEAN_SH_PATH in files
        assert EVAL_PY_PATH in files
        assert META_PATH in files
        assert DOCUMENT_PATH in files
        assert TEST_PATCH_PATH in files

    def test_ships_the_binary_archive_only_when_present(self) -> None:
        files = verification_files(_inputs(test_binary_archive_b64=""), is_golden=True)
        assert files[TEST_BINARY_PATH] == ""

    def test_golden_never_ships_a_patch_file(self) -> None:
        files = verification_files(_inputs(patch="diff --git a/a.py b/a.py\n"), is_golden=True)
        assert "/tmp/nemo_gym_patch.diff" not in files

    def test_non_golden_ships_the_patch_file_when_present(self) -> None:
        files = verification_files(_inputs(patch="diff --git a/a.py b/a.py\n"), is_golden=False)
        assert "/tmp/nemo_gym_patch.diff" in files

    def test_meta_carries_passed_ptp(self) -> None:
        import json

        files = verification_files(_inputs(passed_ptp=["a::b", "a::c"]), is_golden=True)
        meta = json.loads(files[META_PATH])
        assert meta["passed_ptp"] == ["a::b", "a::c"]


class _FakeSandbox:
    def __init__(self, stdout: str, return_code: int = 0) -> None:
        self._result = SimpleNamespace(stdout=stdout, stderr="", return_code=return_code)
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_s=None):
        self.commands.append(command)
        return self._result


class TestRunVerification:
    @pytest.mark.asyncio
    async def test_resolved_iff_reward_is_the_string_one(self) -> None:
        report = '{"_test_completed": true, "reward": "1", "passed": 1, "total_expected": 1}'
        log = f"{REPORT_BEGIN}\n{report}\n{REPORT_END}\n"
        result = await run_verification(sandbox=_FakeSandbox(log), inputs=_inputs(), is_golden=True)
        assert result.completed and result.resolved

    @pytest.mark.asyncio
    async def test_reward_zero_is_not_resolved(self) -> None:
        report = '{"_test_completed": true, "reward": "0", "passed": 0, "total_expected": 1}'
        log = f"{REPORT_BEGIN}\n{report}\n{REPORT_END}\n"
        result = await run_verification(sandbox=_FakeSandbox(log), inputs=_inputs(), is_golden=True)
        assert result.completed and not result.resolved

    @pytest.mark.asyncio
    async def test_missing_workdir_is_incomplete_not_a_zero(self) -> None:
        result = await run_verification(sandbox=_FakeSandbox("", return_code=97), inputs=_inputs(), is_golden=True)
        assert result.completed is False
        assert result.resolved is False
        assert "not present in the image" in result.error

    @pytest.mark.asyncio
    async def test_no_report_produced_is_incomplete(self) -> None:
        result = await run_verification(sandbox=_FakeSandbox("nothing bracketed"), inputs=_inputs(), is_golden=True)
        assert result.completed is False
        assert result.resolved is False

    @pytest.mark.asyncio
    async def test_malformed_report_is_incomplete_not_a_crash(self) -> None:
        log = f"{REPORT_BEGIN}\nnot valid json\n{REPORT_END}\n"
        result = await run_verification(sandbox=_FakeSandbox(log), inputs=_inputs(), is_golden=True)
        assert result.completed is False
        assert result.resolved is False
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_carries_the_per_file_report_through_as_test_results(self) -> None:
        report = '{"_test_completed": true, "reward": "1", "per_file": {"tests/test_a.py": {"passed": 1}}}'
        log = f"{REPORT_BEGIN}\n{report}\n{REPORT_END}\n"
        result = await run_verification(sandbox=_FakeSandbox(log), inputs=_inputs(), is_golden=True)
        assert result.test_results["per_file"]["tests/test_a.py"]["passed"] == 1


class TestVerifyResponseShape:
    """BaseVerifyResponse extends BaseVerifyRequest, so the request fields are REQUIRED on the
    way out. Building the response from scratch drops them and the resulting ValidationError
    surfaces to the caller as a bare JSON string -- which is how a fully successful verification
    can still fail the whole sweep. (Hit for real in resources_servers/swe_rebench/app.py.)"""

    @staticmethod
    def _body() -> dict:
        return {
            "instance_id": "langchain-ai_langgraph-supervisor-py_pr184",
            "workdir": "/workspace/langgraph-supervisor-py",
            "image_ref": "docker.io/aweaiteam/denovoswe:langchain-ai_langgraph-supervisor-py_pr184",
            "base_commit": "1bf5acae5966bec5b174a903be038c1d271dccd7",  # pragma: allowlist secret
            "language": "python",
            "passed_ptp": [],
            "failed_ptp": [],
            "responses_create_params": {"input": []},
            "response": {
                "output": [],
                "id": "",
                "created_at": 0,
                "model": "",
                "object": "response",
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
        }

    def test_spreading_the_request_body_satisfies_the_response_model(self) -> None:
        from resources_servers.denovo_swe.app import DeNovoSWEVerifyResponse

        response = DeNovoSWEVerifyResponse.model_validate(
            self._body()
            | {
                "reward": 1.0,
                "evaluation_completed": True,
                "resolved": True,
                "patch_applied": True,
                "test_results": {"reward": "1"},
                "test_output": "",
                "error": None,
                "eval_sandbox_start_time_taken": 0.1,
                "patch_verification_time_taken": 0.2,
            }
        )
        assert response.instance_id == "langchain-ai_langgraph-supervisor-py_pr184"

    def test_building_from_scratch_without_the_request_fields_fails(self) -> None:
        from resources_servers.denovo_swe.app import DeNovoSWEVerifyResponse

        with pytest.raises(Exception):
            DeNovoSWEVerifyResponse.model_validate(
                {
                    "reward": 1.0,
                    "evaluation_completed": True,
                    "resolved": True,
                    "patch_applied": True,
                    "instance_id": "x",
                    "language": "python",
                    "test_results": None,
                    "test_output": "",
                    "error": None,
                    "eval_sandbox_start_time_taken": 0.1,
                    "patch_verification_time_taken": 0.2,
                }
            )


class TestAntiCheating:
    """seed_session must scrub the sandbox's git history before an agent gets control of it. See
    resources_servers/swebench/anti_cheat.py."""

    @staticmethod
    def _source() -> str:
        from pathlib import Path

        return (Path(__file__).resolve().parent.parent / "app.py").read_text()

    def test_seed_session_calls_the_shared_anti_cheat_helper(self) -> None:
        source = self._source()
        assert "from resources_servers.swebench.anti_cheat import apply_anti_cheat_setup" in source
        assert "apply_anti_cheat_setup(" in source

    def test_config_enables_it_by_default(self) -> None:
        from resources_servers.denovo_swe.app import DeNovoSWEResourcesServerConfig

        assert DeNovoSWEResourcesServerConfig.model_fields["apply_anti_cheating"].default is True

    def test_seed_session_ensures_a_git_repo_before_scrubbing(self) -> None:
        source = self._source()
        assert "_ensure_git_repo(" in source
        ensure_idx = source.index("await self._ensure_git_repo(")
        anti_cheat_idx = source.index("apply_anti_cheat_setup(sandbox")
        assert ensure_idx < anti_cheat_idx

    def test_agent_facing_config_turns_it_on(self) -> None:
        from pathlib import Path

        import yaml

        config = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "denovo_swe.yaml").read_text())
        assert config["denovo_swe_resources_server"]["resources_servers"]["denovo_swe"]["apply_anti_cheating"] is True


class TestMultiWorkerEntrypoint:
    """num_workers > 1 makes uvicorn re-import this entrypoint by path in each forked child.
    Without a module-level `app`, every child exits and uvicorn stops the parent, so the server
    never binds -- the symptom is a flood of connection errors from clients talking to a dead
    port, not an ImportError. (Hit for real in resources_servers/swe_rebench/app.py.)"""

    @staticmethod
    def _source() -> str:
        from pathlib import Path

        return (Path(__file__).resolve().parent.parent / "app.py").read_text()

    def test_exposes_a_module_level_app_for_forked_workers(self) -> None:
        source = self._source()
        assert "is_nemo_gym_fastapi_entrypoint(__file__)" in source
        assert "app = DeNovoSWEResourcesServer.run_webserver()" in source

    def test_the_config_that_needs_it_still_sets_num_workers(self) -> None:
        """Pins the pair: if num_workers is configured, the entrypoint branch must exist."""
        from pathlib import Path

        import yaml

        config = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "denovo_swe.yaml").read_text())
        for name, block in config.items():
            workers = block["resources_servers"]["denovo_swe"].get("num_workers")
            if workers and workers > 1:
                assert "is_nemo_gym_fastapi_entrypoint(__file__)" in self._source(), (
                    f"{name} sets num_workers={workers} but the entrypoint has no module-level app"
                )


class TestVerifyRecordsWhatItGradesDespiteAFailure:
    """Grading is unchanged: a patch that could not be extracted is graded as an empty patch. A sandbox failure, or a
    session whose base commit was already consumed, is recorded; the agent's own damage to its checkout is not."""

    @staticmethod
    def _server(monkeypatch):
        from unittest.mock import AsyncMock, MagicMock

        from nemo_gym.client import ServerClient
        from resources_servers.denovo_swe import app as denovo_app
        from resources_servers.denovo_swe.app import DeNovoSWEResourcesServer, DeNovoSWEResourcesServerConfig
        from resources_servers.denovo_swe.verification import VerificationResult

        config = DeNovoSWEResourcesServerConfig(
            host="localhost", port=0, entrypoint="", name="", sandbox_provider="p", sandbox_config={}
        )
        server = DeNovoSWEResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        server._create_sandbox = AsyncMock(return_value=MagicMock())
        server._stop_sandbox = AsyncMock()
        graded = VerificationResult(
            completed=True, resolved=False, patch_applied=False, test_results={}, test_output="", error=None
        )
        run_verification = AsyncMock(return_value=graded)
        monkeypatch.setattr(denovo_app, "run_verification", run_verification)
        return server, run_verification

    @staticmethod
    def _body():
        from resources_servers.denovo_swe.app import DeNovoSWEVerifyRequest

        return DeNovoSWEVerifyRequest.model_validate(TestVerifyResponseShape._body())

    @staticmethod
    def _request():
        from starlette.requests import Request

        from nemo_gym.client import SESSION_ID_KEY

        return Request({"type": "http", "session": {SESSION_ID_KEY: "s1"}})

    @staticmethod
    def _recorded(log):
        return [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]

    async def test_a_session_without_a_base_commit_is_graded_as_before_and_recorded(self, monkeypatch) -> None:
        from nemo_gym.core import RequestFailureLog

        server, run_verification = self._server(monkeypatch)
        with RequestFailureLog.capture() as log:
            result = await server.verify(self._request(), self._body())

        assert result.reward == 0.0 and result.mask_sample is False and result.evaluation_completed is True
        assert "no base commit recorded" in result.error
        assert run_verification.await_args.kwargs["inputs"].patch == ""
        (event,) = self._recorded(log)
        assert (event.boundary.value, event.failure_kind, event.stage) == (
            "resources_server",
            "session_lost",
            "verification",
        )

    async def test_a_sandbox_failure_during_extraction_is_graded_as_before_and_recorded(self, monkeypatch) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from nemo_gym.core import RequestFailureLog

        server, run_verification = self._server(monkeypatch)
        server._session_id_to_base_commit["s1"] = "abc123"
        sandbox = MagicMock()
        sandbox.exec = AsyncMock(side_effect=ConnectionError("provider gone"))
        server._session_id_to_sandbox["s1"] = sandbox
        with RequestFailureLog.capture() as log:
            result = await server.verify(self._request(), self._body())

        assert result.reward == 0.0 and result.mask_sample is False and result.evaluation_completed is True
        assert "provider gone" in result.error
        assert run_verification.await_args.kwargs["inputs"].patch == ""
        (event,) = self._recorded(log)
        assert event.failure_kind == "verifier_error" and "provider gone" in event.failure_reason

    async def test_a_provider_failure_keeps_its_cause_in_the_row_and_the_event(self, monkeypatch) -> None:
        # Some providers report a failure with no usable exit code and put the cause (a 503, say) in stderr.
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        from nemo_gym.core import RequestFailureLog

        server, _ = self._server(monkeypatch)
        server._session_id_to_base_commit["s1"] = "abc123"
        sandbox = MagicMock()
        sandbox.exec = AsyncMock(
            return_value=SimpleNamespace(
                return_code=-1, error_type="provider", stdout="", stderr="503 Service Unavailable"
            )
        )
        server._session_id_to_sandbox["s1"] = sandbox
        with RequestFailureLog.capture() as log:
            result = await server.verify(self._request(), self._body())

        assert "503 Service Unavailable" in result.error
        (event,) = self._recorded(log)
        assert "503 Service Unavailable" in event.failure_reason

    async def test_agent_caused_git_damage_is_graded_and_records_nothing(self, monkeypatch) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        from nemo_gym.core import RequestFailureLog

        server, run_verification = self._server(monkeypatch)
        server._session_id_to_base_commit["s1"] = "abc123"
        sandbox = MagicMock()
        sandbox.exec = AsyncMock(
            return_value=SimpleNamespace(return_code=128, error_type=None, stdout="", stderr="fatal: not a git repo")
        )
        server._session_id_to_sandbox["s1"] = sandbox
        with RequestFailureLog.capture() as log:
            result = await server.verify(self._request(), self._body())

        assert result.reward == 0.0 and result.mask_sample is False and result.evaluation_completed is True
        assert "not a git repo" in result.error
        assert run_verification.await_args.kwargs["inputs"].patch == ""
        assert self._recorded(log) == []

    @pytest.mark.parametrize(
        "exec_result, is_agents",
        [
            (SimpleNamespace(return_code=128, error_type=None, stdout="", stderr="fatal"), True),
            (SimpleNamespace(return_code=None, error_type="timeout", stdout="", stderr=""), False),
            (SimpleNamespace(return_code=1, error_type="provider", stdout="", stderr="x"), False),
        ],
    )
    async def test_extraction_tells_a_git_failure_from_a_sandbox_failure(
        self, exec_result, is_agents, monkeypatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from resources_servers.denovo_swe.app import AgentRepositoryError

        server, _ = self._server(monkeypatch)
        sandbox = MagicMock()
        sandbox.exec = AsyncMock(return_value=exec_result)
        server._session_id_to_sandbox["s1"] = sandbox

        with pytest.raises(RuntimeError) as raised:
            await server._extract_model_patch("s1", "/workspace/repo", "abc123")

        assert isinstance(raised.value, AgentRepositoryError) == is_agents
        server._stop_sandbox.assert_awaited_once_with(sandbox)


class TestSeedAndRetriesRecordWhatTheyScoreDespite:
    """Seeding goes on, and a verification that never completes is scored 0, as before. Each is recorded."""

    @staticmethod
    def _sandbox(**failing):
        """A sandbox whose commands succeed unless their text contains a key of ``failing``."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        async def run(command, **kwargs):
            for needle, (code, out, err) in failing.items():
                if needle in command:
                    return SimpleNamespace(return_code=code, error_type=None, stdout=out, stderr=err)
            return SimpleNamespace(return_code=0, error_type=None, stdout="abc123\n", stderr="")

        sandbox = MagicMock()
        sandbox.exec = AsyncMock(side_effect=run)
        sandbox._handle.sandbox_id = "sb-1"
        return sandbox

    @staticmethod
    def _server(monkeypatch, sandbox):
        from unittest.mock import AsyncMock, MagicMock

        from nemo_gym.client import ServerClient
        from resources_servers.denovo_swe.app import DeNovoSWEResourcesServer, DeNovoSWEResourcesServerConfig

        config = DeNovoSWEResourcesServerConfig(
            host="localhost",
            port=0,
            entrypoint="",
            name="",
            sandbox_provider="p",
            sandbox_config={},
            apply_anti_cheating=False,
            inconclusive_verification_retries=1,
        )
        server = DeNovoSWEResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        server._create_sandbox = AsyncMock(return_value=sandbox)
        server._stop_sandbox = AsyncMock()
        return server

    @staticmethod
    def _request():
        from starlette.requests import Request

        from nemo_gym.client import SESSION_ID_KEY

        return Request({"type": "http", "session": {SESSION_ID_KEY: "s1"}})

    @staticmethod
    def _seed_body():
        from resources_servers.denovo_swe.app import DeNovoSWESeedSessionRequest

        return DeNovoSWESeedSessionRequest.model_validate(
            {
                k: v
                for k, v in TestVerifyResponseShape._body().items()
                if k not in ("responses_create_params", "response")
            }
        )

    @staticmethod
    def _recorded(log):
        return [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]

    async def test_a_healthy_seed_records_nothing(self, monkeypatch) -> None:
        from nemo_gym.core import RequestFailureLog

        server = self._server(monkeypatch, self._sandbox())
        with RequestFailureLog.capture() as log:
            await server.seed_session(self._request(), self._seed_body())
        assert server._session_id_to_base_commit["s1"] == "abc123"
        assert self._recorded(log) == []

    async def test_seed_failures_are_recorded_and_seeding_goes_on_as_before(self, monkeypatch) -> None:
        from nemo_gym.core import RequestFailureLog

        sandbox = self._sandbox(
            **{
                "nemo_gym_seed_prep.sh": (1, "", "wipe failed"),
                "rev-parse --git-dir": (128, "", "not a repo"),
                "git init": (1, "", "init failed"),
                "rev-parse HEAD": (128, "", "no HEAD"),
            }
        )
        server = self._server(monkeypatch, sandbox)
        with RequestFailureLog.capture() as log:
            response = await server.seed_session(self._request(), self._seed_body())

        assert response.sandbox_handle == "sb-1"  # unchanged: seeding still returns the sandbox
        assert server._session_id_to_base_commit["s1"] == ""  # unchanged: the empty base commit is stored
        events = self._recorded(log)
        assert len(events) == 3
        assert {(e.boundary.value, e.failure_kind, e.stage) for e in events} == {
            ("resources_server", "verifier_error", "seed")
        }
        reasons = " | ".join(e.failure_reason for e in events)
        assert "wipe failed" in reasons and "init failed" in reasons and "no HEAD" in reasons

    async def test_a_seed_prep_that_exits_zero_but_reports_a_failed_step_is_recorded(self, monkeypatch) -> None:
        # The real script exits 0 whatever happens; its receipt on stdout is what says a step failed.
        from nemo_gym.core import RequestFailureLog

        sandbox = self._sandbox(**{"nemo_gym_seed_prep.sh": (0, "NEMO_GYM_SEED_PREP_FAILED: clean readme\n", "")})
        server = self._server(monkeypatch, sandbox)
        with RequestFailureLog.capture() as log:
            response = await server.seed_session(self._request(), self._seed_body())

        assert response.sandbox_handle == "sb-1"  # unchanged: seeding is nonfatal
        assert server._session_id_to_base_commit["s1"] == "abc123"  # unchanged
        (event,) = self._recorded(log)
        assert (event.boundary.value, event.failure_kind, event.stage) == (
            "resources_server",
            "verifier_error",
            "seed",
        )
        assert "seed prep" in event.failure_reason and "clean, readme" in event.failure_reason

    async def test_a_failing_cleaner_through_the_real_script_is_recorded_by_seed_session(
        self, monkeypatch, tmp_path
    ) -> None:
        # The reproduction from review: the generated script runs for real, its cleaner fails, and it exits 0.
        import shutil
        import subprocess
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from nemo_gym.core import RequestFailureLog
        from resources_servers.denovo_swe.verification import CLEAN_SH_PATH, DOCUMENT_PATH

        if shutil.which("bash") is None:
            pytest.skip("bash is not installed")
        cleaner = tmp_path / "clean.sh"
        cleaner.write_text("#!/bin/bash\nexit 3\n")
        document = tmp_path / "document.md"
        document.write_text("# The spec\n")
        uploaded: dict = {}
        sandbox = self._sandbox()
        other_commands = sandbox.exec.side_effect

        async def create(body, files=None):
            uploaded.update(files or {})
            return sandbox

        async def exec_(command, **kwargs):
            if "nemo_gym_seed_prep.sh" not in command:
                return await other_commands(command, **kwargs)
            script = (
                uploaded["/tmp/nemo_gym_seed_prep.sh"]
                .replace(CLEAN_SH_PATH, str(cleaner))
                .replace(DOCUMENT_PATH, str(document))
                .replace("/tmp/denovoswe_clean.log", str(tmp_path / "clean.log"))
            )
            ran = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
            return SimpleNamespace(return_code=ran.returncode, error_type=None, stdout=ran.stdout, stderr=ran.stderr)

        sandbox.exec = AsyncMock(side_effect=exec_)
        server = self._server(monkeypatch, sandbox)
        server._create_sandbox = AsyncMock(side_effect=create)
        with RequestFailureLog.capture() as log:
            response = await server.seed_session(self._request(), self._seed_body())

        assert response.sandbox_handle == "sb-1"  # a normal session, as the review reproduced
        (event,) = self._recorded(log)
        assert event.failure_kind == "verifier_error" and event.stage == "seed"
        assert "clean" in event.failure_reason

    async def test_a_failed_untracked_listing_is_recorded_and_seeding_goes_on_as_before(self, monkeypatch) -> None:
        from nemo_gym.core import RequestFailureLog

        server = self._server(monkeypatch, self._sandbox(**{"ls-files": (128, "", "fatal: index corrupt")}))
        with RequestFailureLog.capture() as log:
            response = await server.seed_session(self._request(), self._seed_body())

        assert response.sandbox_handle == "sb-1"  # unchanged
        assert server._session_id_to_pristine_untracked["s1"] == frozenset()  # unchanged: an empty list
        (event,) = self._recorded(log)
        assert (event.boundary.value, event.failure_kind, event.stage) == (
            "resources_server",
            "verifier_error",
            "seed",
        )
        assert "untracked" in event.failure_reason and "index corrupt" in event.failure_reason

    @pytest.mark.parametrize(
        "ls_files_result",
        [
            "returns_no_exit_code",
            "raises",
        ],
    )
    async def test_an_untracked_listing_that_reports_no_exit_code_or_raises_is_recorded(
        self, monkeypatch, ls_files_result
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from nemo_gym.core import RequestFailureLog

        sandbox = self._sandbox()
        answer = sandbox.exec.side_effect

        async def exec_(command, **kwargs):
            if "ls-files" in command:
                if ls_files_result == "raises":
                    raise ConnectionError("sandbox gone")
                return SimpleNamespace(return_code=None, error_type="timeout", stdout="", stderr="")
            return await answer(command, **kwargs)

        sandbox.exec = AsyncMock(side_effect=exec_)
        server = self._server(monkeypatch, sandbox)
        with RequestFailureLog.capture() as log:
            await server.seed_session(self._request(), self._seed_body())

        assert server._session_id_to_pristine_untracked["s1"] == frozenset()  # unchanged
        (event,) = self._recorded(log)
        assert event.failure_kind == "verifier_error" and event.stage == "seed"

    @pytest.mark.parametrize("completed, recorded", [(False, 1), (True, 0)])
    async def test_verification_that_never_completes_is_scored_zero_and_recorded(
        self, monkeypatch, completed, recorded
    ) -> None:
        from unittest.mock import AsyncMock

        from nemo_gym.core import RequestFailureLog
        from resources_servers.denovo_swe import app as denovo_app
        from resources_servers.denovo_swe.verification import VerificationResult

        server = self._server(monkeypatch, self._sandbox())
        server.config.is_verifying_golden_patch = True
        result = VerificationResult(
            completed=completed,
            resolved=False,
            patch_applied=False,
            test_results={},
            test_output="",
            error="no report",
        )
        run_verification = AsyncMock(return_value=result)
        monkeypatch.setattr(denovo_app, "run_verification", run_verification)

        with RequestFailureLog.capture() as log:
            response = await server.verify(self._request(), TestVerifyRecordsWhatItGradesDespiteAFailure._body())

        assert response.reward == 0.0 and response.mask_sample is False  # unchanged
        assert response.evaluation_completed is completed
        assert run_verification.await_count == (2 if not completed else 1)  # the retry setting is unchanged
        events = self._recorded(log)
        assert len(events) == recorded
        if recorded:
            assert events[0].failure_kind == "verifier_error" and "after 2 attempt(s)" in events[0].failure_reason
