# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SaaS v1.1 evaluation and GRPO with the OpenCode + browser-use MCP agent.

The episode/capture adapter is NVIDIA first-party code first committed with
this integration. The scoring implementation derives from the NVIDIA SaaS
pipeline (Apache-2.0), original revision
9b8b72b0c8950a9eb5ca50a7d75f26e072c56130,
saas_bench/v5_exploration_guided/llm_verifier.py. Its public integration is
https://github.com/NVIDIA-NeMo/Gym/tree/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11.
"""

import asyncio
import hashlib
import json
import os
import shlex
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from nemo_gym.agents import AgentCloseSessionRequest, AgentSeedSessionRequest, AgentSessionConflictError
from nemo_gym.client import apply_rollout_prefix, get_response_json, raise_for_status
from nemo_gym.config import AgentServerRef
from nemo_gym.core import (
    JUDGE_FAILED,
    BaseEpisodeRequest,
    BaseEpisodeResponse,
    EpisodeId,
    MaterializedTask,
    OutcomeAction,
    TaskId,
    maybe_rollout_id_from_run_body,
    model_sampling_context,
    model_sampling_from_run_body,
)
from nemo_gym.server_runtime import AgentContext, BaseEnvironmentServer, BaseEnvironmentServerConfig, CleanupContext
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.saas_bench_agent.schemas import SaasBenchRunRequest, SaasBenchVerifyResponse
from responses_api_agents.saas_bench_agent.v11_runner import SaasV11Config, SaasV11WorkerRunner
from responses_api_agents.saas_bench_agent.v11_runtime import (
    PUBLIC_VERSION,
)


class SaasEnvironmentConfig(SaasV11Config, BaseEnvironmentServerConfig):
    agent_server: AgentServerRef


class SaasBenchEnvironmentServer(
    SaasV11WorkerRunner,
    BaseEnvironmentServer[BaseEpisodeRequest[SaasBenchRunRequest], BaseEpisodeResponse[SaasBenchVerifyResponse]],
):
    """Own app startup, the isolated multi-turn harness, grading and cleanup.

    The pinned worker grades live state before releasing apps for evaluation;
    GRPO grades its saved evidence. No agent-server `/run` call is made.
    """

    config: SaasEnvironmentConfig
    request_model = BaseEpisodeRequest[SaasBenchRunRequest]
    response_model = BaseEpisodeResponse[SaasBenchVerifyResponse]
    applies_model_sampling = True

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        self.setup_environment_checkpoint(app)
        self.setup_shutdown_sweep(app)
        app.post("/run")(self.run_flat)
        app.post("/aggregate_metrics")(self.aggregate_metrics)
        return app

    async def run_flat(self, row: dict):
        """Accept typed episodes or prepared flat rows at the environment boundary."""
        try:
            return await self._run_flat(row)
        except ValidationError as error:
            raise HTTPException(422, "Invalid SaaS episode request") from error

    async def _run_flat(self, row: dict):
        typed = "episode_id" in row and "task" in row
        if typed:
            request = self.request_model.model_validate(row)
        else:
            body = SaasBenchRunRequest.model_validate(row)
            rollout_id = maybe_rollout_id_from_run_body(body)
            if not rollout_id:
                raise HTTPException(422, "SaaS Bench requires _ng_rollout_id")
            request = self.request_model(
                episode_id=EpisodeId.from_capture_key(rollout_id),
                task=MaterializedTask[SaasBenchRunRequest](
                    task_id=TaskId(taskset=self.config.name, task_id=body.verifier_metadata["task_id"]),
                    task_input=body,
                ),
                model_sampling=model_sampling_from_run_body(body),
                skip_token_capture=bool(body.skip_token_capture),
            )
        response = await self.run_request(request)
        if typed:
            return response.model_dump(mode="json")
        if response.failure is not None:
            return {
                **row,
                "_ng_failure_class": response.failure.failure_kind or "environment_server_failed",
                "_ng_failure_terminal": response.failure.terminal,
                "_ng_failure_message": response.failure.failure_reason,
                "_ng_failure_stage": response.failure.stage,
            }
        return response.result.model_dump(mode="json")

    async def run(self, request, cleanup: CleanupContext):
        body = request.task.task_input.model_copy(
            update={
                "capture_rollout_id": request.episode_id.capture_key,
                "model_sampling": request.model_sampling,
                "skip_token_capture": request.skip_token_capture,
            }
        )
        self._prepare_runtime()
        identity = hashlib.sha256(request.episode_id.capture_key.encode()).hexdigest()

        async def cancel_worker():
            task = self._inflight.get(identity)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        cleanup.register_cleanup("saas episode worker", cancel_worker)
        with model_sampling_context(self.model_sampling_segment(request, trained=True)):
            result = self._response(body, await self._execute(body))
        return self.response_model(episode_id=request.episode_id, task_id=request.task.task_id, result=result)

    async def _episode(self, body, output, fingerprint, rollout_id):
        output.mkdir(parents=True, exist_ok=True)
        binding = output / "environment-binding.json"
        try:
            with binding.open("x") as stream:
                if (output / "result.json").exists():
                    raise AgentSessionConflictError("Unbound saved episode; use a fresh rollout ID")
                json.dump({"fingerprint": fingerprint}, stream)
        except FileExistsError:
            if json.loads(binding.read_text())["fingerprint"] != fingerprint:
                raise AgentSessionConflictError("Rollout ID reused with different environment inputs") from None
        if self.config.purpose == "grpo":
            sampling = model_sampling_from_run_body(body)
            if (
                sampling is None
                or sampling.temperature != 1
                or sampling.top_p != 1
                or sampling.max_output_tokens is None
            ):
                raise ValueError(
                    "Qualified GRPO capture requires framework sampling: temperature=1, top_p=1 and an output cap"
                )
            if sampling.max_output_tokens < self.config.output_tokens:
                raise ValueError("Framework output cap is smaller than the selected actor profile")
            capture = Path(self.config.training_capture_root)
            capture.mkdir(parents=True, exist_ok=True)
            request = {
                "rollout_id": rollout_id,
                "sampling": {
                    "temperature": sampling.temperature,
                    "top_p": sampling.top_p,
                    "max_tokens": sampling.max_output_tokens,
                },
            }
            path = capture / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".request.json")
            try:
                with path.open("x") as stream:
                    json.dump(request, stream)
            except FileExistsError:
                if json.loads(path.read_text()) != request:
                    raise ValueError("Sampling changed during a rollout retry") from None
        if (output / "result.json").is_file() and (output / "session-closed.json").is_file():
            result = json.loads((output / "result.json").read_text())
        else:
            result = await self._invoke_worker(body, output, rollout_id)
        if (
            self.config.purpose == "grpo"
            and result.get("status") == "completed"
            and result.get("training_judge_pending")
        ):
            if "llm_judgment" not in result:
                try:
                    result["llm_judgment"] = await asyncio.to_thread(self._judge, body, result, output, rollout_id)
                except Exception as error:
                    # Preserve the completed actor and evidence. A missing or
                    # invalid judgment is never a measured zero reward.
                    result["llm_judgment"] = {
                        "reward": 0.0,
                        "mask_sample": True,
                        "failure_reason": "Judge failed: " + type(error).__name__,
                    }
                temporary = output / "judged-result.tmp"
                temporary.write_text(json.dumps(result, allow_nan=False))
                temporary.replace(output / "result.json")
        return result

    async def _invoke_worker(self, body, output, rollout_id):
        """Seed, activate and close the harness before judging saved evidence."""
        session_id = "saas-" + hashlib.sha256(rollout_id.encode()).hexdigest()
        episode_id = EpisodeId.from_capture_key(rollout_id)
        server_name = self.config.agent_server.name
        try:
            seeded = await self.server_client.post(
                server_name=server_name,
                url_path="/v1/agent_sessions",
                json=AgentSeedSessionRequest(
                    agent_session_id=session_id,
                    episode_id=episode_id,
                    task_id=TaskId(taskset=self.config.name, task_id=body.verifier_metadata["task_id"]),
                    agent_context=AgentContext(
                        values={
                            "row": {
                                **body.model_dump(mode="json"),
                                "_ng_skip_token_capture": bool(body.skip_token_capture),
                                "_ng_model_sampling": body.model_sampling.model_dump(mode="json")
                                if body.model_sampling
                                else None,
                            }
                        }
                    ),
                ).model_dump(mode="json"),
            )
            await raise_for_status(seeded)
            cookies = {name: value.value for name, value in seeded.cookies.items()}
            activated = await self.server_client.post(
                server_name=server_name,
                url_path=apply_rollout_prefix("", rollout_id) + "/v1/responses",
                json=body.responses_create_params.model_dump(mode="json"),
                cookies=cookies,
            )
            await raise_for_status(activated)
            await get_response_json(activated)
            # Both servers use the configured shared episode artifact directory.
            return json.loads((output / "result.json").read_text())
        finally:
            closed = await self.server_client.post(
                server_name=server_name,
                url_path="/v1/agent_sessions/close",
                json=AgentCloseSessionRequest(agent_session_id=session_id, episode_id=episode_id).model_dump(
                    mode="json"
                ),
            )
            await raise_for_status(closed)
            receipt = await get_response_json(closed)
            if receipt.get("cleanup_confirmed") is not True:
                raise RuntimeError("SaaS harness cleanup was not confirmed")
            (output / "session-closed.json").write_text(
                json.dumps({"rollout_id": rollout_id, "session_id": session_id})
            )

    def _judge(self, body, result, output, rollout_id):
        # Load the hosted judge credential after the actor worker has exited.
        # The base agent removes these credentials from each worker environment.
        if self.config.llm_judge_secret_file:
            for line in Path(self.config.llm_judge_secret_file).read_text().splitlines():
                parts = shlex.split(line, comments=True)
                if parts and parts[0] == "export":
                    parts = parts[1:]
                if len(parts) == 1 and parts[0].startswith("NVIDIA_API_KEY="):
                    os.environ["NVIDIA_API_KEY"] = parts[0].split("=", 1)[1]
            if not os.environ.get("NVIDIA_API_KEY"):
                raise ValueError("Private judge credential unavailable")
        from saas_bench.opencode.training import read_calls
        from saas_bench.v5_exploration_guided.common import read, require
        from saas_bench.v5_exploration_guided.llm_verifier import (
            model_journal_evidence,
            score,
        )
        from saas_bench.v5_exploration_guided.models import configuration

        entry = read(self.config.llm_rubric_manifest)[body.verifier_metadata["task_id"]]
        path = Path(entry["path"])
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"],
            "frozen rubric file changed",
        )
        require(
            body.verifier_metadata["source_sha256"] == entry["source_sha256"],
            "rubric/source task mismatch",
        )
        rubric = read(path)
        require(
            rubric["task"]["id"] == body.verifier_metadata["task_id"],
            "rubric task ID mismatch",
        )
        calls_path = Path(self.config.training_capture_root) / (
            hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl"
        )
        evidence, images = model_journal_evidence(
            rubric["task"],
            read_calls(calls_path),
            result["native_trajectory"]
            + [{"type": "browser_use_step", "step": step} for step in result.get("browser_use_trajectory", [])],
            rollout_id,
            output / "llm_judge/images",
            browser_root=output / "browser",
        )
        config = read(self.config.llm_judge_config_path) if self.config.llm_judge_config_path else configuration()
        return score(
            rubric["task"],
            rubric,
            evidence,
            images,
            output / "llm_judge",
            config=config,
        )

    def _response(self, body, result):
        projected = dict(result)
        if self.config.purpose == "grpo" and result.get("training_judge_pending"):
            judgment = result.get("llm_judgment")
            if judgment and not judgment["mask_sample"]:
                projected.update(
                    mask_sample=False,
                    failure_kind=None,
                    verify={
                        "status": "PASS" if judgment["reward"] == 1 else "FAIL",
                        "score": judgment["reward"],
                        "reward_source": "llm_judge",
                    },
                )
        response = super()._response(body, projected)
        response.harness_version = PUBLIC_VERSION
        if self.config.purpose != "grpo" or not result.get("training_judge_pending"):
            return response
        from saas_bench.opencode.training import captured_history, read_calls
        from saas_bench.wrapper.training_capture import select_inner_calls

        rollout_id = maybe_rollout_id_from_run_body(body)
        response.native_metrics = {}
        response.native_diagnostics = {}
        try:
            calls = read_calls(
                Path(self.config.training_capture_root) / (hashlib.sha256(rollout_id.encode()).hexdigest() + ".jsonl")
            )
            calls, terminal = select_inner_calls(calls, result.get("inner_model_witnesses"), rollout_id)
            output = captured_history(calls, rollout_id, terminal)
            envelope = response.response.model_dump(mode="json")
            envelope.update(id=terminal, output=output)
            response.response = type(response.response).model_validate(envelope)
            response.terminal_response_id = terminal
            response.ng_trajectory = {
                "turns": [{"model_calls": [{"response_id": call["response"]["id"]}]} for call in calls]
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            response.mask_sample = True
            response.reward = 0.0
            response.failure_kind = "saas_bench:training_capture"
            response.failure_reason = str(error)
            response.verify_status = "CAPTURE_ERROR"
            response.failure_outcome_action = OutcomeAction.FAIL
            response.failure_outcome_attribution = "evaluation"
            return response
        judgment = result.get("llm_judgment")
        if not judgment or judgment.get("mask_sample", True):
            response.reward = 0.0
            response.mask_sample = True
            response.verify_status = "JUDGE_ERROR"
            response.failure_kind = JUDGE_FAILED
            response.failure_reason = (judgment or {}).get("failure_reason", "LLM judgment unavailable")
            response.failure_outcome_action = OutcomeAction.FAIL
            response.failure_outcome_attribution = "evaluation"
        else:
            reward = float(judgment["reward"])
            if not 0 <= reward <= 1:
                raise ValueError("LLM reward must be finite and in [0, 1]")
            response.reward = reward
            response.mask_sample = False
            response.verify_status = "JUDGED"
            response.failure_kind = None
            response.failure_reason = None
            response.failure_outcome_action = None
            response.failure_outcome_attribution = None
            response.native_metrics = {"weighted_score": reward, "execution": 1.0}
            response.native_diagnostics = {
                "task_id": body.verifier_metadata["task_id"],
                "source_sha256": body.verifier_metadata["source_sha256"],
                "rollout_id": rollout_id,
                "verifier": {"reward_source": "llm_judge", "judgment": judgment},
                "graded_response_id": terminal,
                "graded_response_sha256": hashlib.sha256(response.response.model_dump_json().encode()).hexdigest(),
            }
        return response


if __name__ == "__main__":
    SaasBenchEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasBenchEnvironmentServer.run_webserver()
