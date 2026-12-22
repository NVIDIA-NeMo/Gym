# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs a Bench to the Future (BTF) question the way `futuresearch-btf`'s reference agent does.

The reference agent (`futuresearch_btf.agent.run_question`) gives the model up to `max_turns` turns:
- A turn without a tool call is answered with a nudge (`nudge`), and the episode goes on.
- Before its last turn the model is told to submit (`last_turn_message`), and from then on the research tools refuse.
  It then gets `final_attempts` more turns.
- The episode ends at the first accepted forecast. A question with no accepted forecast after the last attempt has no
  forecast, which the Resources Server scores as the model's failure.

This server is `single_agent_turn_legacy`, which takes a benchmark's flat rows, with that turn rule in place of
`single_agent_turn`'s step loop. It drives the stock `simple_agent` one turn (one model call and its tool calls) per
activation. The Resources Server ends the research tools when this server posts `end_research_path`, and reports
through `GET /task_state` that the task ended once a forecast is accepted.

Evaluation only: BTF's licence forbids training on its questions. The server refuses to start when the run would record
the policy's tokens for training (token capture of the policy agent, or a policy model server that returns token ids).
This is a best-effort check of the configuration, not a control over what a user does with the results.
"""

import json
import logging
from collections.abc import Mapping
from typing import Any

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from environment_servers.single_agent_turn.app import SessionHandles, _names_lost_session
from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.agents import AGENT_EPISODE_STEP_LIMIT_HEADER
from nemo_gym.client import raise_boundary_failure
from nemo_gym.config import get_first_server_config_dict
from nemo_gym.core import (
    AGENT_LIMIT,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NgFailureEvent,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.models import token_capture_enabled_for_agent
from nemo_gym.server_runtime import (
    CheckpointMode,
    SingleAgentTurnRequest,
    dependency_failure,
    is_handled_episode_failure,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


LOGGER = logging.getLogger(__name__)

# Response metadata: the episode's model turns.
TURNS_METADATA_KEY = "btf_turns"
# The tool output for a call in a reply the model server cut off, which the agent does not run. Its arguments are
# usually cut off too, and then the call gets upstream's message for arguments that are not JSON.
CUT_OFF_CALL = "The reply was cut off before this call ran."


class BtfForecastEnvironmentServerConfig(SingleAgentTurnLegacyEnvironmentServerConfig):
    """`single_agent_turn_legacy` with the reference agent's turn rule. `max_episode_steps` must be `max_turns +
    final_attempts` and `end_on_task_state` true: they say what this server does, one turn per activation up to that
    many, ending once the Resources Server says the task has ended."""

    max_turns: PositiveInt = Field(description="The reference agent's turn limit (its `max_turns`).")
    final_attempts: NonNegativeInt = Field(
        description="Turns after the last one that the model gets to submit (the reference agent's FINAL_ATTEMPTS)."
    )
    nudge: str = Field(description="The user message after a turn without a tool call (the reference agent's NUDGE).")
    last_turn_message: str = Field(
        description="The user message before the last turn (the reference agent's LAST_TURN)."
    )
    end_research_path: str = Field(
        default="/episode/end_research",
        description="The Resources Server route posted before the last turn, after which the research tools refuse.",
    )

    @model_validator(mode="after")
    def _steps_match_turns(self) -> "BtfForecastEnvironmentServerConfig":
        if self.max_episode_steps != self.max_turns + self.final_attempts:
            raise ValueError(
                f"max_episode_steps must be max_turns + final_attempts ({self.max_turns + self.final_attempts}), "
                f"not {self.max_episode_steps}"
            )
        if not self.end_on_task_state:
            raise ValueError("end_on_task_state must be true: the episode ends at the first accepted forecast")
        return self


def _answer_cut_off_calls(response: NeMoGymResponse) -> list[NeMoGymFunctionCallOutput]:
    """Outputs for the tool calls of a reply the model server cut off, which the agent does not run.

    Without them the next turn would send calls that have no output, which a model endpoint can refuse. The reference
    agent runs every call; a cut-off call's arguments are usually cut off too, and it then answers with this message.
    """
    if response.incomplete_details is None:
        return []
    answered = {item.call_id for item in response.output if item.type == "function_call_output"}
    outputs = []
    for item in response.output:
        if item.type != "function_call" or item.call_id in answered:
            continue
        try:
            json.loads(item.arguments or "{}")
        except (ValueError, RecursionError) as error:
            text = json.dumps({"error": f"arguments are not valid JSON: {error}"})
        else:
            text = json.dumps({"error": CUT_OFF_CALL})
        outputs.append(NeMoGymFunctionCallOutput(type="function_call_output", call_id=item.call_id, output=text))
    return outputs


class BtfForecastEnvironmentServer(SingleAgentTurnLegacyEnvironmentServer):
    """Run one BTF question with the reference agent's turn rule, then verify and clean up as `single_agent_turn`."""

    config: BtfForecastEnvironmentServerConfig

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        reason = self._training_capture()
        if reason is not None:
            raise ValueError(
                f"Environment Server {self.config.name!r} is evaluation-only: BTF's licence forbids training on its "
                f"questions, but {reason}"
            )

    def _training_capture(self) -> str | None:
        """How this run would record the policy's tokens for training, or None."""
        global_config = self.server_client.global_config_dict
        agent = self.config.agent_server.name
        if token_capture_enabled_for_agent(global_config, agent):
            return f"token_id_capture covers the policy agent {agent!r}"
        model_server = get_first_server_config_dict(global_config, agent).get("model_server")
        model_name = model_server.get("name") if isinstance(model_server, Mapping) else None
        if model_name and global_config.get(model_name) is not None:
            if get_first_server_config_dict(global_config, model_name).get("return_token_id_information"):
                return f"the policy model server {model_name!r} returns token ids (return_token_id_information)"
        return None

    def checkpoint_mode_in_effect(self) -> CheckpointMode:
        # The turn loop records no boundary between turns, so an interrupted episode starts over with new sessions.
        return "restart_only"

    async def _end_research(self, handles: SessionHandles) -> None:
        """Tell the Resources Server that the research tools now refuse. A session it no longer holds is left to the
        episode's next tool calls, whose 404 answers make `/verify` mask the episode."""
        try:
            response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path=self.config.end_research_path,
                cookies=handles.resources_cookies,
            )
            content = await response.read()
            if response.status == 404 and _names_lost_session(content):
                return
            await raise_boundary_failure(response, content=content)
        except Exception as error:
            raise dependency_failure(error, stage="agent") from error

    async def _forecast_accepted(self, handles: SessionHandles, *, last_turn: bool) -> bool:
        """Whether the Resources Server reports the task ended. After the last turn the answer changes nothing but the
        record of what ended the episode, so a failed read then does not fail the episode."""
        if not last_turn:
            return await self._task_ended(handles)
        try:
            return await self._task_ended(handles)
        except NgFailureEvent as error:
            LOGGER.warning("Could not read the task state after the last turn: %s", error)
            return False

    async def _run_steps(
        self, request: SingleAgentTurnRequest, handles: SessionHandles, params: Any
    ) -> NeMoGymResponse:
        """Drive the agent one turn per activation under the reference agent's turn rule.

        Each activation continues the conversation: the row's input, then every earlier turn's output with the user
        messages this server added, in order. The reply carries all of them as its output, and the summed usage, with
        the number of turns in its metadata.
        """
        config = self.config
        limit = config.max_turns + config.final_attempts
        conversation = (
            ([NeMoGymEasyInputMessage(role="user", content=params.input)] if params.input else [])
            if isinstance(params.input, str)
            else list(params.input)
        )
        outputs: list[Any] = []
        usage = None
        response = None
        turns = 0
        termination: dict[str, str] = {}

        def add_user_message(content: str) -> None:
            outputs.append(NeMoGymEasyInputMessage(role="user", content=content))

        def metadata() -> dict[str, Any]:
            return {**((response.metadata if response else None) or {}), **termination, TURNS_METADATA_KEY: str(turns)}

        try:
            for turn in range(limit):
                final = turn >= config.max_turns - 1
                if turn == config.max_turns - 1:
                    await self._end_research(handles)
                    add_user_message(config.last_turn_message)
                response = await self._activate_agent(
                    request,
                    handles,
                    params.model_copy(update={"input": [*conversation, *outputs]}),
                    activation=turn + 1,
                    # One past the turns allowed: this server records the turn limit itself, so the agent treats every
                    # turn as one its caller drives and never records the limit as its own.
                    headers={AGENT_EPISODE_STEP_LIMIT_HEADER: str(limit + 1)},
                )
                turns = turn + 1
                outputs.extend(response.output)
                outputs.extend(_answer_cut_off_calls(response))
                usage = accumulate_response_usage(usage, response.usage)
                # A turn the model server failed or cancelled ends the episode. A reply cut short (incomplete) is still
                # a turn, as the reference agent counts it.
                if response.status in ("failed", "cancelled"):
                    break
                if not any(item.type == "function_call" for item in response.output):
                    add_user_message(config.last_turn_message if final else config.nudge)
                    continue
                if await self._forecast_accepted(handles, last_turn=turn == limit - 1):
                    break
            else:
                # No forecast within the turn limit: the reference agent records the question as failed. The reward
                # and the response sent to verification are unchanged; the limit is recorded as what ended the run.
                termination = {"ng_termination_reason": "max_episode_steps"}
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_LIMIT,
                    failure_reason=f"No forecast was accepted within {limit} turns",
                    stage="agent",
                )
        except NgFailureEvent as error:
            # A failure after a turn completed keeps the turns before it, with their usage, as its partial response.
            if (
                is_handled_episode_failure(error)
                and response is not None
                and error.episode_evidence.get("partial_response") is None
            ):
                error.episode_evidence["partial_response"] = response.model_copy(
                    update={"output": outputs, "usage": usage, "metadata": metadata()}
                )
            raise
        return response.model_copy(update={"output": outputs, "usage": usage, "metadata": metadata()})


if __name__ == "__main__":
    BtfForecastEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = BtfForecastEnvironmentServer.run_webserver()  # noqa: F401
