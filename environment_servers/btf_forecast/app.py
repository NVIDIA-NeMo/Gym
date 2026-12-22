# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs a Bench to the Future (BTF) question the way `futuresearch-btf`'s reference agent does.

The reference agent (`futuresearch_btf.agent.run_question`) gives the model up to `max_turns` turns:
- A turn without a tool call is answered with a nudge (`nudge`), and the episode goes on.
- Before its last turn the model is told to submit (`last_turn_message`), and from then on the research tools refuse.
  It then gets `final_attempts` more turns.
- The episode ends at the first accepted forecast. A question with no forecast after the last attempt counts as failed.

This server is `single_agent_turn_legacy`, which takes a benchmark's flat rows, with that turn rule in place of
`single_agent_turn`'s step loop. It drives the stock `simple_agent` one step (one model call and its tool calls) per
activation. The Resources Server ends the research tools when this
server posts `research_end_path`, and reports through `GET /task_state` that the task ended once a forecast is accepted.

Evaluation only: BTF's licence forbids training on its questions, so the server refuses to start when the run's token
capture covers the policy agent.
"""

import json
from typing import Any

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from environment_servers.single_agent_turn.app import SessionHandles
from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.agents import AGENT_EPISODE_STEP_LIMIT_HEADER
from nemo_gym.client import raise_boundary_failure
from nemo_gym.config import TOKEN_CAPTURE_BLOCK, get_first_server_config_dict
from nemo_gym.core import (
    AGENT_LIMIT,
    SESSION_LOST,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NgFailureEvent,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.server_runtime import SingleAgentTurnRequest, dependency_failure, is_handled_episode_failure
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


# Response metadata: the episode's model turns, and the user messages this server added with the number of output items
# that preceded each, so a transcript can be rebuilt in order.
TURNS_METADATA_KEY = "btf_turns"
INJECTED_MESSAGES_METADATA_KEY = "btf_injected_messages"


def _names_lost_session(content: bytes) -> bool:
    """Whether a 404 body says the Resources Server no longer holds the session."""
    try:
        detail = json.loads(content).get("detail")
    except (ValueError, AttributeError):
        return False
    return isinstance(detail, dict) and detail.get("failure_kind") == SESSION_LOST


class BtfForecastEnvironmentServerConfig(SingleAgentTurnLegacyEnvironmentServerConfig):
    """`single_agent_turn` with the reference agent's turn rule. Set `max_episode_steps` to `max_turns +
    final_attempts` and `end_on_task_state: true`, which the base server needs to drive the agent one step at a
    time and to read the task state between steps."""

    max_turns: PositiveInt = Field(description="The reference agent's turn limit (its `max_turns`, 30 by default).")
    final_attempts: NonNegativeInt = Field(
        description="Turns after the last one that the model gets to submit (the reference agent's FINAL_ATTEMPTS)."
    )
    nudge: str = Field(description="The user message after a turn without a tool call (the reference agent's NUDGE).")
    last_turn_message: str = Field(
        description="The user message before the last turn (the reference agent's LAST_TURN)."
    )
    research_end_path: str = Field(
        default="/end_research",
        description="The Resources Server route that ends the research tools for the session, posted before the last turn.",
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


class BtfForecastEnvironmentServer(SingleAgentTurnLegacyEnvironmentServer):
    """Run one BTF question with the reference agent's turn rule, then verify and clean up as `single_agent_turn`."""

    config: BtfForecastEnvironmentServerConfig

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self._captures_tokens(self.config.agent_server.name):
            raise ValueError(
                f"Environment Server {self.config.name!r} is evaluation-only: BTF's licence forbids training on its "
                f"questions. Turn token_id_capture off for the policy agent {self.config.agent_server.name!r}"
            )

    def _captures_tokens(self, agent_name: str) -> bool:
        """Whether the run's token capture covers ``agent_name``'s calls."""
        block = self.server_client.global_config_dict.get(TOKEN_CAPTURE_BLOCK) or {}
        agent_config = get_first_server_config_dict(self.server_client.global_config_dict, agent_name)
        return bool(block.get("enabled", False)) and (
            bool(block.get("all_agents", False)) or bool(agent_config.get("token_id_capture", False))
        )

    async def _end_research(self, handles: SessionHandles) -> None:
        """Tell the Resources Server that the research tools now refuse. A session it no longer holds is left to
        ``/verify``, which masks the episode."""
        try:
            response = await self.server_client.post(
                server_name=self.config.resources_server.name,
                url_path=self.config.research_end_path,
                cookies=handles.resources_cookies,
            )
            content = await response.read()
            if response.status == 404 and _names_lost_session(content):
                return
            await raise_boundary_failure(response, content=content)
        except Exception as error:
            raise dependency_failure(error, stage="agent") from error

    async def _run_steps(
        self, request: SingleAgentTurnRequest, handles: SessionHandles, params: Any
    ) -> NeMoGymResponse:
        """Drive the agent one turn per activation under the reference agent's turn rule.

        Each activation continues the conversation: the row's input, every earlier turn's output and the user messages
        this server added, in order. The reply carries every turn's output and their summed usage, with the turns and
        the added messages in its metadata.
        """
        config = self.config
        limit = config.max_turns + config.final_attempts
        conversation = (
            ([NeMoGymEasyInputMessage(role="user", content=params.input)] if params.input else [])
            if isinstance(params.input, str)
            else list(params.input)
        )
        history: list[Any] = []
        outputs: list[Any] = []
        injected: list[dict[str, Any]] = []
        usage = None
        response = None
        turns = 0
        termination: dict[str, str] = {}

        def add_user_message(content: str) -> None:
            history.append(NeMoGymEasyInputMessage(role="user", content=content))
            injected.append({"after_output_items": len(outputs), "content": content})

        try:
            for turn in range(limit):
                final = turn >= config.max_turns - 1
                if turn == config.max_turns - 1:
                    await self._end_research(handles)
                    add_user_message(config.last_turn_message)
                response = await self._activate_agent(
                    request,
                    handles,
                    params.model_copy(update={"input": [*conversation, *history]}),
                    activation=turn + 1,
                    headers={AGENT_EPISODE_STEP_LIMIT_HEADER: str(limit)},
                )
                turns = turn + 1
                outputs.extend(response.output)
                history.extend(response.output)
                usage = accumulate_response_usage(usage, response.usage)
                # A turn the model server failed or cancelled ends the episode. A reply cut short (incomplete) is still
                # a turn, as the reference agent counts it: without a tool call it is nudged.
                if response.status in ("failed", "cancelled"):
                    break
                if not any(item.type == "function_call" for item in response.output):
                    add_user_message(config.last_turn_message if final else config.nudge)
                    continue
                if await self._task_ended(handles):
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
                    update={"output": outputs, "usage": usage}
                )
            raise
        metadata = {
            **(response.metadata or {}),
            **termination,
            TURNS_METADATA_KEY: str(turns),
            INJECTED_MESSAGES_METADATA_KEY: json.dumps(injected),
        }
        return response.model_copy(update={"output": outputs, "usage": usage, "metadata": metadata})


if __name__ == "__main__":
    BtfForecastEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = BtfForecastEnvironmentServer.run_webserver()  # noqa: F401
