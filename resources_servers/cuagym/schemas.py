# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schemas for the CUA-Gym-Hub resources server and ``responses_api_agents/webarena_agent``."""

from __future__ import annotations

from typing import Any, Literal

from openai.types.responses import FunctionToolParam, ResponseInputContentParam, ResponseInputImageParam
from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, field_validator, model_validator
from typing_extensions import Self

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseSeedSessionResponse,
    BaseVerifyResponse,
)
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputItem,
)
from nemo_gym.sandbox import SandboxConfig
from resources_servers.cuagym.egress import normalize_host
from resources_servers.cuagym.task_data import CuaGymTaskInfo


# Inert eval stub for rows: webarena_agent validates task rows as WebArenaTaskRow,
# whose eval.eval_types must be a known Classic WebArena evaluator. The cuagym
# server never reads it; reward comes from the row's inlined reward program.
CUAGYM_EVAL_STUB: dict[str, Any] = {
    "eval_types": ["string_match"],
    "reference_answers": None,
    "note": "unused — CUA-Gym reward code is authoritative",
}


class WebArenaResourcesServerConfig(BaseResourcesServerConfig):
    viewport_width: int = Field(default=1920, ge=320)
    viewport_height: int = Field(default=1080, ge=240)
    screenshot_format: Literal["PNG", "JPEG"] = "PNG"
    screenshot_jpeg_quality: int = Field(default=85, ge=1, le=100)
    post_action_screenshot_delay_seconds: float = Field(default=4.0, ge=0)
    max_browser_workers: int = Field(default=16, ge=1)
    initial_browser_workers: int | None = Field(default=None, ge=0)
    browser_actor_num_cpus: float = Field(default=1.0, gt=0)
    browser_actor_resources: dict[str, float] = Field(default_factory=dict)
    browser_startup_concurrency: int = Field(default=1, ge=1)
    browser_startup_stagger_seconds: float = Field(default=30.0, ge=0)
    browser_startup_timeout_seconds: float = Field(default=120.0, gt=0)
    browser_pool_wait_timeout_seconds: float = Field(default=300.0, gt=0)
    browser_operation_timeout_seconds: float = Field(default=180.0, gt=0)
    browser_evaluation_timeout_seconds: float = Field(default=300.0, gt=0)
    browser_session_max_seconds: float = Field(default=1800.0, gt=0)

    @model_validator(mode="after")
    def validate_worker_and_pool_config(self) -> Self:
        if self.num_workers not in (None, 1):
            raise ValueError("WebArena requires num_workers=1 because session state is process-local")
        if self.initial_browser_workers is None:
            self.initial_browser_workers = self.max_browser_workers
        if self.initial_browser_workers > self.max_browser_workers:
            raise ValueError("initial_browser_workers cannot exceed max_browser_workers")
        return self


class CuaGymResourcesServerConfig(WebArenaResourcesServerConfig):
    """Browser-pool config plus CUA-Gym-Hub wiring.

    ``hub_base_url`` is substituted into row-inlined setup and reward programs
    at episode time, so rotating an ephemeral hub IP is a one-line config change
    and never requires reconverting data.
    """

    sandbox_provider: str | dict[str, Any] | None = None
    episode_sandbox_image: str | None = None
    browser_sandbox_image: str | None = None
    browser_sandbox: SandboxConfig = Field(default_factory=lambda: SandboxConfig(ttl_s=3600))
    episode_sandbox: SandboxConfig = Field(default_factory=lambda: SandboxConfig(ttl_s=300))

    hub_base_url: str = "http://localhost"
    hub_base_port: int = Field(default=8000, ge=1)
    node_placement_strategy: Literal["spread_all", "spread_gen"] = Field(
        default="spread_all",
        description=(
            "spread_all distributes browser actors across every Ray node; "
            "spread_gen restricts them to runtime generation nodes"
        ),
    )
    # Defaults must stay strictly inside the inherited browser budgets
    # (browser_operation_timeout_seconds=180, browser_evaluation_timeout_seconds=300);
    # see normalize_hub_config.
    setup_timeout_seconds: float = Field(default=90.0, gt=0)
    reward_timeout_seconds: float = Field(default=120.0, gt=0)
    terminate_properly_reward: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Reward bonus added when the agent ends the trajectory with a valid "
            "terminate tool call. Trajectories without valid termination skip "
            "reward evaluation and receive zero, except that webarena_agent scores a "
            "turn truncated at max output tokens as -terminate_properly_reward."
        ),
    )
    egress_allowlist: bool = Field(
        default=True,
        description=(
            "Launch Chromium with a host-resolver rule that fails DNS for every host except the hub "
            "(hub_base_url and every $CUA_GYM_ENDPOINTS_YAML endpoint), loopback, the map site's public "
            "dependencies and egress_allow_extra_hosts (see egress.py). A navigate/tabs_create to a blocked "
            "host returns the browser's error as a recoverable tool message. false = open internet."
        ),
    )
    egress_allow_extra_hosts: list[str] = Field(
        default_factory=list,
        description="Extra hosts or patterns (e.g. '*.example.org', 'http://10.0.0.5:3000') for the egress allowlist.",
    )
    egress_exclude_endpoint_apps: list[str] = Field(
        default_factory=lambda: ["webarena_judge"],
        description=(
            "$CUA_GYM_ENDPOINTS_YAML entries that are not websites (reward-program services such as a judge "
            "proxy on the Ray head node) and stay out of the browser egress allowlist."
        ),
    )
    typing_backend: Literal["xkeymap", "pyautogui"] = Field(
        default="xkeymap",
        description=(
            "How the computer tool's `type` action sends text. xkeymap: keycode and Shift come from the same "
            "keymap binding (x11_typing.py; '<' is no longer typed as '>') and held modifiers are released "
            "first. pyautogui: plain pyautogui.write."
        ),
    )
    typing_unmapped_chars: Literal["insert_text", "remap", "drop"] = Field(
        default="insert_text",
        description=(
            "xkeymap only: characters with no binding in the Xvfb keymap (é, ™, —, curly quotes, CJK, emoji). "
            "insert_text: Playwright keyboard.insert_text into the focused element of the current page; the "
            "browser UI (omnibox) never gets these characters. remap: bind a spare keycode to the character's "
            "keysym (xdotool's technique; Chromium ignores re-bound keycodes after startup). drop: skip them "
            "silently as pyautogui does."
        ),
    )
    normalize_key_names: bool = Field(
        default=True,
        description=(
            "key_press: lower-case key names and map cmd/command/control -> ctrl, option -> alt, return -> enter, "
            "escape -> esc (key_names.py). pyautogui drops cmd/command/control/option on X11, so ['cmd', 't'] "
            "otherwise types a plain 't'. false = pass names through unchanged."
        ),
    )
    block_mock_internals: bool = Field(
        default=True,
        description=(
            "Block top-level navigations to the hub's state endpoints (/go, /state, /post), its data bundles "
            "(/assets/*.js), view-source: of hub pages and file: URLs (internals_guard.py); the apps' own "
            "requests are untouched. A blocked navigation returns a recoverable net::ERR_BLOCKED_BY_CLIENT tool "
            "message. false = no guard."
        ),
    )
    propagate_sid_to_new_tabs: bool = Field(
        default=True,
        description=(
            "Install a per-episode browser-context init script that gives every tab on a hub origin the "
            "episode sid (sessionStorage keys + ?sid= when missing; session_sid.py), so tabs the agent opens "
            "itself stay in the scored session. false = sid only on the start URL."
        ),
    )
    bring_to_front: Literal["page_change", "every_computer_call"] = Field(
        default="page_change",
        description=(
            "When the worker calls Playwright bring_to_front (CDP Page.bringToFront: activates the tab and gives "
            "the keyboard focus to its page content). page_change: only when the worker changes the active page "
            "(episode start, navigate, tabs_create, tabs_focus), so the address bar, the find bar or a new tab's "
            "omnibox keeps the keyboard focus into the next computer call; insert_text then goes to the tab in "
            "front (Shift-tap probe). every_computer_call: before every computer call and on tabs_focus."
        ),
    )

    @model_validator(mode="after")
    def normalize_hub_config(self) -> Self:
        self.hub_base_url = self.hub_base_url.rstrip("/")
        # Fail at config time, not at the first browser launch, on an entry that cannot be a host pattern.
        self.egress_allow_extra_hosts = [normalize_host(entry) for entry in self.egress_allow_extra_hosts]
        # Setup runs inside /seed_session and reward inside /verify, both of
        # which the base server bounds with its own browser budgets. If the
        # inner budget is not strictly smaller, the outer wait_for fires first
        # and the episode fails as a generic timeout instead of reporting the
        # program's own failure (and the browser lease is retired needlessly).
        if self.setup_timeout_seconds >= self.browser_operation_timeout_seconds:
            raise ValueError(
                "setup_timeout_seconds must be < browser_operation_timeout_seconds "
                f"({self.setup_timeout_seconds} >= {self.browser_operation_timeout_seconds})"
            )
        if self.reward_timeout_seconds >= self.browser_evaluation_timeout_seconds:
            raise ValueError(
                "reward_timeout_seconds must be < browser_evaluation_timeout_seconds "
                f"({self.reward_timeout_seconds} >= {self.browser_evaluation_timeout_seconds})"
            )
        return self


class WebArenaTaskRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    dataset: str = "webarena"
    dataset_version: str = "classic"
    dataset_hash: str = "6a6dae6809c84a08881ac37cadbfd4d50eac66e3578ebdb6ba8a308eebe1e0a3"  # pragma: allowlist secret
    sites: list[str]
    start_urls: list[str]
    intent: str
    eval: dict[str, Any]
    task_input_images: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_classic_evaluator_contract(self) -> Self:
        eval_types = self.eval.get("eval_types")
        if not isinstance(eval_types, list) or not eval_types:
            raise ValueError("task.eval.eval_types must be a non-empty list")
        unsupported = set(eval_types) - {"string_match", "url_match", "program_html"}
        if unsupported:
            raise ValueError(
                "Unsupported non-Classic WebArena evaluator(s): "
                + ", ".join(sorted(str(item) for item in unsupported))
            )
        return self


class WebArenaAgentRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    task_payload: WebArenaTaskRow

    @model_validator(mode="before")
    @classmethod
    def load_inline_task_from_verifier_metadata(cls, value: Any) -> Any:
        if not isinstance(value, dict) or value.get("task_payload") is not None:
            return value
        verifier_metadata = value.get("verifier_metadata")
        if isinstance(verifier_metadata, dict) and verifier_metadata.get("task") is not None:
            return {**value, "task_payload": verifier_metadata["task"]}
        return value


class WebArenaInputImageParam(ResponseInputImageParam, total=False):
    """Retain the task-image marker until browser screenshot compaction removes it."""

    _webarena_task_input_image: bool


class WebArenaEnvStateEasyInputMessage(NeMoGymEasyInputMessage):
    content: str | list[WebArenaInputImageParam | ResponseInputContentParam]
    is_env_state: Literal[True] = True
    is_browser_screenshot: bool = True
    step: int = 0
    tab_context: dict[str, Any] | None = None


class WebArenaResponseCreateParams(NeMoGymResponseCreateParamsNonStreaming):
    """Responses request that retains browser observations across the HTTP boundary."""

    input: str | list[SerializeAsAny[NeMoGymResponseInputItem]]

    @field_validator("input", mode="before")
    @classmethod
    def parse_browser_observations(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        return [
            WebArenaEnvStateEasyInputMessage.model_validate(item)
            if isinstance(item, dict) and item.get("is_env_state") is True
            else item
            for item in value
        ]


class WebArenaSeedSessionRequest(BaseModel):
    request_id: str
    task: WebArenaTaskRow


class WebArenaSeedSessionResponse(BaseSeedSessionResponse):
    env_id: str
    obs: list[WebArenaEnvStateEasyInputMessage]
    tools: list[FunctionToolParam]


class WebArenaStepRequest(BaseModel):
    env_id: str
    action_request_id: str
    action: list[NeMoGymResponseFunctionToolCall]


class WebArenaStepResponse(BaseModel):
    obs: list[NeMoGymFunctionCallOutput | NeMoGymEasyInputMessage | WebArenaEnvStateEasyInputMessage]
    reward: float = 0.0
    done: bool = False
    termination_status: str | None = None
    answer: str | None = None
    evaluator_details: dict[str, Any] = Field(default_factory=dict)
    # Set when the tool raised while executing; the browser state is then undefined.
    tool_error: str | None = None


class WebArenaFinalizeRequest(BaseModel):
    env_id: str
    finalize_request_id: str


class WebArenaFinalizeResponse(BaseModel):
    env_id: str
    finalize_request_id: str
    reward: float
    evaluator_details: dict[str, Any] = Field(default_factory=dict)
    termination_status: str | None = None
    answer: str | None = None


class WebArenaCloseRequest(BaseModel):
    env_id: str
    close_request_id: str


class WebArenaCloseResponse(BaseModel):
    success: bool
    message: str = ""


class WebArenaNeMoGymResponse(NeMoGymResponse):
    env_id: str
    group_id: str
    contains_transitions: Literal[False] = False
    seed_obs: list[WebArenaEnvStateEasyInputMessage]
    output: list[NeMoGymResponseInputItem]


class WebArenaAgentVerifyRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    verify_request_id: str
    response: WebArenaNeMoGymResponse


class WebArenaAgentVerifyResponse(WebArenaAgentVerifyRequest, BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    # With context management, run() strips raw image bytes from the echoed
    # response after verification; the trainer reads media from token capture.
    evaluator_details: dict[str, Any] = Field(default_factory=dict)
    termination_status: str | None = None
    answer: str | None = None


def task_info_from_row(task: WebArenaTaskRow) -> CuaGymTaskInfo:
    extra = getattr(task, "cuagym", None)
    if extra is None:
        extra = (task.model_extra or {}).get("cuagym")
    if extra is None:
        raise ValueError(f"task {task.task_id} has no `cuagym` field")
    if isinstance(extra, CuaGymTaskInfo):
        return extra
    return CuaGymTaskInfo.model_validate(extra)
