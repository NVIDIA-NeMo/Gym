# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect hooks that tie each model request to its episode and hand finished samples to the worker.

Runs in the worker process only. One sample of an Inspect task is one Gym episode, and every epoch of that sample
belongs to the same episode. The hooks:

- remember, when a sample starts, which episode it belongs to (a ``ContextVar``, so concurrent samples in one
  process stay apart);
- write the episode into the ``x-session-id`` header of every model request the sample makes, the model under
  test and judges alike, and refuse a request to a provider Gym does not route;
- collect each finished sample and report the episode once all its epochs have ended.
"""

from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from .precheck import is_routed_model
from .task_loading import sample_key


# The header Gym's harnesses send to name the episode a model request belongs to.
SESSION_HEADER = "x-session-id"
# Sent when a model request is made outside any sample; the environment server refuses it.
NO_EPISODE = "none"
# Marks a request the eval's code made with the OpenAI SDK itself, not through an Inspect model: Inspect records no
# model call for it, so the environment server keeps its own record.
DIRECT_CALL_HEADER = "x-ng-inspect-direct-call"

_CURRENT_EPISODE: ContextVar[str | None] = ContextVar("gym_inspect_episode", default=None)


@dataclass
class Episode:
    """One Gym episode in a worker: a sample and the epochs of it that have started and ended."""

    key: str
    sample_id: int | str
    epochs: int
    started: dict[int, str] = field(default_factory=dict)
    ended: dict[int, Any] = field(default_factory=dict)


@dataclass
class HookState:
    """What the hooks share with the worker loop."""

    # Episodes that still have an epoch to start, by sample id, oldest first. Two repeats of one sample are
    # interchangeable, so an epoch that starts goes to the oldest episode still waiting for it.
    waiting: dict[str, deque[Episode]] = field(default_factory=lambda: defaultdict(deque))
    by_uuid: dict[str, Episode] = field(default_factory=dict)
    on_episode_end: Callable[[Episode], None] | None = None
    on_unrouted_call: Callable[[str, str | None], None] | None = None
    header: dict[str, Any] | None = None
    model_calls: int = 0


STATE = HookState()


def expect(episode: Episode) -> None:
    """Register an episode before its sample is handed to Inspect."""
    STATE.waiting[sample_key(episode.sample_id)].append(episode)


def forget(episode: Episode) -> None:
    """Drop an episode whose sample never ran (its eval call failed before the sample started)."""
    queue = STATE.waiting.get(sample_key(episode.sample_id))
    if queue and episode in queue:
        queue.remove(episode)
    for uuid in episode.started.values():
        STATE.by_uuid.pop(uuid, None)


def model_event_summary(sample: Any) -> list[dict[str, Any]]:
    """Each model call of a finished sample: its model, any error, HTTP statuses and stop reason."""
    calls = []
    for event in sample.events or []:
        if event.event != "model":
            continue
        output = event.output
        calls.append(
            {
                "model": event.model,
                "role": event.role,
                "error": event.error,
                "retries": event.retries,
                # Answered from the sample's own response cache: no request was sent, so it has no request id.
                "cached": getattr(event, "cache", None) == "read",
                "request_ids": [request.id for request in event.request_ids or []],
                "statuses": [request.status for request in event.request_ids or []],
                "stop_reason": output.stop_reason if output is not None and output.choices else None,
            }
        )
    return calls


def _episode_headers(headers: Any) -> dict[str, Any] | None:
    """``headers`` plus the running sample's episode, for a request that names none; ``None`` to leave it as is."""
    given = dict(headers) if isinstance(headers, Mapping) else {}
    episode = _CURRENT_EPISODE.get()
    if episode is None or any(str(name).lower() == SESSION_HEADER for name in given):
        return None
    return {**given, SESSION_HEADER: episode, DIRECT_CALL_HEADER: "1"}


def name_direct_calls() -> None:
    """Make every OpenAI SDK client name the running sample's episode on a request that names none.

    A request made through an Inspect model gets its header from ``on_before_model_generate``. One the eval's code
    makes with the SDK itself passes no hook, and so does a request Inspect's own client adds, such as its
    capability probe. Both run in the sample's task, so the episode is known here.
    """
    import openai

    def named(options: Any) -> Any:
        headers = _episode_headers(options.headers)
        if headers is None:
            return options
        options = options.model_copy()
        options.headers = headers
        return options

    prepare_async = openai.AsyncOpenAI._prepare_options
    prepare_sync = openai.OpenAI._prepare_options

    async def prepare_options_async(self: Any, options: Any) -> Any:
        return named(await prepare_async(self, options))

    def prepare_options_sync(self: Any, options: Any) -> Any:
        return named(prepare_sync(self, options))

    openai.AsyncOpenAI._prepare_options = prepare_options_async
    openai.OpenAI._prepare_options = prepare_options_sync


def install() -> None:
    """Register the hooks with Inspect. Call once per worker, before the first eval."""
    from inspect_ai.hooks import Hooks, hooks

    @hooks(name="nemo_gym", description="Ties Inspect model calls and samples to NeMo Gym episodes")
    class GymHooks(Hooks):
        async def on_task_start(self, data: Any) -> None:
            # The log header metrics are recomputed from later; with Inspect's sample log off it is not on disk.
            STATE.header = {
                "version": 2,
                "status": "success",
                "eval": data.spec.model_dump(mode="json"),
                "plan": data.plan.model_dump(mode="json"),
            }

        async def on_sample_start(self, data: Any) -> None:
            key = sample_key(data.summary.id)
            epoch = int(data.summary.epoch)
            queue = STATE.waiting.get(key) or deque()
            episode = next((item for item in queue if epoch not in item.started), None)
            if episode is None:
                _CURRENT_EPISODE.set(None)
                return
            episode.started[epoch] = data.sample_id
            if len(episode.started) >= episode.epochs:
                queue.remove(episode)
            STATE.by_uuid[data.sample_id] = episode
            _CURRENT_EPISODE.set(episode.key)

        async def on_before_model_generate(self, data: Any) -> None:
            episode = _CURRENT_EPISODE.get()
            STATE.model_calls += 1
            # Writing to the request config from this hook is not documented; the worker tests it at start.
            data.config.extra_headers = {**(data.config.extra_headers or {}), SESSION_HEADER: episode or NO_EPISODE}
            if not is_routed_model(data.model_name):
                if STATE.on_unrouted_call is not None:
                    STATE.on_unrouted_call(data.model_name, episode)
                raise RuntimeError(f"Model {data.model_name!r} is not routed through NeMo Gym's Model Server")

        async def on_sample_end(self, data: Any) -> None:
            episode = STATE.by_uuid.pop(data.sample_id, None)
            if episode is None:
                return
            episode.ended[int(data.sample.epoch)] = data.sample
            if len(episode.ended) >= episode.epochs and STATE.on_episode_end is not None:
                STATE.on_episode_end(episode)
