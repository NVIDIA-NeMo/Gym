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
"""Exercise the real actor loop and parser with a bounded SDK double, never a model."""

import ast
import importlib
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.mark.asyncio
@pytest.mark.parametrize("after_turn", [False, True])
async def test_swallowed_browser_failure_never_becomes_completed(native, tmp_path, monkeypatch, after_turn):
    class Playwright:
        async def __aenter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path="chrome"))

        async def __aexit__(self, *args):
            pass

    async def observation():
        raise OSError("browser state unavailable")

    browser = SimpleNamespace(start=AsyncMock(), get_browser_state_summary=observation)
    calls = [{"request_id": "served"}] if after_turn else []
    llm = SimpleNamespace(call_records=calls, request_ids=[], telemetry_retry_records=[], context_budget_events=[])

    class Agent:
        def __init__(self, **kwargs):
            assert kwargs["enable_signal_handler"] is False
            steps = [SimpleNamespace(model_output=None, result=[], state=None)] if after_turn else []
            self.history = SimpleNamespace(history=steps, final_result=lambda: "")

        async def run(self, **kwargs):
            try:
                await browser.get_browser_state_summary()
            except OSError:
                pass
            return self.history

    monkeypatch.setattr(native, "async_playwright", Playwright)
    monkeypatch.setattr(native, "_start_chrome", lambda *args, **kwargs: (None, None))
    cleanup = AsyncMock()
    monkeypatch.setattr(native, "_kill", cleanup)
    monkeypatch.setattr(native, "Browser", lambda **kwargs: browser)
    monkeypatch.setattr(native, "Tools", lambda **kwargs: object())
    monkeypatch.setattr(native, "Agent", Agent)
    monkeypatch.setattr(native, "_build_llm", lambda *args: llm)
    delivery = importlib.import_module("saas_bench.tool_result_delivery")
    monkeypatch.setattr(delivery, "install", lambda *args: None)
    result = await native.run_task({"task_id": "fixture"}, "policy", "prompt", str(tmp_path))
    assert result["status"] == "error" and result["failure_origin"] == "evaluation"
    assert result["termination"] == "browser_error"
    cleanup.assert_awaited_once()


@pytest.mark.parametrize("retry", [False, True])
def test_initial_navigation_and_parser_retry_keep_exact_model_call_binding(native, retry):
    first, second = {"request_id": "first"}, {"request_id": "second"}
    initial = SimpleNamespace(metadata=SimpleNamespace(step_number=0), model_output=None, result=[], state=None)
    outputs = [SimpleNamespace(_saas_llm_call=record) for record in (first, second)]
    history = SimpleNamespace(
        history=[initial] + [SimpleNamespace(model_output=output, result=[], state=None) for output in outputs]
    )
    rows = native._extract_trajectory(
        history,
        request_ids=["first", "second"],
        llm_calls=[first, {"request_id": "discarded"}, second] if retry else [first, second],
    )
    assert "llm_call" not in rows[0] and "request_id" not in rows[0]
    assert [row["request_id"] for row in rows[1:]] == ["first", "second"]
    assert [row["llm_call"] for row in rows[1:]] == [first, second]


@pytest.fixture
def native(monkeypatch):
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    monkeypatch.setenv("LLM_BASE_URL", "http://policy.invalid/v1")
    monkeypatch.setenv("LLM_API_KEY", "fixture-only")
    monkeypatch.setenv("SAAS_SAVE_SCREENSHOTS", "0")
    monkeypatch.setenv("SAAS_WRAPPER_ACTOR_PROFILE", "teammate")
    monkeypatch.setenv("SAAS_WRAPPER_PURPOSE", "evaluation")
    # Browser-Use lives in the isolated worker, outside the Gym server environment.
    path = RELEASE / "saas_bench/wrapper/native_agent.py"
    tree = ast.parse(path.read_text())
    sdk_patches = {
        "_patch_local_origin_guard",
        "_patch_page_readiness_timeout",
        "_patch_xterm_fill",
        "_patch_xterm_send_keys",
    }
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("browser_use", "playwright"))
        )
        and not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in sdk_patches
        )
    ]
    module = ModuleType("saas_bench.wrapper.native_agent")
    module.__file__ = str(path)
    module.__dict__.update(
        Agent=object,
        Browser=object,
        ChatOpenAI=type("SDKChatOpenAI", (), {}),
        ActionResult=SimpleNamespace,
        ChatInvokeCompletion=SimpleNamespace,
        Tools=object,
        async_playwright=None,
    )
    wrapper = importlib.import_module("saas_bench.wrapper")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(wrapper, "native_agent", module, raising=False)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


@pytest.mark.asyncio
async def test_structured_completion_keeps_the_served_call(native, monkeypatch):
    class Output(BaseModel):
        action: list

    completion = Output(action=[])

    async def invoke(*args, **kwargs):
        return SimpleNamespace(completion=completion)

    monkeypatch.setattr(native.ChatOpenAI, "ainvoke", invoke, raising=False)
    llm = native._CleanOutputChatOpenAI.__new__(native._CleanOutputChatOpenAI)
    llm._structured_output_context = native.ContextVar("fixture", default=None)
    llm.call_records = [{"request_id": "served"}]
    llm.request_ids = []
    llm._last_response_request_id = "served"
    result = await llm._invoke_once([], output_format=Output)
    assert result.completion._saas_llm_call is llm.call_records[0]


@pytest.mark.asyncio
async def test_cancellation_reaps_the_detached_browser(native, tmp_path, monkeypatch):
    class Playwright:
        async def __aenter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path="chrome"))

        async def __aexit__(self, *args):
            pass

    class Agent:
        def __init__(self, **kwargs):
            assert kwargs["enable_signal_handler"] is False
            self.history = SimpleNamespace(history=[])

        async def run(self, **kwargs):
            raise SystemExit("Episode cancelled")

    browser = SimpleNamespace(close=AsyncMock(), start=AsyncMock(), get_browser_state_summary=AsyncMock())
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    monkeypatch.setattr(native, "async_playwright", Playwright)
    monkeypatch.setattr(native, "_start_chrome", lambda *args, **kwargs: (process, None))
    monkeypatch.setattr(native, "Browser", lambda **kwargs: browser)
    monkeypatch.setattr(native, "Tools", lambda **kwargs: object())
    monkeypatch.setattr(native, "Agent", Agent)
    monkeypatch.setattr(native, "_build_llm", lambda *args: SimpleNamespace())
    delivery = importlib.import_module("saas_bench.tool_result_delivery")
    monkeypatch.setattr(delivery, "install", lambda *args: None)
    try:
        with pytest.raises(SystemExit, match="Episode cancelled"):
            await native.run_task({"task_id": "fixture"}, "policy", "prompt", str(tmp_path))
        assert process.wait(timeout=5) != 0
        browser.close.assert_awaited_once()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("training_profile", [None, "legacy", "experimental"])
@pytest.mark.parametrize("runtime_fault", [False, True])
@pytest.mark.parametrize("time_budget", [False, True])
async def test_action_entries_not_repeated_state_bound_the_actor(
    native, tmp_path, monkeypatch, runtime_fault, time_budget, training_profile
):
    class Playwright:
        async def __aenter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path="chrome"))

        async def __aexit__(self, *args):
            pass

    class Agent:
        def __init__(self, **kwargs):
            self.history = SimpleNamespace(history=[], final_result=lambda: "")
            self.stopped = False
            self.settings = SimpleNamespace(
                message_compaction=SimpleNamespace(enabled=kwargs.get("message_compaction", False)),
                max_history_items=kwargs.get("max_history_items"),
                use_judge=kwargs.get("use_judge", False),
                llm_timeout=kwargs.get("llm_timeout"),
                step_timeout=kwargs.get("step_timeout"),
            )

        def stop(self):
            self.stopped = True

        async def run(self, max_steps, on_step_end):
            for _ in range(max_steps):
                self.history.history.append(
                    SimpleNamespace(
                        model_output=SimpleNamespace(action=[{"click": {"index": 1}}, {"click": {"index": 1}}])
                    )
                )
                await on_step_end(self)
                if runtime_fault:
                    raise OSError("synthetic artifact failure after a previous invalid model response")
                if self.stopped:
                    break
            return self.history

    monkeypatch.setattr(native, "async_playwright", Playwright)
    monkeypatch.setattr(native, "_start_chrome", lambda *a, **k: (None, None))
    monkeypatch.setattr(native, "_kill", AsyncMock())
    monkeypatch.setattr(native, "Browser", lambda **k: object())
    monkeypatch.setattr(native, "Tools", lambda **k: object())
    monkeypatch.setattr(native, "Agent", Agent)
    monkeypatch.setattr(
        native,
        "_build_llm",
        lambda *a: SimpleNamespace(
            call_records=[],
            request_ids=[],
            telemetry_retry_records=[],
            context_budget_events=[],
            _last_call_failure={"origin": "model", "termination": "invalid_output"} if runtime_fault else None,
            _last_call_exception=ValueError("previous model error") if runtime_fault else None,
        ),
    )
    monkeypatch.setattr(
        native, "_extract_trajectory", lambda history, **k: [{"step": i + 1} for i in range(len(history.history))]
    )
    delivery = importlib.import_module("saas_bench.tool_result_delivery")
    monkeypatch.setattr(delivery, "install", lambda *a: None)
    monkeypatch.setenv("SAAS_CHECKPOINT_EVERY", "0")
    actor_timeout = None
    if training_profile is not None:
        from types import MethodType

        from omegaconf import OmegaConf

        from nemo_gym.client import ServerClient
        from responses_api_agents.saas_bench_agent.tests.test_v11 import configuration
        from responses_api_agents.saas_bench_agent.v11_app import SaasV11Agent

        monkeypatch.setattr(native.os, "environ", dict(native.os.environ))
        config = configuration(
            tmp_path,
            purpose="grpo",
            token_profile=training_profile,
            training_capture_root=str(tmp_path / "capture"),
        )
        preset = OmegaConf.load(RELEASE.parent / "configs/saas_v11_grpo.yaml")
        assert config.agent_timeout == preset.saas_bench_agent.responses_api_agents.saas_bench_agent.agent_timeout
        actor_timeout = config.agent_timeout
        worker_config = SaasV11Agent(config=config, server_client=MagicMock(spec=ServerClient))._worker_config(
            config.model_dump()
        )
        llm = SimpleNamespace(
            ainvoke=MethodType(native._CleanOutputChatOpenAI.ainvoke, object()),
            _structured_output_context=native.ContextVar("training-test", default=None),
            call_records=[],
            request_ids=[],
            telemetry_retry_records=[],
            context_budget_events=[],
            _last_call_failure={"origin": "model", "termination": "invalid_output"} if runtime_fault else None,
            _last_call_exception=ValueError("previous model error") if runtime_fault else None,
            default_headers={},
        )
        monkeypatch.setattr(native, "_build_llm", lambda *a: llm)
        runtime = importlib.import_module("saas_bench.wrapper.training_runtime")
        runtime.install(
            {
                "version": "wrapper-grpo-2",
                "temperature": 1.0,
                "top_p": 1.0,
                "context_tokens": config.context_tokens,
                "output_tokens": config.output_tokens,
                "model_call_timeout_s": worker_config["model_call_timeout_ms"] / 1000,
            },
            tmp_path,
        )
        assert native.os.environ["SAAS_AGENT_STEP_TIMEOUT"] == "1920.0"
    result = await native.run_task(
        {"task_id": "fixture"},
        "policy",
        "prompt",
        str(tmp_path),
        max_steps=10,
        actor_timeout=0 if time_budget else actor_timeout,
    )
    if runtime_fault:
        assert result["status"] == "error" and result["failure_origin"] == "evaluation"
        assert result["termination"] == "runtime_error"
        return
    assert result["status"] == "incomplete" and result["termination"] == (
        "time_budget" if time_budget else "action_budget"
    )
    assert result["action_count"] == (2 if time_budget else 10) and len(result["trajectory"]) == (
        1 if time_budget else 5
    )
    assert result["failure_origin"] == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose,expected", [("evaluation", 2), ("grpo", 1)])
async def test_parser_refetch_is_eval_only(native, monkeypatch, purpose, expected):
    class Output(BaseModel):
        action: list

    class LLM:
        def __init__(self):
            self.calls = 0
            self._last_call_failure = None

        async def _invoke_once(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                self._last_call_failure = {"origin": "model", "termination": "invalid_output"}
                raise ValueError("synthetic parse failure")
            return SimpleNamespace(completion='{"action":[]}', usage=None, stop_reason="stop")

    monkeypatch.setenv("SAAS_WRAPPER_PURPOSE", purpose)
    llm = LLM()
    if purpose == "grpo":
        with pytest.raises(ValueError, match="synthetic parse"):
            await native._CleanOutputChatOpenAI.ainvoke(llm, [], output_format=Output)
    else:
        result = await native._CleanOutputChatOpenAI.ainvoke(llm, [], output_format=Output)
        assert result.completion.action == []
    assert llm.calls == expected


def test_training_uses_resolved_browser_when_optional_override_is_unset(native, tmp_path, monkeypatch):
    monkeypatch.setattr(native.os, "environ", dict(native.os.environ))
    seen = []

    def launch(executable, port, initial_url="about:blank", **kwargs):
        seen.append(executable)
        return "started", port

    monkeypatch.setattr(native, "_start_chrome", launch)
    runtime = importlib.import_module("saas_bench.wrapper.training_runtime")
    runtime.install(
        dict(
            version="wrapper-grpo-2",
            temperature=1,
            top_p=1,
            context_tokens=65536,
            output_tokens=4096,
            model_call_timeout_s=30,
            browser_executable=None,
        ),
        tmp_path,
    )
    assert native._start_chrome("/resolved/chromium", 1234) == ("started", 1234)
    assert seen == ["/resolved/chromium"]


@pytest.mark.asyncio
async def test_cancellation_during_browser_startup_reaps_detached_process(native, tmp_path, monkeypatch):
    import asyncio
    import sys

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    processes = []

    class Playwright:
        async def __aenter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path="chrome"))

        async def __aexit__(self, *args):
            pass

    def launch(*args, cancel_event, **kwargs):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        processes.append(process)
        loop.call_soon_threadsafe(started.set)
        assert cancel_event.wait(5), "Actor failed to cancel in-flight startup"
        return process, None

    monkeypatch.setattr(native, "async_playwright", Playwright)
    monkeypatch.setattr(native, "_start_chrome", launch)
    task = asyncio.create_task(native.run_task({"task_id": "fixture"}, "policy", "prompt", str(tmp_path)))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(processes) == 1 and processes[0].wait(timeout=5) != 0
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
