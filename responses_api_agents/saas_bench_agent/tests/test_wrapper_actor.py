# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real actor loop and parser with a bounded SDK double, never a model."""

import ast
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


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
        ChatOpenAI=object,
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
@pytest.mark.parametrize("runtime_fault", [False, True])
async def test_action_entries_not_repeated_state_bound_the_actor(native, tmp_path, monkeypatch, runtime_fault):
    class Playwright:
        async def __aenter__(self):
            return SimpleNamespace(chromium=SimpleNamespace(executable_path="chrome"))

        async def __aexit__(self, *args):
            pass

    class Agent:
        def __init__(self, **kwargs):
            self.history = SimpleNamespace(history=[], final_result=lambda: "")
            self.stopped = False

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
    monkeypatch.setattr(native, "_start_chrome", lambda *a: (None, None))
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
    result = await native.run_task({"task_id": "fixture"}, "policy", "prompt", str(tmp_path), max_steps=10)
    if runtime_fault:
        assert result["status"] == "error" and result["failure_origin"] == "evaluation"
        assert result["termination"] == "runtime_error"
        return
    assert result["status"] == "incomplete" and result["termination"] == "action_budget"
    assert result["action_count"] == 10 and len(result["trajectory"]) == 5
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

    def launch(executable, port, initial_url="about:blank"):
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
