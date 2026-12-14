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
"""Unit tests for nemo_gym.mcp_auto_exposure — MCP auto-exposure of resources-server tool routes.

Self-contained: synthetic SimpleResourcesServer subclasses with a handful of routes exercise the
engine through the real /mcp endpoint via TestClient. No external server dependencies.
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from typing import Annotated, Any, Optional
from unittest.mock import MagicMock

import pytest
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Security
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.routing import Mount


pytest.importorskip("mcp")

from nemo_gym.base_resources_server import (  # noqa: E402
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedSessionResponse,
    SimpleResourcesServer,
    normalize_tool_name,
)
from nemo_gym.mcp_auto_exposure import (  # noqa: E402
    TOKEN_HEADER,
    bind_route,
    install_auto_exposure,
    maybe_auto_expose,
)
from nemo_gym.server_utils import SESSION_ID_KEY, ServerClient, SimpleServer  # noqa: E402


RPC_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


class EchoBody(BaseModel):
    value: str


class OtherBody(BaseModel):
    other: str


class PublicView(BaseModel):
    shown: str


class Store(SimpleResourcesServer):
    """A typed tool, a dict-body tool, and a raw-body PlainTextResponse catch-all dispatcher."""

    session_state: dict[str, list] = {}

    async def verify(self, body):
        pass

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/append")
        async def append(body: EchoBody, request: Request):
            """Append a value to this session's list and return it."""
            sid = request.session[SESSION_ID_KEY]
            self.session_state.setdefault(sid, []).append(body.value)
            return {"values": self.session_state[sid]}

        @app.post("/raw_step")
        async def raw_step(body: dict, request: Request):
            _ = request.session[SESSION_ID_KEY]
            return {"echo": body}

        @app.post("/{tool_name}")
        async def dispatch(tool_name: str, request: Request) -> PlainTextResponse:
            args = await request.json()
            return PlainTextResponse(json.dumps({"tool": tool_name, "args": args}))

        return app

    def mcp_tools(self, harvested, catchall):
        return harvested + [catchall.tool("lookup", {"type": "object", "additionalProperties": True})]


class Shapes(SimpleResourcesServer):
    """One route per handler shape that direct dispatch must reproduce (or map to the right error)."""

    async def verify(self, body):
        pass

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/typed_dict_body")
        async def typed_dict_body(body: dict[str, Any]):
            return {"echo": body}

        @app.post("/model_and_raw")
        async def model_and_raw(body: EchoBody, request: Request):
            raw = await request.json()
            return {"model": body.value, "raw": raw}

        @app.post("/sync_tool")
        def sync_tool(body: EchoBody):
            return {"upper": body.value.upper()}

        @app.post("/filtered", response_model=PublicView)
        async def filtered(body: EchoBody):
            return {"shown": body.value, "secret": "leak"}  # pragma: allowlist secret

        @app.post("/explode")
        async def explode():
            raise RuntimeError("kaboom")

        @app.post("/teapot")
        async def teapot():
            raise HTTPException(status_code=418, detail="short and stout")

        @app.post("/bad_status")
        async def bad_status() -> PlainTextResponse:
            return PlainTextResponse("nope", status_code=400)

        @app.post("/plain_ok")
        async def plain_ok() -> PlainTextResponse:
            return PlainTextResponse("plain hello")

        return app


def _server(cls=Store, name="store", expose=True) -> SimpleResourcesServer:
    cfg = BaseResourcesServerConfig(host="", port=0, entrypoint="", name=name, expose_tools_over_mcp=expose)
    return cls(config=cfg, server_client=MagicMock(spec=ServerClient))


def _seed(client: TestClient) -> str:
    """POST /seed_session, return the MCP session token."""
    resp = client.post("/seed_session", json={})
    return resp.json()["mcp"]["headers"][TOKEN_HEADER]


def _rpc(client: TestClient, method: str, params: dict | None = None, token: str | None = None, rid: int = 1) -> dict:
    headers = dict(RPC_HEADERS)
    if token:
        headers[TOKEN_HEADER] = token
    body = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", headers=headers, json=body).json()


def _handshake(client: TestClient) -> None:
    _rpc(
        client,
        "initialize",
        {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
    )
    client.post("/mcp", headers=RPC_HEADERS, json={"jsonrpc": "2.0", "method": "notifications/initialized"})


def _list(client: TestClient, token: str | None = None) -> list[dict]:
    return _rpc(client, "tools/list", {}, token=token, rid=2)["result"]["tools"]


def _call(client: TestClient, name: str, args: dict, token: str | None = None) -> dict:
    return _rpc(client, "tools/call", {"name": name, "arguments": args}, token=token, rid=3)["result"]


@contextmanager
def _mcp(server_cls=Store, name="store"):
    """Install auto-exposure, start the app, seed a session, and hand back (client, token)."""
    server = _server(server_cls, name)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        token = _seed(client)
        _handshake(client)
        yield client, token


def _payload(result: dict) -> Any:
    assert result.get("isError") is not True, result
    return json.loads(result["content"][0]["text"])


# ==================================================================================================
# The flag gate + mounting
# ==================================================================================================


def test_flag_off_does_not_mount_mcp():
    server = _server(expose=False)
    app = server.setup_webserver()
    assert maybe_auto_expose(server, app) is None
    assert "/mcp" not in {getattr(r, "path", None) for r in app.routes}


def test_flag_on_mounts_mcp_and_harvests_tools():
    server = _server()
    app = server.setup_webserver()
    tools = maybe_auto_expose(server, app)
    assert tools is not None
    assert "/mcp" in {getattr(r, "path", None) for r in app.routes}
    # typed + dict + inventory tools; the catch-all itself is not a tool
    assert {"append", "raw_step", "lookup"} <= set(tools)
    assert "{tool_name}" not in " ".join(tools)


def test_refuses_server_that_already_mounts_mcp():
    server = _server()
    app = server.setup_webserver()

    async def existing_mcp(scope, receive, send):  # a hand-rolled /mcp mount
        pass

    app.router.routes.append(Mount("/mcp", app=existing_mcp))
    with pytest.raises(ValueError, match="already serves /mcp"):
        install_auto_exposure(server, app)


def test_server_utils_imports_mcp_auto_exposure_lazily():
    # Agents and models import server_utils; the MCP SDK must not come along for the ride.
    code = (
        "import sys\n"
        "import nemo_gym.server_utils\n"
        "assert 'nemo_gym.mcp_auto_exposure' not in sys.modules, 'mcp_auto_exposure imported eagerly'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_run_webserver_guards_maybe_auto_expose_behind_flag():
    """run_webserver spins up ray + config, so assert on its AST: both the lazy import and the
    maybe_auto_expose call must sit inside the expose_tools_over_mcp guard."""
    module_tree = ast.parse(inspect.getsource(sys.modules[SimpleServer.__module__]))
    tree = next(
        node
        for cls in ast.walk(module_tree)
        if isinstance(cls, ast.ClassDef) and cls.name == "SimpleServer"
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run_webserver"
    )
    call_guards: list[list[str]] = []
    import_guards: list[list[str]] = []

    def visit(node: ast.AST, guards: list[str]) -> None:
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if fn_name == "maybe_auto_expose":
                call_guards.append(list(guards))
        if isinstance(node, ast.ImportFrom) and node.module == "nemo_gym.mcp_auto_exposure":
            import_guards.append(list(guards))
        for child in ast.iter_child_nodes(node):
            child_guards = guards
            if isinstance(node, ast.If) and child in node.body:
                child_guards = guards + [ast.unparse(node.test)]
            visit(child, child_guards)

    visit(tree, [])
    assert call_guards, "run_webserver no longer calls maybe_auto_expose"
    assert import_guards, "run_webserver no longer imports mcp_auto_exposure lazily"
    for guards in call_guards + import_guards:
        assert any("expose_tools_over_mcp" in g for g in guards), guards


# ==================================================================================================
# tools/list + tools/call over the real /mcp endpoint
# ==================================================================================================


def test_tools_list_advertises_typed_schema():
    with _mcp() as (client, token):
        tools = {t["name"]: t for t in _list(client, token)}
        assert sorted(tools["append"]["inputSchema"]["properties"]) == ["value"]
        assert tools["append"]["description"].startswith("Append a value")


def test_direct_dispatch_runs_handler_and_shares_session_with_plain_http_route():
    with _mcp() as (client, token):
        # Plain HTTP route (cookie) then MCP (token) — same seeded session id, so state accumulates.
        client.post("/append", json={"value": "a"})
        result = _call(client, "append", {"value": "b"}, token=token)
        assert result.get("isError") is not True
        assert json.loads(result["content"][0]["text"])["values"] == ["a", "b"]


def test_dict_body_tool_dispatches_direct():
    with _mcp() as (client, token):
        result = _call(client, "raw_step", {"anything": [1, 2]}, token=token)
        assert json.loads(result["content"][0]["text"])["echo"] == {"anything": [1, 2]}


def test_raw_body_catchall_dispatches_and_unwraps_plaintext():
    with _mcp() as (client, token):
        result = _call(client, "lookup", {"q": "iron"}, token=token)
        payload = json.loads(result["content"][0]["text"])
        assert payload == {"tool": "lookup", "args": {"q": "iron"}}


def test_error_mapping():
    with _mcp() as (client, token):
        r = _call(client, "nope", {}, token=token)
        assert r["isError"] is True and "Unknown tool" in r["content"][0]["text"]
        r = _call(client, "append", {"value": "x"}, token=None)
        assert r["isError"] is True and TOKEN_HEADER in r["content"][0]["text"]
        r = _call(client, "append", {"value": "x"}, token="garbage")
        assert r["isError"] is True and "Invalid" in r["content"][0]["text"]
        # malformed args -> the handler's own 422
        r = _call(client, "append", {"wrong": "field"}, token=token)
        assert r["isError"] is True and "422" in r["content"][0]["text"]


# ==================================================================================================
# Direct-dispatch parity: each handler shape returns what the plain HTTP route would have
# ==================================================================================================


def test_optional_body_model_is_refused_at_install():
    # Optional[Model] = None has no proven-equivalent direct dispatch, so exposure refuses by name.
    class OptionalBody(Store):
        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/opt_body")
            async def opt_body(body: Optional[EchoBody] = None):
                return {"got": None if body is None else body.value}

            return app

    server = _server(OptionalBody)
    with pytest.raises(ValueError, match="opt_body"):
        install_auto_exposure(server, server.setup_webserver())


def test_optional_body_model_bind_route_refuses_with_reason():
    async def opt_body(body: Optional[EchoBody] = None):
        pass

    bound = bind_route(_stub_route(opt_body))
    assert bound.binding is None
    assert any("union/optional body param" in r for r in bound.reasons), bound.reasons


def test_parameterized_dict_body_dispatches():
    with _mcp(Shapes, "shapes") as (client, token):
        payload = _payload(_call(client, "typed_dict_body", {"k": [1, 2]}, token=token))
        assert payload == {"echo": {"k": [1, 2]}}


def test_body_model_handler_can_also_read_request_json():
    # The fabricated Request must carry the same bytes the body model was validated from.
    with _mcp(Shapes, "shapes") as (client, token):
        payload = _payload(_call(client, "model_and_raw", {"value": "x"}, token=token))
        assert payload == {"model": "x", "raw": {"value": "x"}}


def test_sync_def_handler_dispatches_correctly():
    with _mcp(Shapes, "shapes") as (client, token):
        payload = _payload(_call(client, "sync_tool", {"value": "ab"}, token=token))
        assert payload == {"upper": "AB"}


def test_defaulted_query_param_is_refused_at_install():
    class Defaulted(Store):
        def setup_webserver(self):
            app = super().setup_webserver()

            @app.post("/with_default")
            async def with_default(body: EchoBody, limit: int = 3):
                return {"value": body.value, "limit": limit}

            return app

    server = _server(Defaulted)
    app = server.setup_webserver()
    with pytest.raises(ValueError, match="with_default"):
        install_auto_exposure(server, app)


def test_response_model_filters_extra_fields():
    with _mcp(Shapes, "shapes") as (client, token):
        payload = _payload(_call(client, "filtered", {"value": "v"}, token=token))
        assert payload == {"shown": "v"}


def test_unexpected_handler_exception_maps_to_is_error():
    with _mcp(Shapes, "shapes") as (client, token):
        r = _call(client, "explode", {}, token=token)
        assert r["isError"] is True
        text = r["content"][0]["text"]
        assert "HTTP 500" in text and "kaboom" in text


def test_http_exception_keeps_status_and_detail():
    with _mcp(Shapes, "shapes") as (client, token):
        r = _call(client, "teapot", {}, token=token)
        assert r["isError"] is True
        text = r["content"][0]["text"]
        assert "HTTP 418" in text and "short and stout" in text


def test_non_2xx_response_maps_to_is_error():
    with _mcp(Shapes, "shapes") as (client, token):
        r = _call(client, "bad_status", {}, token=token)
        assert r["isError"] is True
        text = r["content"][0]["text"]
        assert "HTTP 400" in text and "nope" in text


def test_non_json_2xx_response_passes_through_as_text():
    with _mcp(Shapes, "shapes") as (client, token):
        r = _call(client, "plain_ok", {}, token=token)
        assert r.get("isError") is not True
        assert r["content"][0]["text"] == "plain hello"


def test_sequential_calls_keep_sessions_isolated_and_ordered():
    server = _server()
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        token_a = _seed(client)
        client.cookies.clear()  # a fresh seed mints a distinct session id
        token_b = _seed(client)
        _handshake(client)
        for v in ("a1", "a2"):
            _call(client, "append", {"value": v}, token=token_a)
        _call(client, "append", {"value": "b1"}, token=token_b)
        ra = _payload(_call(client, "append", {"value": "a3"}, token=token_a))
        rb = _payload(_call(client, "append", {"value": "b2"}, token=token_b))
        assert ra["values"] == ["a1", "a2", "a3"]
        assert rb["values"] == ["b1", "b2"]


# ==================================================================================================
# Session tokens: tokenless callers, garbage tokens
# ==================================================================================================


def test_tokenless_and_garbage_token_list_all_tools():
    with _mcp() as (client, _token):
        full = {t["name"] for t in _list(client, token=None)}
        assert {"append", "raw_step", "lookup"} <= full
        # tools/list treats the token as optional, so a bad one degrades to tokenless, not an error
        assert {t["name"] for t in _list(client, token="garbage")} == full


# ==================================================================================================
# Per-session tool restriction: mcp_allowed_tools_for_session(seed_body)
# ==================================================================================================


class SessionScoped(Store):
    def mcp_allowed_tools_for_session(self, seed_body: dict) -> Optional[list[str]]:
        return seed_body.get("allowed_tools")


def test_session_hook_returning_none_mints_unrestricted_token():
    with _mcp(SessionScoped) as (client, token):  # _seed posts {} -> hook returns None
        assert {"append", "raw_step", "lookup"} <= {t["name"] for t in _list(client, token)}
        payload = _payload(_call(client, "raw_step", {"k": 1}, token=token))
        assert payload == {"echo": {"k": 1}}


def test_session_hook_restricts_that_sessions_token():
    server = _server(SessionScoped)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        resp = client.post("/seed_session", json={"allowed_tools": ["append"]})
        token = resp.json()["mcp"]["headers"][TOKEN_HEADER]
        _handshake(client)
        assert {t["name"] for t in _list(client, token)} == {"append"}
        blocked = _call(client, "raw_step", {}, token=token)
        assert blocked["isError"] is True and "not allowed" in blocked["content"][0]["text"]
        assert _payload(_call(client, "append", {"value": "x"}, token=token))["values"] == ["x"]


def _typed_seed_body(task_data: dict) -> dict:
    return {
        "resources_session_id": "resources-session-1",
        "episode_id": {"rollout_id": "rollout-1"},
        "task_id": {"taskset": "store", "task_id": "task-1"},
        "task_data": task_data,
    }


def test_environment_server_seed_returns_mcp_access_in_resources_tools():
    # SessionScoped keeps the default seed_session, so this is a stateless server that opts into MCP. The Environment
    # Server validates the seed reply as ResourcesSeedSessionResponse, which forbids any extra key such as "mcp".
    server = _server(SessionScoped)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        resp = client.post("/seed_session", json=_typed_seed_body({"allowed_tools": ["append"]}))
        assert resp.status_code == 200, resp.text
        seed = ResourcesSeedSessionResponse.model_validate(resp.json())
        assert seed.resources_session_id == "resources-session-1"
        assert seed.resources_tools.server_name == "store"
        token = seed.resources_tools.headers[TOKEN_HEADER]
        _handshake(client)
        # The session hook read the task's fields, so the token is narrowed to the tool the task allows.
        assert {t["name"] for t in _list(client, token)} == {"append"}
        assert _payload(_call(client, "append", {"value": "x"}, token=token))["values"] == ["x"]


def test_session_hook_error_fails_seed_request_not_silent_unrestricted():
    class BrokenHook(Store):
        def mcp_allowed_tools_for_session(self, seed_body: dict) -> Optional[list[str]]:
            raise RuntimeError("hook boom")

    server = _server(BrokenHook)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/seed_session", json={})
        assert resp.status_code >= 500
        assert TOKEN_HEADER not in resp.text


# ==================================================================================================
# Refusal: shapes/servers direct dispatch cannot reproduce raise loudly at startup
# ==================================================================================================


def test_refuses_custom_middleware():
    server = _server()
    app = server.setup_webserver()

    @app.middleware("http")
    async def audit(request, call_next):
        return await call_next(request)

    with pytest.raises(ValueError, match="non-Gym middleware"):
        install_auto_exposure(server, app)


def test_refuses_dependency_injection_handler():
    server = _server()
    app = server.setup_webserver()

    def gate() -> bool:
        return True

    @app.post("/gated")
    async def gated(ok: bool = Depends(gate)):
        return {"ok": ok}

    with pytest.raises(ValueError, match="cannot be dispatched directly"):
        install_auto_exposure(server, app)


def _deny() -> None:
    raise HTTPException(status_code=403, detail="denied")


class GuardedRoute(SimpleResourcesServer):
    """A tool route that FastAPI guards with a dependency declared on the route, beside a tool with none."""

    async def verify(self, body):
        pass

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/append")
        async def append(body: EchoBody):
            return {"value": body.value}

        @app.post("/guarded", dependencies=[Depends(_deny)])
        async def guarded(body: EchoBody):
            return {"value": body.value}

        return app


def test_refuses_a_tool_route_with_route_dependencies():
    # Direct dispatch calls the handler alone, so serving this tool would let an MCP call past its guard.
    server = _server(GuardedRoute, "guarded")
    with pytest.raises(ValueError, match=r"tool 'guarded' .*dependencies \['_deny'\]"):
        install_auto_exposure(server, server.setup_webserver())


def test_excluded_route_with_route_dependencies_is_not_a_tool_and_stays_guarded():
    class ExcludesGuarded(GuardedRoute):
        def mcp_tools(self, harvested, catchall):
            return [t for t in harvested if t.name != "guarded"]

    with _mcp(ExcludesGuarded, "guarded") as (client, token):
        assert {t["name"] for t in _list(client, token)} == {"append"}
        r = _call(client, "guarded", {"value": "x"}, token=token)
        assert r["isError"] is True and "Unknown tool" in r["content"][0]["text"]
        assert client.post("/guarded", json={"value": "x"}).status_code == 403


def test_refuses_a_catchall_tool_whose_route_has_dependencies():
    class GuardedDispatcher(SimpleResourcesServer):
        async def verify(self, body):
            pass

        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/{tool_name}", dependencies=[Depends(_deny)])
            async def dispatch(tool_name: str, request: Request):
                return {"tool": tool_name}

            return app

        def mcp_tools(self, harvested, catchall):
            return harvested + [catchall.tool("lookup")]

    server = _server(GuardedDispatcher, "guarded")
    with pytest.raises(ValueError, match=r"catch-all route '/\{tool_name\}' .*dependencies \['_deny'\]"):
        install_auto_exposure(server, server.setup_webserver())


def _current_user() -> EchoBody:
    raise HTTPException(status_code=401, detail="not signed in")


def test_refuses_a_tool_whose_model_parameter_is_filled_by_a_dependency():
    # Bound as the body model, the parameter would take the caller's arguments as the user the dependency establishes.
    class SignedIn(SimpleResourcesServer):
        async def verify(self, body):
            pass

        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/whoami")
            async def whoami(user: EchoBody = Depends(_current_user)):
                return {"user": user.value}

            return app

    server = _server(SignedIn, "signed_in")
    with pytest.raises(ValueError, match=r"tool 'whoami' .*dependency on parameter 'user' would not run"):
        install_auto_exposure(server, server.setup_webserver())


def test_dispatcher_ignoring_catchall_soft_warns_instead_of_raising(caplog):
    class NoInventoryDispatcher(SimpleResourcesServer):
        async def verify(self, body):
            pass

        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/{tool_name}")
            async def dispatch(tool_name: str, request: Request):
                return {}

            return app

    server = _server(NoInventoryDispatcher, "dispatcher")  # default mcp_tools ignores the catch-all
    with caplog.at_level(logging.WARNING):
        tools = install_auto_exposure(server, server.setup_webserver())
    assert tools == {}
    assert "catch-all" in caplog.text


def test_refuses_reserved_tool_name():
    class ReservedInventory(Store):
        def mcp_tools(self, harvested, catchall):
            return harvested + [catchall.tool("verify")]

    server = _server(ReservedInventory)
    with pytest.raises(ValueError, match="reserved"):
        install_auto_exposure(server, server.setup_webserver())


class Excluding(SimpleResourcesServer):
    async def verify(self, body):
        pass

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.post("/append")
        async def append(body: EchoBody):
            return {"value": body.value}

        @app.post("/end_session")
        async def end_session(body: EchoBody):
            return {"ended": body.value}

        return app

    def mcp_tools(self, harvested, catchall):
        return [t for t in harvested if t.name != "end_session"]


def test_excluded_route_is_not_a_tool_but_plain_http_still_works():
    with _mcp(Excluding, "excl") as (client, token):
        assert {t["name"] for t in _list(client, token)} == {"append"}
        r = _call(client, "end_session", {"value": "x"}, token=token)
        assert r["isError"] is True and "Unknown tool" in r["content"][0]["text"]
        resp = client.post("/end_session", json={"value": "x"})
        assert resp.status_code == 200 and resp.json() == {"ended": "x"}


def test_excluded_route_with_depends_param_does_not_refuse():
    # A route dropped by mcp_tools() is never required to be dispatchable, so its Depends param
    # (which direct dispatch cannot reproduce) does not refuse exposure of the surviving tools.
    class ExcludedDepends(Excluding):
        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/gated")
            async def gated(ok: bool = Depends(lambda: True)):
                return {"ok": ok}

            return app

        def mcp_tools(self, harvested, catchall):
            return [t for t in harvested if t.name not in ("end_session", "gated")]

    server = _server(ExcludedDepends, "excl")
    tools = install_auto_exposure(server, server.setup_webserver())
    assert set(tools) == {"append"}


def test_undispatchable_route_keeps_typed_schema_in_harvested_list():
    # The body model survives a failed bind, so an mcp_tools() override inspecting the harvested
    # list sees the real schema even for a tool it must drop.
    harvested_schemas: dict[str, dict] = {}

    class DroppedTyped(Excluding):
        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/gated")
            async def gated(body: EchoBody, ok: bool = Depends(lambda: True)):
                return {"ok": ok}

            return app

        def mcp_tools(self, harvested, catchall):
            harvested_schemas.update({t.name: t.tool.model_dump(by_alias=True)["inputSchema"] for t in harvested})
            return [t for t in harvested if t.name not in ("end_session", "gated")]

    server = _server(DroppedTyped, "excl")
    tools = install_auto_exposure(server, server.setup_webserver())
    assert set(tools) == {"append"}
    assert sorted(harvested_schemas["gated"]["properties"]) == ["value"]


def test_refuses_duplicate_tool_name():
    class DuplicateInventory(Store):
        def mcp_tools(self, harvested, catchall):
            return harvested + [catchall.tool("append")]

    server = _server(DuplicateInventory)
    with pytest.raises(ValueError, match="Duplicate MCP tool name"):
        install_auto_exposure(server, server.setup_webserver())


def test_refuses_nested_tool_route():
    class NestedRoute(SimpleResourcesServer):
        async def verify(self, body):
            pass

        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            @app.post("/a/b")
            async def nested(body: EchoBody):
                return {}

            return app

    server = _server(NestedRoute, "nested")
    with pytest.raises(ValueError, match="does not match"):
        install_auto_exposure(server, server.setup_webserver())


def test_missing_seed_session_raises_a_clear_error():
    server = _server()
    app = server.setup_webserver()
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != "/seed_session"]
    with pytest.raises(ValueError, match="seed_session"):
        install_auto_exposure(server, app)


# ==================================================================================================
# The detector: bind_route classification of accepted and refused shapes
# ==================================================================================================


def _stub_route(endpoint, path="/t", response_model=None):
    """bind_route only reads endpoint/path/response_model/dependencies, so a stub covers shapes FastAPI
    itself would reject at registration."""
    return SimpleNamespace(endpoint=endpoint, path=path, response_model=response_model, dependencies=[])


def test_bind_route_refusal_reasons():
    async def var_args(*args):
        pass

    async def two_models(a: EchoBody, b: OtherBody):
        pass

    async def ambiguous_union(body: EchoBody | str):
        pass

    async def di_default(ok: bool = Depends(lambda: True)):
        pass

    async def header_default(token: str = Header()):
        pass

    async def bare_required(x: int):
        pass

    cases = {
        "*args/**kwargs": var_args,
        "multiple body models": two_models,
        "union/optional body param": ambiguous_union,
        "dependency on parameter 'ok'": di_default,
        "DI marker default": header_default,
        "unsupported required param": bare_required,
    }
    for expected, endpoint in cases.items():
        bound = bind_route(_stub_route(endpoint))
        assert bound.binding is None, expected
        assert any(expected in reason for reason in bound.reasons), (expected, bound.reasons)


@pytest.mark.parametrize("declared_on", ["route", "router", "include_router", "app"])
def test_bind_route_refuses_dependencies_declared_outside_the_handler(declared_on: str) -> None:
    # FastAPI adds a router's and the app's dependencies to each route, so the route's list holds every level.
    def guard_on(level: str) -> list:
        return [Depends(_deny)] if declared_on == level else []

    app = FastAPI(dependencies=guard_on("app"))
    router = APIRouter(dependencies=guard_on("router"))

    @router.post("/guarded", dependencies=guard_on("route"))
    async def guarded(body: EchoBody):
        return {"value": body.value}

    app.include_router(router, dependencies=guard_on("include_router"))
    route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/guarded")

    bound = bind_route(route)

    assert bound.binding is None
    assert any("dependencies ['_deny']" in reason for reason in bound.reasons), bound.reasons
    assert bound.body_model is EchoBody  # the advertised schema stays typed for an override that drops the tool
    assert TestClient(app).post("/guarded", json={"value": "x"}).status_code == 403  # the guard, over plain HTTP


async def _model_default(user: EchoBody = Depends(_current_user)):
    return {"user": user.value}


async def _model_annotated(user: Annotated[EchoBody, Depends(_current_user)]):
    return {"user": user.value}


async def _request_default(request: Request = Depends(_deny)):
    return {}


async def _request_annotated(request: Annotated[Request, Depends(_deny)]):
    return {}


async def _dict_default(body: dict = Depends(_deny)):
    return {}


async def _security_default(request: Request = Security(_deny)):
    return {}


@pytest.mark.parametrize(
    ("handler", "parameter", "status"),
    [
        (_model_default, "user", 401),
        (_model_annotated, "user", 401),
        (_request_default, "request", 403),
        (_request_annotated, "request", 403),
        (_dict_default, "body", 403),
        (_security_default, "request", 403),
    ],
)
def test_bind_route_refuses_a_dependency_on_a_parameter_whatever_its_annotation(handler, parameter, status) -> None:
    app = FastAPI()
    app.post("/tool")(handler)
    route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/tool")

    bound = bind_route(route)

    assert bound.binding is None
    assert bound.reasons == [
        f"dependency on parameter {parameter!r} would not run "
        "(call it from the handler, or leave the tool out of mcp_tools())"
    ]
    assert bound.body_model is None  # what the dependency returns is not what a caller sends
    assert TestClient(app).post("/tool", json={"value": "x"}).status_code == status  # the dependency, over plain HTTP


def test_bind_route_keeps_annotated_parameters_without_dependencies():
    async def handler(
        request: Annotated[Request, "request metadata"], body: Annotated[EchoBody, "body metadata"]
    ) -> Annotated[PublicView, "return metadata"]:
        return PublicView(shown=body.value)

    bound = bind_route(_stub_route(handler))

    assert bound.reasons == []
    assert bound.binding is not None
    assert bound.binding.request_params == ("request",)
    assert bound.binding.body_param == "body"
    assert bound.body_model is EchoBody
    assert bound.binding.return_model is PublicView


def test_bind_route_names_a_dependency_that_is_a_callable_object():
    class RequireRole:
        def __call__(self) -> None:
            raise HTTPException(status_code=403, detail="denied")

    app = FastAPI()

    @app.post("/guarded", dependencies=[Depends(RequireRole())])
    async def guarded():
        return {}

    route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/guarded")
    assert any("dependencies ['RequireRole']" in reason for reason in bind_route(route).reasons)


def test_bind_route_refuses_defaulted_query_param():
    async def handler(body: EchoBody, limit: int = 5):
        pass

    bound = bind_route(_stub_route(handler))
    assert bound.binding is None
    assert any("defaulted query param" in r for r in bound.reasons), bound.reasons


def test_silently_wrong_shapes_are_classified_not_degraded():
    """The shapes that would dispatch wrongly if misclassified: response_model is recorded for
    filtering, and a sync (def) handler is recorded as is_coroutine=False."""
    server = _server(Shapes, "shapes")
    app = server.setup_webserver()
    routes = {r.path: r for r in app.routes if isinstance(r, APIRoute)}

    filt = bind_route(routes["/filtered"]).binding
    assert filt is not None and filt.return_model is PublicView

    sync = bind_route(routes["/sync_tool"]).binding
    assert sync is not None and sync.is_coroutine is False


# ==================================================================================================
# The detector's annotation resolution (regression: factory-set __signature__ must win)
# ==================================================================================================


def test_bind_route_honors_factory_signature_over_annotations():
    app = FastAPI()

    async def handler(body: Any, request: Request):  # __annotations__ say Any
        return {}

    # A factory rewrites __signature__ with the REAL body model (the newton_bench pattern).
    handler.__signature__ = inspect.Signature(
        [
            inspect.Parameter("body", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=EchoBody),
            inspect.Parameter("request", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Request),
        ]
    )
    app.post("/factory")(handler)
    route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/factory")
    bound = bind_route(route)
    assert bound.binding is not None, bound.reasons
    assert bound.binding.body_model is EchoBody


# ==================================================================================================
# Verify-time tool-name normalization (scoring-only, gated on expose_tools_over_mcp)
# ==================================================================================================


def _verify_body(names: list[str]) -> dict:
    return {
        "responses_create_params": {"input": [{"role": "user", "content": "x"}]},
        "response": {
            "id": "resp_x",
            "created_at": 0.0,
            "model": "m",
            "object": "response",
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {"type": "function_call", "name": n, "arguments": "{}", "call_id": f"c{i}"}
                for i, n in enumerate(names)
            ],
        },
    }


def test_verify_normalizes_mcp_namespaced_tool_names():
    """MCP-driven rollouts record tool calls as mcp__<server>__<tool>; verify must see bare names,
    but the echoed response must keep what the model emitted (transport provenance preserved)."""
    seen: dict[str, list] = {}

    class Recorder(Store):
        async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
            seen["names"] = [o.name for o in body.response.output if o.type == "function_call"]
            return BaseVerifyResponse(**body.model_dump(), reward=1.0)

    server = _server(Recorder, name="store")  # _server defaults expose_tools_over_mcp = True in the config
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        emitted = ["mcp__store__append", "raw_step", "mcp__other__tool"]
        resp = client.post("/verify", json=_verify_body(emitted))
        assert resp.status_code == 200, resp.text
        echoed = [o["name"] for o in resp.json()["response"]["output"] if o["type"] == "function_call"]
    # verify SAW: this server's prefix stripped, bare names untouched, other servers' prefixes left alone
    assert seen["names"] == ["append", "raw_step", "mcp__other__tool"]
    assert echoed == emitted


def test_litmus_pattern_reregistered_verify_is_still_normalized():
    """Servers that strip and re-register /verify (litmus_agent pattern) get the install-time wrap
    on their own handler: it sees bare names, and the response restores the emitted ones."""
    seen: dict[str, list] = {}

    class LitmusStore(Store):
        def mcp_tools(self, harvested, catchall):  # the catch-all is dropped below, so expose only typed routes
            return harvested

        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()

            async def verify_and_cleanup(body: BaseVerifyRequest) -> BaseVerifyResponse:
                seen["names"] = [o.name for o in body.response.output if o.type == "function_call"]
                return BaseVerifyResponse(**body.model_dump(), reward=1.0)

            # The catch-all is dropped too: it would shadow the re-appended /verify (litmus has none).
            app.router.routes[:] = [
                r for r in app.router.routes if getattr(r, "path", None) not in ("/verify", "/{tool_name}")
            ]
            app.post("/verify")(verify_and_cleanup)
            return app

    server = _server(LitmusStore, name="store")
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        emitted = ["mcp__store__append", "raw_step", "mcp__other__tool"]
        resp = client.post("/verify", json=_verify_body(emitted))
        assert resp.status_code == 200, resp.text
        echoed = [o["name"] for o in resp.json()["response"]["output"] if o["type"] == "function_call"]
    assert seen["names"] == ["append", "raw_step", "mcp__other__tool"]
    assert echoed == emitted


def test_flag_on_server_without_verify_route_refuses_at_install():
    server = _server()
    app = server.setup_webserver()
    app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != "/verify"]
    with pytest.raises(ValueError, match="/verify route"):
        install_auto_exposure(server, app)


def test_verify_does_not_normalize_when_mcp_exposure_off():
    """Flag off (the default for every existing benchmark): verify is byte-identical, no rewrite."""
    seen: dict[str, list] = {}

    class Plain(Store):
        async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
            seen["names"] = [o.name for o in body.response.output if o.type == "function_call"]
            return BaseVerifyResponse(**body.model_dump(), reward=1.0)

    server = _server(Plain, name="store", expose=False)
    app = server.setup_webserver()
    with TestClient(app) as client:
        emitted = ["mcp__store__append", "raw_step"]
        resp = client.post("/verify", json=_verify_body(emitted))
        assert resp.status_code == 200, resp.text
    assert seen["names"] == emitted


def test_normalize_tool_name_without_server_name_strips_first_namespace():
    assert normalize_tool_name("mcp__store__append") == "append"
    # only the first separator is the namespace boundary; the tool's own underscores survive
    assert normalize_tool_name("mcp__store__ns__tool") == "ns__tool"
    # no tool part after the prefix -> not a namespaced name, unchanged
    assert normalize_tool_name("mcp__dangling") == "mcp__dangling"
    assert normalize_tool_name("plain") == "plain"
    # with a server name, only that server's prefix is stripped
    assert normalize_tool_name("mcp__store__append", "store") == "append"
    assert normalize_tool_name("mcp__other__append", "store") == "mcp__other__append"


@pytest.mark.parametrize("payload", [{"answer": 42}, [1, 2], "hello", 7, None])
def test_result_content_and_structured_content(payload):
    class Results(Store):
        def setup_webserver(self):
            app = super().setup_webserver()

            @app.post("/result")
            async def result():
                return payload

            return app

    with _mcp(Results) as (client, token):
        result = _call(client, "result", {}, token)
        assert result.get("isError") is not True
        text = result["content"][0]["text"]
        assert (text if isinstance(payload, str) else json.loads(text)) == payload
        assert result.get("structuredContent") == (payload if isinstance(payload, dict) else None)


@pytest.mark.parametrize("payload", [{"answer": 42}, {"answer": "wrong"}, "not an object"])
def test_output_schema_validation_is_preserved(payload):
    class OutputSchema(Store):
        def setup_webserver(self):
            app = super().setup_webserver()

            @app.post("/result")
            async def result():
                return payload

            return app

        def mcp_tools(self, harvested, catchall):
            tools = super().mcp_tools(harvested, catchall)
            for tool in tools:
                if tool.name == "result":
                    data = tool.tool.model_dump(by_alias=True)
                    data["outputSchema"] = {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                    }
                    tool.tool = type(tool.tool).model_validate(data)
            return tools

    with _mcp(OutputSchema) as (client, token):
        result = _call(client, "result", {}, token)
        if payload == {"answer": 42}:
            assert result.get("isError") is not True
            assert result["structuredContent"] == payload
        else:
            assert result["isError"] is True
            assert "Output validation error:" in result["content"][0]["text"]


def test_omitted_arguments_and_pydantic_coercion():
    class Coercing(Store):
        def setup_webserver(self):
            app = super().setup_webserver()

            @app.post("/coerce")
            async def coerce(body: CountBody):
                return {"count": body.count}

            return app

    with _mcp(Coercing) as (client, token):
        result = _rpc(client, "tools/call", {"name": "raw_step"}, token)["result"]
        assert result["structuredContent"] == {"echo": {}}
        # Gym delegates input validation/coercion to Pydantic, not SDK JSON Schema validation.
        result = _call(client, "coerce", {"count": "42"}, token)
        assert result["structuredContent"] == {"count": 42}


class CountBody(BaseModel):
    count: int


def test_concurrent_calls_use_each_requests_signed_session():
    with _mcp(SessionScoped) as (client, _):
        tokens = [
            client.post("/seed_session", json={"allowed_tools": names}).json()["mcp"]["headers"][TOKEN_HEADER]
            for names in (["append"], ["raw_step"])
        ]

        def run(index):
            token = tokens[index % 2]
            expected = "append" if index % 2 == 0 else "raw_step"
            assert [tool["name"] for tool in _list(client, token)] == [expected]
            allowed = _call(client, expected, {"value": str(index)}, token)
            assert allowed.get("isError") is not True
            denied = _call(client, "raw_step" if expected == "append" else "append", {}, token)
            assert denied["isError"] is True
            assert "not allowed" in denied["content"][0]["text"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(12)))


def test_original_lifespan_state_and_shutdown_are_preserved():
    events = []
    server = _server()
    app = server.setup_webserver()

    @asynccontextmanager
    async def lifespan(app):
        events.append("start")
        try:
            yield {"marker": "original lifespan"}
        finally:
            events.append("stop")

    app.router.lifespan_context = lifespan
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        assert client.app_state["marker"] == "original lifespan"
        assert events == ["start"]
        token = _seed(client)
        _handshake(client)
        assert _call(client, "raw_step", {}, token)["structuredContent"] == {"echo": {}}
    assert events == ["start", "stop"]


async def test_sdk_client_discovers_and_calls_over_streamable_http():
    from importlib.metadata import version

    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    # Exercise each SDK's real HTTP transport against the ASGI app without a network listener.
    # MCP 2 uses httpx2; MCP 1 uses httpx. These clients are test-only.
    if version("mcp").startswith("2."):
        import httpx2 as http_client_module
    else:
        import httpx as http_client_module

    server = _server(SessionScoped)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    async with app.router.lifespan_context(app):
        async with http_client_module.AsyncClient(
            transport=http_client_module.ASGITransport(app=app), base_url="http://testserver"
        ) as http_client:
            seeded = await http_client.post("/seed_session", json={"allowed_tools": ["append"]})
            http_client.headers[TOKEN_HEADER] = seeded.json()["mcp"]["headers"][TOKEN_HEADER]
            async with streamable_http_client("http://testserver/mcp", http_client=http_client) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    assert [tool.name for tool in listed.tools] == ["append"]
                    result = (await session.call_tool("append", {"value": "sdk"})).model_dump(by_alias=True)
                    assert result["structuredContent"] == {"values": ["sdk"]}
                    assert result["isError"] is False
                    denied = (await session.call_tool("raw_step", {})).model_dump(by_alias=True)
                    assert denied["isError"] is True
                    assert "not allowed" in denied["content"][0]["text"]
