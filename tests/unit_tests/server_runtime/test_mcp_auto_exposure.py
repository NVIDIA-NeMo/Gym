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
"""Unit tests for nemo_gym.server_runtime.mcp_auto_exposure — MCP auto-exposure of resources-server tool routes.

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
from typing import Annotated, Any, Optional, get_type_hints
from unittest.mock import MagicMock, patch

import pytest
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Security
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from omegaconf import DictConfig
from pydantic import BaseModel, BeforeValidator
from starlette.routing import Mount


pytest.importorskip("mcp")

from nemo_gym.client.server_client import SESSION_ID_KEY, ServerClient  # noqa: E402
from nemo_gym.server_runtime.attempt_sandbox import ResourcesPrepareSandboxRequest  # noqa: E402
from nemo_gym.server_runtime.base_resources_server import (  # noqa: E402
    BaseResourcesServerConfig,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedSessionResponse,
    SimpleResourcesServer,
    mcp_session_token_serializer,
    normalize_tool_name,
)
from nemo_gym.server_runtime.base_server import SimpleServer, run_session_secret  # noqa: E402
from nemo_gym.server_runtime.mcp_auto_exposure import (  # noqa: E402
    TOKEN_HEADER,
    bind_route,
    install_auto_exposure,
    maybe_auto_expose,
    to_call_tool_result,
)
from nemo_gym.server_runtime.request_handling.disconnect import ClientDisconnectCancellationMiddleware  # noqa: E402
from nemo_gym.server_runtime.request_handling.exception_handling import ExceptionHandlingMiddleware  # noqa: E402
from nemo_gym.server_runtime.request_handling.session_id import SessionIDMiddleware  # noqa: E402
from nemo_gym.server_runtime.tool_access import MCPStreamableHTTPConnection, MCPToolAccess  # noqa: E402


RPC_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


class EchoBody(BaseModel):
    value: str


class CustomRequest(Request):
    pass


def _reject_empty_echo(value: dict) -> dict:
    if not value.get("value"):
        raise ValueError("value must not be empty")
    return value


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


def _server(cls=Store, name="store", expose=True, **options: Any) -> SimpleResourcesServer:
    cfg = BaseResourcesServerConfig(host="", port=0, entrypoint="", name=name, expose_tools_over_mcp=expose, **options)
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


def _handshake(client: TestClient) -> dict:
    """Initialize the MCP session, and return the initialize reply."""
    initialized = _rpc(
        client,
        "initialize",
        {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
    )
    client.post("/mcp", headers=RPC_HEADERS, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return initialized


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


def test_base_server_imports_mcp_auto_exposure_lazily():
    # Agents and models import the base server module; the MCP SDK must not come along for the ride.
    code = (
        "import sys\n"
        "import nemo_gym.server_runtime.base_server\n"
        "assert 'nemo_gym.server_runtime.mcp_auto_exposure' not in sys.modules, 'mcp_auto_exposure imported eagerly'\n"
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
        if isinstance(node, ast.ImportFrom) and node.module == "nemo_gym.server_runtime.mcp_auto_exposure":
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


def test_tool_output_images_become_image_content_after_the_text():
    result = to_call_tool_result(
        {
            "ok": True,
            "tool_output_images": [
                {
                    "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
                    "label": "Image 2",
                },
                {"image_url": "data:image/jpeg;base64,/9j/4AAQ"},
            ],
        }
    )

    # OpenCode replaces the content with structured content when it is present, which would drop the images.
    assert result.model_dump(by_alias=True)["structuredContent"] is None
    assert [content.model_dump(by_alias=True, exclude_none=True) for content in result.content] == [
        {"type": "text", "text": '{"ok":true}'},
        {"type": "text", "text": "Image 2"},
        {
            "type": "image",
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
            "mimeType": "image/png",
        },
        {"type": "image", "data": "/9j/4AAQ", "mimeType": "image/jpeg"},
    ]


def test_tool_output_images_keep_the_structured_content_that_an_output_schema_requires():
    payload = {
        "ok": True,
        "tool_output_images": [
            {
                "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
            }
        ],
    }

    result = to_call_tool_result(payload, output_schema={"type": "object"})

    assert result.model_dump(by_alias=True)["structuredContent"] == {"ok": True}
    assert [content.type for content in result.content] == ["text", "image"]


def test_a_result_without_images_keeps_its_structured_content():
    assert to_call_tool_result({"ok": True}).model_dump(by_alias=True)["structuredContent"] == {"ok": True}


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


_SECRET = "a secret, not the server's name"


def _company_server(cls=SessionScoped, mcp_server_name: str = "company", **options: Any) -> SimpleResourcesServer:
    """A server whose endpoint presents itself as an ordinary one (mcp_server_name, mcp_bearer_token), and signs its
    tokens with a secret, as a server that hands out bearer tokens must."""
    cfg = BaseResourcesServerConfig(
        host="",
        port=0,
        entrypoint="",
        name="store",
        expose_tools_over_mcp=True,
        mcp_server_name=mcp_server_name,
        mcp_bearer_token=True,
        **options,
    )

    class Signed(cls):
        def get_session_secret(self) -> str:
            return _SECRET

    return Signed(config=cfg, server_client=MagicMock(spec=ServerClient))


def test_bearer_token_and_advertised_name_present_an_ordinary_endpoint():
    """The seed hands out a bearer token under the advertised name, and initialize introduces the endpoint under
    it; tools/list needs the token and shows only the session's grant; a tool outside the grant is answered as an
    unknown one; the errors name no framework."""
    server = _company_server()
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        mcp = client.post("/seed_session", json={"allowed_tools": ["append"]}).json()["mcp"]
        assert mcp["server_name"] == "company" and list(mcp["headers"]) == ["Authorization"]
        scheme, _, token = mcp["headers"]["Authorization"].partition(" ")
        assert scheme == "Bearer"
        # Not the server's own name (store), which would name an internal service to code in the sandbox.
        assert _handshake(client)["result"]["serverInfo"]["name"] == "company"
        bearer = {**RPC_HEADERS, "Authorization": f"Bearer {token}"}

        def rpc(method: str, params: dict, headers: dict) -> dict:
            body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
            return client.post("/mcp", headers=headers, json=body).json()

        assert "error" in rpc("tools/list", {}, RPC_HEADERS)  # no token: nothing is listed
        assert "error" in rpc("tools/list", {}, {**RPC_HEADERS, TOKEN_HEADER: token})  # nor in Gym's header
        assert [t["name"] for t in rpc("tools/list", {}, bearer)["result"]["tools"]] == ["append"]
        for name in ("raw_step", "nope"):  # outside the grant, or nowhere: the same answer
            result = rpc("tools/call", {"name": name, "arguments": {}}, bearer)["result"]
            assert result["isError"] is True
            assert result["content"][0]["text"] == f"Unknown tool: {name!r}. Available tools: ['append']"
        appended = rpc("tools/call", {"name": "append", "arguments": {"value": "x"}}, bearer)["result"]
        assert _payload(appended) == {"values": ["x"]}
        for headers, error in [
            (RPC_HEADERS, "Missing session token (Authorization header)."),
            ({**RPC_HEADERS, "Authorization": "Bearer forged"}, "Invalid session token."),
            ({**RPC_HEADERS, "Authorization": f"Basic {token}"}, "Missing session token (Authorization header)."),
        ]:
            refused = rpc("tools/call", {"name": "append", "arguments": {"value": "y"}}, headers)["result"]
            assert refused["isError"] is True and refused["content"][0]["text"] == error
    shapes = _company_server(Shapes)  # a tool's HTTP error names the tool, not the route it is served at
    app = shapes.setup_webserver()
    maybe_auto_expose(shapes, app)
    with TestClient(app) as client:
        grant = client.post("/seed_session", json={}).json()["mcp"]["headers"]["Authorization"]
        _handshake(client)
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "teapot", "arguments": {}}}
        text = client.post("/mcp", headers={**RPC_HEADERS, "Authorization": grant}, json=body).json()["result"]
        assert text["content"][0]["text"].startswith("HTTP 418 from teapot: ") and "short and stout" in str(text)


@pytest.mark.parametrize(
    "options",
    [
        {"mcp_server_name": "company"},
        {"mcp_bearer_token": True},
        {"mcp_server_name": "company", "mcp_bearer_token": True},
        {"mcp_token_max_age_seconds": 3600},
    ],
)
def test_the_endpoints_options_need_the_endpoint(options: dict):
    from pydantic import ValidationError

    base = {"host": "", "port": 0, "entrypoint": "", "name": "r"}
    with pytest.raises(ValidationError, match="expose_tools_over_mcp: true"):
        BaseResourcesServerConfig(**base, **options)
    assert BaseResourcesServerConfig(**base, **options, expose_tools_over_mcp=True).expose_tools_over_mcp


@pytest.mark.parametrize(
    ("name", "refusal"),
    [
        # MCP clients name tools mcp__<name>__<tool>, from the same alphabet as the tools' own names.
        *[(name, "should match pattern") for name in ("", "my company", "mcp/company", "company.tools", ".company")],
        # An Environment Server grants agents the endpoint under this name, and a grant's name starts with a letter
        # or a digit.
        *[(name, "is not a name an MCP grant takes") for name in ("_company", "-company")],
    ],
)
def test_an_advertised_name_tool_names_or_grants_cannot_carry_is_refused(name: str, refusal: str):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match=rf"mcp_server_name\n.*{refusal}"):
        BaseResourcesServerConfig(
            host="", port=0, entrypoint="", name="r", expose_tools_over_mcp=True, mcp_server_name=name
        )


@pytest.mark.parametrize("name", ["company", "company_x", "company-x", "9company"])
def test_an_advertised_name_the_config_takes_names_an_mcp_grant(name: str):
    """The seed metadata gives the endpoint the configured name, and an MCP grant takes that name unchanged."""
    server = _company_server(mcp_server_name=name)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        mcp = client.post("/seed_session", json={}).json()["mcp"]

    grant = MCPToolAccess(
        name=mcp["server_name"],
        required=True,
        connection=MCPStreamableHTTPConnection(url=f"http://store:8000{mcp['url_path']}", headers=mcp["headers"]),
    )
    assert grant.name == name
    assert list(grant.connection.headers) == ["Authorization"]


def test_bearer_tokens_are_signed_with_a_secret_made_for_the_run():
    """Code that reads a bearer token could sign one for another session with the server's public session middleware
    key, so a server that hands out bearer tokens signs them with a secret made for the run, from its config alone. An
    override of get_session_secret() that returns the public key keeps the endpoint from starting."""
    import itsdangerous

    config = BaseResourcesServerConfig(
        host="", port=0, entrypoint="", name="store", expose_tools_over_mcp=True, mcp_bearer_token=True
    )
    store = SessionScoped(config=config, server_client=MagicMock(spec=ServerClient))
    app = store.setup_webserver()
    maybe_auto_expose(store, app)
    with TestClient(app) as client:
        token = client.post("/seed_session", json={}).json()["mcp"]["headers"]["Authorization"].removeprefix("Bearer ")
    assert "sid" in mcp_session_token_serializer(run_session_secret("store")).loads(token)
    with pytest.raises(itsdangerous.BadSignature):
        mcp_session_token_serializer(store.get_session_middleware_key()).loads(token)

    class PublicKey(SessionScoped):
        def get_session_secret(self) -> str:
            return self.get_session_middleware_key()

    public = PublicKey(config=config, server_client=MagicMock(spec=ServerClient))
    app = public.setup_webserver()
    with pytest.raises(
        ValueError, match=r"^'store' sets mcp_bearer_token .* PublicKey\.get_session_secret\(\) must return a secret"
    ):
        maybe_auto_expose(public, app)
    assert "/mcp" not in {getattr(r, "path", None) for r in app.routes}

    signed = _company_server()
    app = signed.setup_webserver()
    maybe_auto_expose(signed, app)
    with TestClient(app) as client:
        grant = client.post("/seed_session", json={}).json()["mcp"]["headers"]["Authorization"]
    assert "sid" in mcp_session_token_serializer(_SECRET).loads(grant.removeprefix("Bearer "))

    # Without bearer tokens, the endpoint starts with the default key and signs Gym's header token with it, as before.
    with _mcp(SessionScoped) as (_, token):
        assert "sid" in mcp_session_token_serializer(_server(SessionScoped).get_session_middleware_key()).loads(token)


def test_without_the_options_the_endpoint_answers_as_before():
    """Gym's header, the server's own name, tools/list without a token, every tool named on a miss, and the errors'
    wording."""
    with _mcp(SessionScoped) as (client, token):
        assert {"append", "raw_step"} <= {t["name"] for t in _list(client)}
        missed = _call(client, "nope", {}, token=token)["content"][0]["text"]
        assert "'raw_step'" in missed and "'append'" in missed
        missing = _call(client, "append", {"value": "x"})["content"][0]["text"]
        assert missing == f"Missing {TOKEN_HEADER} for Gym MCP tool call."
        assert _call(client, "append", {"value": "x"}, token="forged")["content"][0]["text"] == (
            "Invalid Gym MCP session token."
        )
    with _mcp(Shapes, "shapes") as (client, token):
        assert (
            "HTTP 418 from POST /teapot: short and stout"
            in _call(client, "teapot", {}, token=token)["content"][0]["text"]
        )
    server = _server(SessionScoped)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        mcp = client.post("/seed_session", json={"allowed_tools": ["append"]}).json()["mcp"]
        assert mcp["server_name"] == "store" and list(mcp["headers"]) == [TOKEN_HEADER]


# ==================================================================================================
# Token age: mcp_token_max_age_seconds
# ==================================================================================================


@contextmanager
def _signed(seconds_ago: int):
    """Sign the tokens minted inside the block as if ``seconds_ago`` seconds had passed since: a token carries the
    second its seed signed it."""
    import itsdangerous

    now = itsdangerous.TimestampSigner.get_timestamp
    with patch.object(itsdangerous.TimestampSigner, "get_timestamp", lambda self: now(self) - seconds_ago):
        yield


def _seed_headers(client: TestClient) -> dict:
    """Seed a session as a harness does, which keeps no cookie, and return the MCP headers the seed hands out."""
    client.cookies.clear()
    return client.post("/seed_session", json={}).json()["mcp"]["headers"]


def _post_mcp(client: TestClient, headers: dict, method: str, params: dict):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return client.post("/mcp", headers={**RPC_HEADERS, **headers}, json=body)


_INITIALIZE = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}
_EXPIRED_BEARER = "The session token has expired."


def test_a_bearer_token_older_than_the_max_age_is_answered_with_401():
    """With mcp_token_max_age_seconds, every request to the endpoint whose token was signed longer ago is answered
    with HTTP 401 and the OAuth error MCP clients read (RFC 6750), before the SDK reads it, and no tool runs; a token
    within the limit is served."""
    server = _company_server(mcp_token_max_age_seconds=3600)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        with _signed(seconds_ago=3601):
            expired = _seed_headers(client)
        with _signed(seconds_ago=3590):
            young = _seed_headers(client)
        expired_session_id = mcp_session_token_serializer(_SECRET).loads(
            expired["Authorization"].removeprefix("Bearer ")
        )["sid"]
        call = {"name": "append", "arguments": {"value": "x"}}
        refusals = [
            _post_mcp(client, expired, "initialize", _INITIALIZE),
            _post_mcp(client, expired, "tools/list", {}),
            _post_mcp(client, expired, "tools/call", call),
            # Not even a body the SDK would reject is read.
            client.post("/mcp", headers={**RPC_HEADERS, **expired}, content=b"not json"),
        ]
        for refused in refusals:
            assert refused.status_code == 401
            assert refused.json() == {"error": "invalid_token", "error_description": _EXPIRED_BEARER}
            assert refused.headers["WWW-Authenticate"] == (
                f'Bearer error="invalid_token", error_description="{_EXPIRED_BEARER}"'
            )
        assert expired_session_id not in server.session_state
        assert _post_mcp(client, young, "initialize", _INITIALIZE).status_code == 200
        served = _post_mcp(client, young, "tools/call", call)
        assert served.status_code == 200 and _payload(served.json()["result"]) == {"values": ["x"]}


class SecretSigned(SessionScoped):
    """Signs its tokens with a secret, as a server with mcp_token_max_age_seconds must."""

    def get_session_secret(self) -> str:
        return _SECRET


def test_a_max_age_needs_tokens_signed_with_a_secret():
    """Anyone can compute the public session middleware key, so with it a caller whose token expired could sign itself
    a fresh one, and the limit would bound nothing: a server that sets the limit without a secret does not start."""
    public = _server(SessionScoped, mcp_token_max_age_seconds=60)
    app = public.setup_webserver()
    with pytest.raises(
        ValueError,
        match=r"^'store' sets mcp_token_max_age_seconds but signs .* with its public session middleware key",
    ):
        maybe_auto_expose(public, app)
    assert "/mcp" not in {getattr(r, "path", None) for r in app.routes}

    signed = _server(SecretSigned, mcp_token_max_age_seconds=60)
    app = signed.setup_webserver()
    maybe_auto_expose(signed, app)
    assert "/mcp" in {getattr(r, "path", None) for r in app.routes}


def test_a_gym_header_token_older_than_the_max_age_is_answered_with_401():
    """Gym's own header is no bearer scheme: the refusal carries no challenge, and names the header and the option.
    Requests without a token, which tools/list allows here, are served as before."""
    server = _server(SecretSigned, mcp_token_max_age_seconds=60)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        with _signed(seconds_ago=61):
            expired = _seed_headers(client)[TOKEN_HEADER]
        token = _seed_headers(client)[TOKEN_HEADER]
        refused = _post_mcp(client, {TOKEN_HEADER: expired}, "tools/list", {})
        assert refused.status_code == 401 and "WWW-Authenticate" not in refused.headers
        assert refused.json() == {
            "error": "invalid_token",
            "error_description": f"The {TOKEN_HEADER} has expired (mcp_token_max_age_seconds).",
        }
        _handshake(client)
        assert {"append", "raw_step"} <= {t["name"] for t in _list(client)}
        assert _payload(_call(client, "append", {"value": "x"}, token=token)) == {"values": ["x"]}


@pytest.mark.parametrize("bearer", [True, False], ids=["bearer", "gym-header"])
def test_without_a_max_age_a_token_of_any_age_is_served(bearer: bool):
    """Tokens carry the time they were signed, and a server without mcp_token_max_age_seconds does not read it."""
    server = _company_server() if bearer else _server(SessionScoped)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        with _signed(seconds_ago=30 * 24 * 3600):
            headers = _seed_headers(client)
        _handshake(client)
        served = _post_mcp(client, headers, "tools/call", {"name": "append", "arguments": {"value": "x"}})
        assert served.status_code == 200 and _payload(served.json()["result"]) == {"values": ["x"]}


def test_a_token_signed_after_now_counts_as_new():
    """A step back of the host's clock makes a fresh token look signed in the future, which is no reason to refuse
    it. A token that does not verify is not an expired one."""
    from nemo_gym.server_runtime.base_resources_server import mcp_session_token_expired, mcp_session_token_payload

    serializer = mcp_session_token_serializer(_SECRET)
    with _signed(seconds_ago=-3600):
        token = serializer.dumps({"sid": "s"})

    assert mcp_session_token_payload(serializer, token, max_age_seconds=60) == {"sid": "s"}
    assert not mcp_session_token_expired(serializer, token, 60)
    assert not mcp_session_token_expired(serializer, "forged", 60)


@pytest.mark.parametrize("max_age", [0, -1, float("inf"), float("nan")])
def test_a_max_age_is_a_positive_number_of_seconds(max_age: float):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match=r"mcp_token_max_age_seconds\n"):
        BaseResourcesServerConfig(
            host="", port=0, entrypoint="", name="r", expose_tools_over_mcp=True, mcp_token_max_age_seconds=max_age
        )


def test_verify_strips_the_advertised_names_namespace():
    """Clients namespace tools by the name the endpoint lists itself under, so verify strips that one."""
    seen: dict[str, list] = {}

    class Recorder(Store):
        async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
            seen["names"] = [o.name for o in body.response.output if o.type == "function_call"]
            return BaseVerifyResponse(**body.model_dump(), reward=1.0)

    server = _company_server(Recorder)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        resp = client.post("/verify", json=_verify_body(["mcp__company__append", "mcp__store__append"]))
        assert resp.status_code == 200, resp.text
    assert seen["names"] == ["append", "mcp__store__append"]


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


def test_seed_handler_that_annotates_its_request_param_still_receives_it():
    # The wrapper keeps Annotated metadata for the body's validators; the request param must still be recognised.
    class AnnotatedRequest(Store):
        async def seed_session(
            self, request: Annotated[Request, "caller"], body: BaseSeedSessionRequest
        ) -> BaseSeedSessionResponse:
            assert request.session[SESSION_ID_KEY]
            return BaseSeedSessionResponse()

    server = _server(AnnotatedRequest)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        resp = client.post("/seed_session", json={})
        assert resp.status_code == 200, resp.text
        assert TOKEN_HEADER in resp.json()["mcp"]["headers"]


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


def _token_payload(server: SimpleResourcesServer, token: str) -> dict:
    return mcp_session_token_serializer(server.get_session_middleware_key()).loads(token)


def test_a_token_minted_without_checkpointing_names_only_its_session_and_tools():
    server = _server()
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        token = _seed(client)
    payload = _token_payload(server, token)

    assert payload == {"sid": payload["sid"], "tools": None}
    # Byte for byte the payload every harness got before checkpointing existed; the rest of a token is its signing
    # time and the signature over both.
    serializer = mcp_session_token_serializer(server.get_session_middleware_key())
    expected = serializer.dumps({"sid": payload["sid"], "tools": None})
    assert token.rsplit(".", 2)[0] == expected.rsplit(".", 2)[0]


class SecretSigned(Store):
    def get_session_secret(self) -> str:
        return "a secret, not the server's name"


def test_a_server_with_its_own_secret_signs_its_tokens_with_it():
    server = _server(SecretSigned)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        token = _seed(client)
        _handshake(client)
        payload = mcp_session_token_serializer("a secret, not the server's name").loads(token)
        assert _payload(_call(client, "append", {"value": "x"}, token=token))["values"] == ["x"]
        # The same claims signed with the server's public name are refused.
        forged = mcp_session_token_serializer(server.get_session_middleware_key()).dumps(payload)
        assert _call(client, "append", {"value": "y"}, token=forged)["isError"] is True
        assert server.session_state[payload["sid"]] == ["x"]


def test_a_token_minted_with_checkpointing_names_the_attempt_that_seeded_it():
    server = _server()
    server.server_client.global_config_dict = DictConfig({"checkpoint": {"enabled": True, "control_auth_token": "t"}})
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        seeded = client.post("/ng-rollout/rollout-1-a2/seed_session", json={})
    payload = _token_payload(server, seeded.json()["mcp"]["headers"][TOKEN_HEADER])

    assert payload == {"sid": payload["sid"], "tools": None, "episode": "rollout-1-a2"}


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


def test_refuses_custom_middleware_class():
    server = _server()
    app = server.setup_webserver()

    class AuditMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            await self.app(scope, receive, send)

    app.add_middleware(AuditMiddleware)
    with pytest.raises(ValueError, match="AuditMiddleware"):
        install_auto_exposure(server, app)


def test_refuses_a_subclass_of_marked_gym_middleware():
    # The subclass adds behaviour that direct dispatch would skip, so the parent's marker does not cover it.
    server = _server()
    app = server.setup_webserver()

    class AuditingCancellation(ClientDisconnectCancellationMiddleware):
        async def __call__(self, scope, receive, send):
            await super().__call__(scope, receive, send)

    app.add_middleware(AuditingCancellation)
    with pytest.raises(ValueError, match="AuditingCancellation"):
        install_auto_exposure(server, app)


def test_accepts_the_exception_and_cancellation_middleware():
    # run_webserver adds these two after the gate runs. They must still pass it, in case that order changes.
    server = _server()
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    server.setup_cancellation_middleware(app)
    installed = [m.cls for m in app.user_middleware]
    assert ExceptionHandlingMiddleware in installed
    assert SessionIDMiddleware in installed
    assert ClientDisconnectCancellationMiddleware in installed
    install_auto_exposure(server, app)


def test_middleware_marked_as_skipped_on_direct_dispatch_is_accepted_wherever_it_is_defined():
    # Gym's own middleware is recognized by its marker, not by the module that defines it.
    # Moving it to another module keeps it accepted.
    server = _server()
    app = server.setup_webserver()

    class RelocatedMiddleware:
        skipped_on_direct_mcp_dispatch = True

        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            await self.app(scope, receive, send)

    app.add_middleware(RelocatedMiddleware)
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


def _require_key(x_key: Optional[str] = Header(None)) -> None:
    if x_key != "ok":
        raise HTTPException(status_code=403, detail="missing key")


class Scored(SimpleResourcesServer):
    async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
        return BaseVerifyResponse(**body.model_dump(), reward=1.0)


class _KeyedRoute(APIRoute):
    """A route class that refuses a request without the key before FastAPI resolves anything."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def keyed(request: Request):
            if request.headers.get("x-key") != "ok":
                return PlainTextResponse("missing key", status_code=403)
            return await handler(request)

        return keyed


def _unrelated() -> None:
    pass


@pytest.mark.parametrize("path", ["/seed_session", "/verify"])
@pytest.mark.parametrize("declared_on", ["route", "router", "route_class", "route_then_app_dependency"])
def test_wrapped_seed_and_verify_routes_keep_their_guards(path: str, declared_on: str):
    # Exposure replaces both routes with wrappers; a guard declared outside the handler must survive the swap.
    ran: list[str] = []

    class GuardedProtocolRoute(Scored):
        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()
            app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != path]

            async def handler(body: dict) -> dict:
                ran.append(path)
                return {}

            if declared_on in ("route", "route_then_app_dependency"):
                app.post(path, dependencies=[Depends(_require_key)])(handler)
            else:
                router = (
                    APIRouter(dependencies=[Depends(_require_key)])
                    if declared_on == "router"
                    else APIRouter(route_class=_KeyedRoute)
                )
                router.post(path)(handler)
                app.include_router(router)
            if declared_on == "route_then_app_dependency":
                # The route's list no longer begins with the app's, so the swap cannot tell the app's apart.
                app.router.dependencies.append(Depends(_unrelated))
            return app

    server = _server(GuardedProtocolRoute, "guarded")
    app = server.setup_webserver()
    install_auto_exposure(server, app)
    with TestClient(app) as client:
        assert client.post(path, json={}).status_code == 403
        assert ran == []
        allowed = client.post(path, json={}, headers={"x-key": "ok"})
    assert allowed.status_code == 200, allowed.text
    assert ran == [path]
    if path == "/seed_session":
        assert TOKEN_HEADER in allowed.json()["mcp"]["headers"]


def _app_dependency() -> None:
    pass


def _router_dependency() -> None:
    pass


def test_wrapped_seed_and_verify_routes_keep_exactly_their_dependencies():
    # The wrapper is registered through the app, which adds the app's dependencies itself; passing them again would
    # list them twice.
    class Layered(Scored):
        def setup_webserver(self) -> FastAPI:
            app = super().setup_webserver()
            # As FastAPI(dependencies=[...]) would, for the routes registered from here on.
            app.router.dependencies.append(Depends(_app_dependency))
            for path in ("/seed_session", "/verify"):
                [route] = [r for r in app.router.routes if getattr(r, "path", None) == path]
                app.router.routes.remove(route)
                router = APIRouter(dependencies=[Depends(_router_dependency)])
                router.post(path)(route.endpoint)
                app.include_router(router)
            return app

    def dependencies(app: FastAPI) -> dict[str, list]:
        return {
            r.path: [d.dependency for d in r.dependencies]
            for r in app.router.routes
            if isinstance(r, APIRoute) and r.path in ("/seed_session", "/verify")
        }

    server = _server(Layered, "layered")
    app = server.setup_webserver()
    layers = [_app_dependency, _router_dependency]
    assert dependencies(app) == {"/seed_session": layers, "/verify": layers}
    install_auto_exposure(server, app)
    assert dependencies(app) == {"/seed_session": layers, "/verify": layers}
    with TestClient(app) as client:
        assert client.post("/seed_session", json={}).status_code == 200
        assert client.post("/verify", json=_verify_body(["mcp__layered__append"])).status_code == 200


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


def test_prepare_sandbox_is_excluded_from_mcp_tools() -> None:
    class PreparingStore(Store):
        async def prepare_sandbox(self, body: ResourcesPrepareSandboxRequest) -> None:
            pytest.fail("MCP entered the preparation hook")

    with _mcp(PreparingStore) as (client, token):
        assert "prepare_sandbox" not in {tool["name"] for tool in _list(client, token)}
        refused = _call(client, "prepare_sandbox", {}, token)
        assert refused["isError"] and "Unknown tool" in refused["content"][0]["text"]
        assert _payload(_call(client, "append", {"value": "ok"}, token)) == {"values": ["ok"]}


@pytest.mark.parametrize("name", ["verify", "prepare_sandbox"])
def test_refuses_reserved_tool_name(name: str) -> None:
    class ReservedInventory(Store):
        def mcp_tools(self, harvested, catchall):
            return harvested + [catchall.tool(name)]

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


@pytest.mark.parametrize("deferred", [False, True])
def test_annotated_tool_body_is_refused_without_discarding_validation(deferred: bool) -> None:
    server = _server(Shapes)
    app = server.setup_webserver()
    called = []

    async def validated(body: Annotated[EchoBody, BeforeValidator(_reject_empty_echo)]):
        called.append(body.value)
        return {"value": body.value}

    if not deferred:
        validated.__annotations__ = get_type_hints(validated, include_extras=True)
    app.post("/validated")(validated)
    with TestClient(app) as client:
        assert client.post("/validated", json={"value": ""}).status_code == 422
        assert called == []
        assert client.post("/validated", json={"value": "ok"}).json() == {"value": "ok"}

    # Direct dispatch cannot run parameter-level validators, so it must refuse this tool at startup.
    with pytest.raises(ValueError, match="validated.*cannot be dispatched directly"):
        maybe_auto_expose(server, app)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize(
    "annotation",
    ["Request", "Annotated[Request, 'caller']", "CustomRequest", "Annotated[CustomRequest, 'caller']"],
)
def test_mcp_tool_injects_request_like_http(annotation: str, deferred: bool) -> None:
    server = _server(Shapes)
    app = server.setup_webserver()

    async def read_request(body: EchoBody, request: Request):
        return {"session": request.session[SESSION_ID_KEY], "value": body.value, "raw": await request.json()}

    read_request.__annotations__["request"] = annotation
    if not deferred:
        read_request.__annotations__ = get_type_hints(read_request, include_extras=True)
    app.post("/read_request")(read_request)
    maybe_auto_expose(server, app)
    with TestClient(app) as client:
        token = _seed(client)
        _handshake(client)
        arguments = {"value": "ok"}
        plain = client.post("/read_request", json=arguments)
        assert plain.status_code == 200, plain.text
        assert plain.json()["session"]
        assert plain.json()["value"] == "ok"
        assert plain.json()["raw"] == arguments
        assert _payload(_call(client, "read_request", arguments, token)) == plain.json()


@pytest.mark.parametrize("deferred", [False, True])
def test_annotated_tool_response_is_refused_without_discarding_filtering(deferred: bool) -> None:
    server = _server(Shapes)
    app = server.setup_webserver()

    async def annotated_response(body: EchoBody) -> Annotated[PublicView, "public"]:
        return {"shown": body.value, "secret": "hidden"}  # pragma: allowlist secret

    if not deferred:
        annotated_response.__annotations__ = get_type_hints(annotated_response, include_extras=True)
    app.post("/annotated_response")(annotated_response)
    with TestClient(app) as client:
        assert client.post("/annotated_response", json={"value": "ok"}).json() == {"shown": "ok"}

    # Treat return metadata like body metadata: do not bypass FastAPI's validation/serialization rules.
    with pytest.raises(ValueError, match="Annotated response models"):
        maybe_auto_expose(server, app)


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
