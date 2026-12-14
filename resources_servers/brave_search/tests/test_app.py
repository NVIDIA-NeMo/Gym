# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import socket
import time
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from nemo_gym.base_resources_server import BaseSeedSessionRequest
from nemo_gym.config_types import ResourcesServerRef
from nemo_gym.server_utils import ServerClient
from resources_servers.brave_search.app import (
    BaseGetPageContentRequest,
    BaseSearchQueryRequest,
    BraveSearchResourcesServer,
    BraveSearchResourcesServerConfig,
    BraveSearchVerifyRequest,
    ProxyCheckError,
    _normalize_option,
    _proxy_denies_non_public,
    box_parser,
)


PROXY_URL = "http://user:pw@proxy.example:3128"  # pragma: allowlist secret


class TestApp:
    def _config(self) -> BraveSearchResourcesServerConfig:
        return BraveSearchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            brave_api_key="dummy_key",  # pragma: allowlist secret
        )

    def test_sanity(self) -> None:
        BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))

    def test_box_parser_valid_content(self) -> None:
        result = box_parser("The answer is \\boxed{42}")
        assert result == "42"

        result = box_parser("After calculation: \\boxed{x + y = 10}")
        assert result == "x + y = 10"

        result = box_parser("No boxed content here")
        assert result is None

        result = box_parser("")
        assert result is None

    async def test_search_dispatches_to_mcp_tool(self) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        server._mcp_session = MagicMock()
        server._mcp_session.call_tool = AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text="[1] Example (example.com)\n    URL: https://example.com\n")],
            )
        )

        response = await server.search(BaseSearchQueryRequest(query="test query"))

        server._mcp_session.call_tool.assert_called_once_with(
            "brave_web_search", {"query": "test query", "count": server.config.max_results}
        )
        assert "example.com" in response.search_results

    async def test_search_mcp_error(self) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        server._mcp_session = MagicMock()
        server._mcp_session.call_tool = AsyncMock(
            return_value=SimpleNamespace(isError=True, content=[SimpleNamespace(text="rate limited")])
        )

        response = await server.search(BaseSearchQueryRequest(query="test query"))

        assert response.search_results.startswith("Error:")
        assert "rate limited" in response.search_results

    async def test_search_unexpected_exception(self) -> None:
        # search() now attempts one reconnect+retry before giving up (see
        # [CUSTOM-SEARCH-MCP-RECONNECT] in app.py) -- mock _connect_mcp_session/_close_mcp_session
        # so this test exercises "both the original call and the retry fail" without spawning a
        # real MCP session.
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        server._mcp_session = MagicMock()
        server._mcp_session.call_tool = AsyncMock(side_effect=RuntimeError("boom"))
        server._close_mcp_session = AsyncMock()
        server._connect_mcp_session = AsyncMock()

        response = await server.search(BaseSearchQueryRequest(query="test query"))

        assert response.search_results.startswith("Error:")
        assert "boom" in response.search_results
        server._close_mcp_session.assert_awaited_once()
        server._connect_mcp_session.assert_awaited_once()

    def _verify_request(self, *, expected_answer: str, assistant_text: str, verifier_type=None, tool_items=()):
        from nemo_gym.openai_utils import NeMoGymResponse

        response = NeMoGymResponse(
            id="resp_test",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                *tool_items,
                {
                    "id": "msg_test",
                    "content": [{"annotations": [], "text": assistant_text, "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                },
            ],
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        )
        return BraveSearchVerifyRequest(
            responses_create_params={"input": [{"role": "user", "content": "test question"}]},
            response=response,
            expected_answer=expected_answer,
            verifier_type=verifier_type,
        )

    # [CUSTOM-VERIFIER-DISPATCH 2026-11-06] Dispatch tests, mirroring ns_tools's own
    # test_verify_delegates_to_math_with_judge / test_verify_uses_default_verifier.
    async def test_verify_uses_default_box_parser_when_verifier_type_unset(self) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        server.server_client.post = AsyncMock()  # must NOT be called on the default path

        request = self._verify_request(expected_answer="42", assistant_text="The answer is \\boxed{42}.")
        result = await server.verify(request)

        assert result.reward == 1.0
        assert result.parsed_option == "42"
        assert result.delegated_response is None
        server.server_client.post.assert_not_called()

    @pytest.mark.parametrize("expected_answer", ["C", " C ", "{C}", "\\text{C}"])
    async def test_verify_normalizes_expected_answer(self, expected_answer) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        request = self._verify_request(expected_answer=expected_answer, assistant_text="\\boxed{\\textbf{C}}")
        result = await server.verify(request)
        assert result.reward == 1.0
        assert result.parsed_option == "C"

    async def test_verify_delegates_to_configured_verifier(self) -> None:
        config = self._config()
        config.default_verifier = "box_parser"
        config.verifiers = {
            "equivalence_llm_judge": ResourcesServerRef(type="resources_servers", name="equivalence_llm_judge"),
        }
        server = BraveSearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        mock_response = AsyncMock()
        mock_response.json = AsyncMock(return_value={"reward": 1.0, "verdict_label": "[[A=B]]"})
        server.server_client.post = AsyncMock(return_value=mock_response)

        request = self._verify_request(
            expected_answer="Saarbrücken",
            assistant_text="The city is Saarbrücken.",
            verifier_type="equivalence_llm_judge",
        )
        result = await server.verify(request)

        assert result.reward == 1.0
        assert result.delegated_response == {"reward": 1.0, "verdict_label": "[[A=B]]"}
        server.server_client.post.assert_called_once()
        call_kwargs = server.server_client.post.call_args.kwargs
        assert call_kwargs["server_name"] == "equivalence_llm_judge"
        assert call_kwargs["url_path"] == "/verify"

    @staticmethod
    def _tool_items(*calls):
        """function_call/function_call_output pairs for (tool name, output) tuples."""
        items = []
        for i, (name, output) in enumerate(calls):
            items.append(
                {"type": "function_call", "call_id": f"c{i}", "name": name, "arguments": "{}", "id": f"fc{i}"}
            )
            items.append({"type": "function_call_output", "call_id": f"c{i}", "output": output})
        return items

    @pytest.mark.parametrize(
        "calls, reward, masked",
        [
            # Search was down for the whole rollout and the answer is wrong: masked.
            ([("search", '{"search_results":"Error: fetch failed"}')] * 2, 0.0, True),
            # Same outage, right answer anyway: a real outcome.
            ([("search", '{"search_results":"Error: fetch failed"}')], 1.0, False),
            # One search worked: the wrong answer is the policy's.
            (
                [
                    ("search", '{"search_results":"Error: fetch failed"}'),
                    ("search", '{"search_results":"1. Saarbrücken ..."}'),
                ],
                0.0,
                False,
            ),
            # Errors the policy can cause are not an outage, even if Brave echoes the query.
            (
                [("search", '{"search_results":"Error: 422 Unprocessable Entity\\n{\\"q\\": \\"fetch failed\\"}"}')],
                0.0,
                False,
            ),
            ([("search", '{"search_results":"Error: Unexpected error - Input validation error: query"}')], 0.0, False),
            # Only browse failed, or no tool at all: not an outage.
            ([("browse", '{"page_content":"Error: Unexpected error = 404"}')], 0.0, False),
            ([], 0.0, False),
        ],
    )
    async def test_verify_masks_zero_reward_when_every_search_hit_an_outage(self, calls, reward, masked) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        answer = "\\boxed{C}" if reward else "\\boxed{D}"
        request = self._verify_request(expected_answer="C", assistant_text=answer, tool_items=self._tool_items(*calls))
        result = await server.verify(request)
        assert result.reward == reward
        assert result.mask_sample is masked

    @staticmethod
    def _search_server(config, results):
        """A server whose MCP search returns `results` in turn: (is_error, text) pairs."""
        server = BraveSearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        server._mcp_session = MagicMock()
        server._mcp_session.call_tool = AsyncMock(
            side_effect=[SimpleNamespace(isError=e, content=[SimpleNamespace(text=t)]) for e, t in results]
        )
        return server

    async def test_seed_session_passes_when_preflight_search_works(self) -> None:
        server = self._search_server(self._config(), [(False, "[1] Wikipedia (wikipedia.org)")])
        response = await server.seed_session(BaseSeedSessionRequest())
        assert response.mask_sample is False
        server._mcp_session.call_tool.assert_awaited_once_with(
            "brave_web_search", {"query": "wikipedia", "count": server.config.max_results}
        )

    @pytest.mark.parametrize("result", [(True, "fetch failed"), (True, "429 Too Many Requests"), (False, "")])
    async def test_seed_session_masks_when_preflight_search_fails(self, result) -> None:
        server = self._search_server(self._config(), [result])
        response = await server.seed_session(BaseSeedSessionRequest())
        assert response.mask_sample is True
        assert response.mask_reason.startswith("search pre-flight failed")

    async def test_seed_session_reuses_preflight_within_ttl(self) -> None:
        server = self._search_server(self._config(), [(True, "fetch failed"), (False, "[1] ok")])
        assert (await server.seed_session(BaseSeedSessionRequest())).mask_sample is True
        assert (await server.seed_session(BaseSeedSessionRequest())).mask_sample is True
        server._preflight_checked_at -= server.config.search_preflight_ttl_sec
        assert (await server.seed_session(BaseSeedSessionRequest())).mask_sample is False
        assert server._mcp_session.call_tool.await_count == 2

    async def test_seed_session_masks_when_preflight_search_hangs(self) -> None:
        config = self._config().model_copy(update={"search_preflight_timeout_sec": 0.01})
        server = BraveSearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        async def hang(*args, **kwargs):
            await asyncio.sleep(10)

        server._mcp_session = MagicMock()
        server._mcp_session.call_tool = hang
        response = await server.seed_session(BaseSeedSessionRequest())
        assert response.mask_sample is True
        assert "no answer within" in response.mask_reason

    async def test_seed_session_without_preflight(self) -> None:
        config = self._config().model_copy(update={"search_preflight_enabled": False})
        server = self._search_server(config, [])
        assert (await server.seed_session(BaseSeedSessionRequest())).mask_sample is False
        server._mcp_session.call_tool.assert_not_awaited()

    async def test_verify_raises_on_unknown_verifier_type(self) -> None:
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        request = self._verify_request(
            expected_answer="42", assistant_text="irrelevant", verifier_type="some_unconfigured_verifier"
        )

        with pytest.raises(ValueError, match="Unknown verifier"):
            await server.verify(request)

    async def test_search_recovers_after_mcp_session_reconnect(self) -> None:
        # The actual new behavior: a transient failure on the first call_tool() self-heals via
        # one reconnect+retry instead of failing the whole rollout turn.
        server = BraveSearchResourcesServer(config=self._config(), server_client=MagicMock(spec=ServerClient))
        bad_session = MagicMock()
        bad_session.call_tool = AsyncMock(side_effect=RuntimeError("transport died"))
        server._mcp_session = bad_session

        good_session = MagicMock()
        good_session.call_tool = AsyncMock(
            return_value=SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(text="[1] Example (example.com)\n    URL: https://example.com\n")],
            )
        )

        async def fake_connect() -> None:
            server._mcp_session = good_session

        server._close_mcp_session = AsyncMock()
        server._connect_mcp_session = AsyncMock(side_effect=fake_connect)

        response = await server.search(BaseSearchQueryRequest(query="test query"))

        assert "example.com" in response.search_results
        bad_session.call_tool.assert_called_once()
        good_session.call_tool.assert_called_once()
        server._close_mcp_session.assert_awaited_once()
        server._connect_mcp_session.assert_awaited_once()


# [CUSTOM-BOX-PARSER 2026-11-27] / [CUSTOM-BROWSE-FIXES 2026-11-27]
def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


class TestBoxParser:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("First \\boxed{A}, but actually \\boxed{C}.", "C"),
            ("\\boxed{\\text{C}}", "\\text{C}"),
            ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
            ("\\boxed {B}", "B"),
            ("\\boxed{C} and an unclosed \\boxed{D", "C"),
            (None, None),
        ],
    )
    def test_last_balanced_box(self, text, expected) -> None:
        assert box_parser(text) == expected

    @pytest.mark.parametrize(
        "option, expected",
        [
            ("\\text{C}", "C"),
            ("{{\\text{C}}}", "C"),
            ("{\\rm D}", "D"),
            ("\\textbf{ B }", "B"),
            (" A ", "A"),
            ("A, C", "A, C"),
            (None, None),
        ],
    )
    def test_normalize_option(self, option, expected) -> None:
        assert _normalize_option(option) == expected


class TestBrowse:
    @pytest.fixture
    def server(self):
        server = BraveSearchResourcesServer(config=TestApp()._config(), server_client=MagicMock(spec=ServerClient))
        yield server
        server._shutdown_extract_pool()
        for pool in list(server._retired_extract_pools):
            server._kill_extract_pool(pool)

    def _mock_transport(self, monkeypatch, handler) -> None:
        real_client = httpx.AsyncClient

        def client_with_transport(*args, **kwargs):
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr("resources_servers.brave_search.app.httpx.AsyncClient", client_with_transport)

    @pytest.mark.parametrize(
        "url",
        [
            "http://localhost:8000",
            "http://127.0.0.1:8000/v1/models",
            "http://[::1]/",
            "http://10.1.0.2:8080/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::ffff:127.0.0.1]/",
            "file:///etc/passwd",
        ],
    )
    async def test_browse_blocks_non_public_urls(self, server, monkeypatch, url) -> None:
        handler = MagicMock(side_effect=AssertionError("request must not be sent"))
        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url=url))
        assert response.page_content.startswith("Error: URL not allowed")
        handler.assert_not_called()

    async def test_browse_blocks_redirect_to_loopback(self, server, monkeypatch) -> None:
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(str(request.url))
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content.startswith("Error: URL not allowed")
        assert sent == ["http://93.184.215.14/"]

    def _mock_dns(self, monkeypatch, answers: dict) -> None:
        """Resolve hostnames from answers (host -> list of IPs); an unknown host fails to resolve."""

        async def getaddrinfo(host, port, *args, **kwargs):
            if host not in answers:
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            return [
                (socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                for ip in answers[host]
            ]

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)

    async def test_browse_allows_hostname_resolving_to_public_addresses(self, server, monkeypatch) -> None:
        self._mock_dns(monkeypatch, {"example.org": ["93.184.215.14", "2606:2800:21f:cb07:6820:80da:af6b:8b2c"]})

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="page", headers={"content-type": "text/plain"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://example.org/"))
        assert response.page_content == "page"

    async def test_browse_blocks_hostname_resolving_to_a_private_address(self, server, monkeypatch) -> None:
        # One private address among public ones is enough to refuse the host.
        self._mock_dns(monkeypatch, {"internal.example.org": ["93.184.215.14", "10.1.0.2"]})
        handler = MagicMock(side_effect=AssertionError("request must not be sent"))
        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://internal.example.org/"))
        assert (
            response.page_content
            == "Error: URL not allowed: host 'internal.example.org' is not a public internet address"
        )
        handler.assert_not_called()

    async def test_browse_blocks_unresolvable_hostname(self, server, monkeypatch) -> None:
        self._mock_dns(monkeypatch, {})
        handler = MagicMock(side_effect=AssertionError("request must not be sent"))
        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://no-such-host.invalid/"))
        assert response.page_content == "Error: URL not allowed: could not resolve host 'no-such-host.invalid'"
        handler.assert_not_called()

    async def test_browse_resolves_the_idna_encoded_host(self, server, monkeypatch) -> None:
        # getaddrinfo on the Unicode host would look up "strasse.de" (IDNA 2003), not the site httpx connects to.
        self._mock_dns(monkeypatch, {"xn--strae-oqa.de": ["93.184.215.14"]})

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="page", headers={"content-type": "text/plain"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://straße.de/"))
        assert response.page_content == "page"

    def _use_verified_proxy(self, server, monkeypatch, handler) -> None:
        """As if the startup check found a proxy that refuses non-public destinations; handler plays the proxy."""
        server._browse_proxies = {"http": PROXY_URL, "https": PROXY_URL}
        monkeypatch.setattr(
            "resources_servers.brave_search.app._proxy_transport", lambda proxy_url: httpx.MockTransport(handler)
        )

    async def test_browse_through_verified_proxy_leaves_hostnames_to_it(self, server, monkeypatch) -> None:
        async def getaddrinfo(*args, **kwargs):
            raise AssertionError("hostnames must not be resolved locally behind a verified proxy")

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(str(request.url))
            return httpx.Response(200, text="page", headers={"content-type": "text/plain"})

        self._use_verified_proxy(server, monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://example.org/"))
        assert response.page_content == "page"
        assert sent == ["https://example.org/"]

    async def test_browse_through_verified_proxy_still_blocks_literal_private_ips(self, server, monkeypatch) -> None:
        handler = MagicMock(side_effect=AssertionError("request must not be sent"))
        self._use_verified_proxy(server, monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://127.0.0.1:8000/"))
        assert response.page_content == "Error: URL not allowed: host '127.0.0.1' is not a public internet address"
        handler.assert_not_called()

    async def test_browse_reports_proxy_dns_failure(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, headers={"X-Squid-Error": "ERR_DNS_FAIL 0"})

        self._use_verified_proxy(server, monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://no-such-host.invalid/"))
        assert response.page_content == "Error: URL not allowed: could not resolve host 'no-such-host.invalid'"

    async def test_browse_reports_proxy_refusal_without_fallback_retry(self, server, monkeypatch) -> None:
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request.headers["user-agent"])
            return httpx.Response(403, headers={"X-Squid-Error": "ERR_ACCESS_DENIED 0"})

        self._use_verified_proxy(server, monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://localhost:8000/"))
        assert response.page_content == (
            "Error: URL not allowed: the proxy refused 'localhost' "
            "(only public internet addresses on ports 80 and 443 are allowed)"
        )
        assert sent == [server.config.browse_user_agent]

    @pytest.mark.parametrize(
        "proxy_error, expected",
        [
            (
                "403 Forbidden",
                "Error: URL not allowed: the proxy refused 'www.example.org' "
                "(only public internet addresses on ports 80 and 443 are allowed)",
            ),
            (
                "503 Service Unavailable",
                "Error: URL not allowed: could not resolve or connect to host 'www.example.org'",
            ),
        ],
    )
    async def test_browse_reports_https_tunnel_refusal(self, server, monkeypatch, proxy_error, expected) -> None:
        # httpcore raises ProxyError("<status> <reason>") when the proxy refuses a CONNECT, without the headers.
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ProxyError(proxy_error, request=request)

        self._use_verified_proxy(server, monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://www.example.org/"))
        assert response.page_content == expected

    async def test_browse_without_verified_proxy_keeps_proxy_error_unexpected(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ProxyError("403 Forbidden", request=request)

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="https://93.184.215.14/"))
        assert response.page_content == "Error: Unexpected error = 403 Forbidden"

    async def test_browse_without_verified_proxy_ignores_squid_error_header(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, headers={"X-Squid-Error": "ERR_DNS_FAIL 0"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "Error: HTTP 503 Service Unavailable"

    async def test_browse_sends_user_agent_and_reports_http_status(self, server, monkeypatch) -> None:
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers["user-agent"])
            return httpx.Response(404)

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert seen == [server.config.browse_user_agent]
        assert response.page_content == "Error: HTTP 404 Not Found"

    async def test_browse_retries_with_fallback_user_agent(self, server, monkeypatch) -> None:
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers["user-agent"])
            if request.headers["user-agent"] == server.config.browse_fallback_user_agent:
                return httpx.Response(200, text="served to browsers", headers={"content-type": "text/plain"})
            return httpx.Response(403)

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert seen == [server.config.browse_user_agent, server.config.browse_fallback_user_agent]
        assert response.page_content == "served to browsers"

    async def test_browse_fallback_disabled(self, server, monkeypatch) -> None:
        server.config.browse_fallback_user_agent = None
        handler = MagicMock(return_value=httpx.Response(403))
        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert handler.call_count == 1
        assert response.page_content == "Error: HTTP 403 Forbidden"

    async def test_browse_accepts_any_2xx(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(203, text="cached copy", headers={"content-type": "text/plain"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "cached copy"

    async def test_browse_extracts_html(self, server, monkeypatch) -> None:
        body = "<html><body><article><p>" + "Acoustics paragraph. " * 20 + "</p></article></body></html>"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=body, headers={"content-type": "text/html; charset=utf-8"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert "Acoustics paragraph." in response.page_content

    async def test_browse_extraction_timeout(self, server, monkeypatch) -> None:
        server.config.browse_extract_timeout_sec = 1e-9

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=_minimal_pdf("slow"), headers={"content-type": "application/pdf"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/a.pdf"))
        assert response.page_content == "Error: could not extract the page text in time"
        # The pool whose job timed out is retired: the next call gets a fresh one.
        assert server._extract_pool is None
        assert len(server._retired_extract_pools) == 1

    async def test_retired_extraction_pool_workers_are_killed(self, server, monkeypatch) -> None:
        monkeypatch.setattr("resources_servers.brave_search.app._EXTRACT_POOL_KILL_GRACE_SEC", 0.0)
        server.config.browse_extract_timeout_sec = 0.5
        pool = server._get_extract_pool()
        stuck = asyncio.get_running_loop().run_in_executor(pool, time.sleep, 60)
        while not pool._processes:
            await asyncio.sleep(0.05)
        workers = list(pool._processes.values())

        server._retire_extract_pool(pool)
        server._retire_extract_pool(pool)  # a second timeout on the same pool changes nothing
        assert server._extract_pool is None
        assert server._get_extract_pool() is not pool
        assert server._retired_extract_pools == {pool}

        deadline = time.monotonic() + 10
        while any(worker.is_alive() for worker in workers) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert not any(worker.is_alive() for worker in workers)
        assert server._retired_extract_pools == set()
        await asyncio.wait_for(asyncio.gather(stuck, return_exceptions=True), timeout=10)

    async def test_browse_recreates_broken_extraction_pool(self, server, monkeypatch) -> None:
        broken = MagicMock()
        broken.submit.side_effect = BrokenProcessPool("worker died")
        server._extract_pool = broken

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="page", headers={"content-type": "text/plain"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "Error: could not extract the page text"
        assert server._extract_pool is None
        broken.shutdown.assert_called_once()
        # The next call gets a fresh pool.
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "page"

    async def test_browse_extracts_pdf_text(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content=_minimal_pdf("Hello from a PDF"), headers={"content-type": "application/pdf"}
            )

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/a.pdf"))
        assert "Hello from a PDF" in response.page_content

    async def test_browse_returns_plain_text_as_is(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="Title: Page\n\nMarkdown body", headers={"content-type": "text/plain"})

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "Title: Page\n\nMarkdown body"

    async def test_browse_timeout_message(self, server, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        self._mock_transport(monkeypatch, handler)
        response = await server.browse(BaseGetPageContentRequest(url="http://93.184.215.14/"))
        assert response.page_content == "Error: timed out after 10s"


class TestProxyCheck:
    def _proxy(self, monkeypatch, handler) -> None:
        monkeypatch.setattr(
            "resources_servers.brave_search.app._proxy_transport", lambda proxy_url: httpx.MockTransport(handler)
        )

    @pytest.mark.parametrize(
        "status, headers, expected",
        [
            (403, {"X-Squid-Error": "ERR_ACCESS_DENIED 0"}, True),
            (503, {"X-Squid-Error": "ERR_CONNECT_FAIL 111"}, False),  # the proxy tried to connect
            (403, {}, False),  # a 403 from a service on the proxy's loopback, not from the proxy
            (200, {}, False),
        ],
    )
    async def test_proxy_denies_non_public(self, monkeypatch, status, headers, expected) -> None:
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(str(request.url))
            return httpx.Response(status, headers=headers)

        self._proxy(monkeypatch, handler)
        assert await _proxy_denies_non_public(PROXY_URL, timeout=1.0) is expected
        assert sent == ["http://127.0.0.1/"]

    async def test_unreachable_proxy_is_undecided(self, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        self._proxy(monkeypatch, handler)
        assert await _proxy_denies_non_public(PROXY_URL, timeout=1.0) is None

    @pytest.fixture
    def server(self, monkeypatch):
        for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            monkeypatch.delenv(var, raising=False)
        update = {"browse_proxy_probe_attempts": 3, "browse_proxy_probe_retry_sec": 0.0}
        config = TestApp()._config().model_copy(update=update)
        return BraveSearchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def _check(self, monkeypatch, *results: Optional[bool]) -> AsyncMock:
        check = AsyncMock(side_effect=list(results))
        monkeypatch.setattr("resources_servers.brave_search.app._proxy_denies_non_public", check)
        return check

    def _set_proxy(self, monkeypatch) -> None:
        monkeypatch.setenv("HTTP_PROXY", PROXY_URL)
        monkeypatch.setenv("https_proxy", PROXY_URL)

    async def test_no_proxy(self, server, monkeypatch) -> None:
        check = self._check(monkeypatch)
        assert await server._verified_browse_proxies() is None
        check.assert_not_called()

    async def test_proxy_for_one_scheme_only_fails(self, server, monkeypatch) -> None:
        monkeypatch.setenv("https_proxy", PROXY_URL)
        check = self._check(monkeypatch)
        with pytest.raises(ProxyCheckError, match="set only for"):
            await server._verified_browse_proxies()
        check.assert_not_called()

    async def test_verified_proxy(self, server, monkeypatch) -> None:
        self._set_proxy(monkeypatch)
        check = self._check(monkeypatch, True)
        assert await server._verified_browse_proxies() == {"http": PROXY_URL, "https": PROXY_URL}
        check.assert_awaited_once_with(PROXY_URL, server.config.browse_proxy_probe_timeout_sec)

    async def test_proxy_that_does_not_deny_fails_without_retry(self, server, monkeypatch) -> None:
        self._set_proxy(monkeypatch)
        check = self._check(monkeypatch, False)
        with pytest.raises(ProxyCheckError, match="DENY_NON_PUBLIC_DST=true"):
            await server._verified_browse_proxies()
        assert check.await_count == 1

    async def test_unreachable_proxy_is_retried(self, server, monkeypatch) -> None:
        self._set_proxy(monkeypatch)
        check = self._check(monkeypatch, None, None, True)
        assert await server._verified_browse_proxies() == {"http": PROXY_URL, "https": PROXY_URL}
        assert check.await_count == 3

    async def test_proxy_unreachable_after_all_attempts_fails(self, server, monkeypatch) -> None:
        self._set_proxy(monkeypatch)
        check = self._check(monkeypatch, None, None, None)
        with pytest.raises(ProxyCheckError, match="unreachable after 3 attempts"):
            await server._verified_browse_proxies()
        assert check.await_count == 3
