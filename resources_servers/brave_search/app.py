# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Brave Search Resources Server.

Wraps the official Brave Search MCP server (https://github.com/brave/brave-search-mcp-server)
as a Gym resources server, mirroring google_search's tool surface (`search`/`browse`) and
verify() logic against the same nvidia/Nemotron-RL-knowledge-web_search-mcqa dataset.

MCP integration note: unlike tavily_search's aiohttp-adapter-over-httpx pattern, the MCP
client session here is connected once at server startup (not per-request) and kept alive for
the process lifetime, using the official `mcp` Python SDK's streamable-HTTP transport. This
transport is httpx-based internally; we intentionally do not attempt to swap it for an aiohttp
adapter here (unlike tavily_search) since MCP tool calls happen at most a few times per
rollout turn, not at the 16k-concurrent-request scale the aiohttp mandate is about -- see
docs/infrastructure/engineering-notes/aiohttp-vs-httpx.md. google_search's use of sync
`requests` for the same reason is a precedent for this kind of low-volume exception.
"""

import asyncio
import importlib.util
import io
import ipaddress
import json
import logging
import multiprocessing
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import httpx
import pypdf
import trafilatura
from fastapi import FastAPI
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.config_types import ResourcesServerRef


if TYPE_CHECKING:
    # Only for static type checkers -- never executed at runtime, so this never triggers
    # nemo_rl's package-level import side effects. See `_load_rate_limiter_class()` below
    # for how the real class is loaded at runtime.
    from nemo_rl.utils.rate_limiter import RateLimiter


logger = logging.getLogger(__name__)
# pypdf logs a warning per malformed object, which floods the server log on real-world PDFs.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def _load_rate_limiter_class() -> type:
    """Load nemo_rl's `RateLimiter` directly from its source file, bypassing `nemo_rl` as a
    package.

    This resources server builds its own isolated venv and has no normal import path to
    `nemo_rl`. We  deliberately do not do `import nemo_rl.utils.rate_limiter` (even
    with `nemo_rl` on `sys.path`): importing the `nemo_rl` package runs
    `nemo_rl/__init__.py`'s module-level side effects (reconfiguring the root logger via
    `logging.basicConfig()`, a container fingerprint check, a nsight.py patch, etc.), none
    of which this process has any reason to inherit.
    Instead, load just the one file via `importlib.util`, which has zero intra-package
    imports and is fully standalone.

    Only called from the `rate_limiter_enabled` branch below, so this import is attempted --
    and can only fail -- when the feature is actually in use.
    """
    this_file = Path(__file__).resolve()
    # this_file is .../RL/3rdparty/Gym-workspace/Gym/resources_servers/brave_search/app.py
    # parents[5] walks up: brave_search -> resources_servers -> Gym -> Gym-workspace ->
    # 3rdparty -> RL.
    rl_root = this_file.parents[5]
    rate_limiter_path = rl_root / "nemo_rl" / "utils" / "rate_limiter.py"
    if not rate_limiter_path.is_file():
        raise FileNotFoundError(
            f"rate_limiter_enabled=true but could not find nemo_rl's rate_limiter.py at the "
            f"expected path {rate_limiter_path}. This resources server expects to be running "
            "as part of RL's own Gym submodule (RL/3rdparty/Gym-workspace/Gym)."
        )
    spec = importlib.util.spec_from_file_location("_brave_search_nemo_rl_rate_limiter", rate_limiter_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RateLimiter


class BraveSearchResourcesServerConfig(BaseResourcesServerConfig):
    brave_api_key: str

    # If set, connect to an already-running Brave MCP server (streamable-HTTP transport) at
    # this URL instead of spawning one locally. This is the hook for routing through an
    # outbound-internet gateway: boost_usr_prod compute nodes have no internet access, and the
    # Brave MCP server itself needs it to reach Brave's real search API.
    brave_mcp_base_url: Optional[str] = None

    # Only used when brave_mcp_base_url is None (local spawn). --offline: `npx -y` alone
    # still hits the npm registry even when the package is already cached (confirmed --
    # it hangs against a blocked network) -- --offline forces cache-only resolution,
    # required on air-gapped compute nodes. scripts/presync_baremetal_extras.sbatch
    # warms that cache from a network-enabled node beforehand.
    brave_mcp_command: List[str] = Field(
        default_factory=lambda: [
            "npx",
            "--offline",
            "-y",
            "@brave/brave-search-mcp-server",
            "--transport",
            "http",
        ]
    )
    brave_mcp_host: str = "127.0.0.1"
    brave_mcp_port: int = 8766

    max_results: int = 10
    debug: bool = False

    # [CUSTOM-BROWSE-FIXES 2026-11-27] User-Agent sent by browse(). httpx's default
    # ("python-httpx/...") gets a 403 from Wikipedia and most forums; a spoofed desktop-browser
    # string gets a 429 from Wikipedia instead (Wikimedia's UA policy). The "compatible" crawler
    # form was the one that worked on the most audited URLs (probe of 453 URLs from the
    # 2026-11-26 agentic rollout audit).
    browse_user_agent: str = "Mozilla/5.0 (compatible; NeMoGymBrowse/1.0; +https://github.com/NVIDIA-NeMo/Gym)"
    # Retried once with this User-Agent when browse_user_agent gets one of these statuses: some
    # sites (Britannica, newscientist, mathworks) only serve desktop browsers. None disables it.
    browse_fallback_user_agent: Optional[str] = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
    browse_fallback_statuses: List[int] = Field(default_factory=lambda: [403, 406, 429])
    browse_timeout_sec: float = 10.0
    # Text extraction (pypdf, trafilatura) is CPU-bound pure Python: it runs in a pool of
    # processes, so that concurrent PDFs neither serialize on the GIL nor stall the event loop.
    # Measured on 16 large PDFs at once: 68 s and a 1 s event-loop stall with threads, 11 s and
    # 61 ms with 8 processes.
    browse_extract_workers: int = 8
    browse_extract_timeout_sec: float = 30.0
    # Only the first pages of a PDF are extracted, to bound pypdf's CPU time. On the audit's PDFs,
    # 20 pages instead of 50 saved only ~23% of it and dropped content from 6% of the PDF calls.
    browse_max_pdf_pages: int = 50
    # [CUSTOM-BROWSE-PROXY-DST 2026-11-30] Startup check that the forward proxy refuses non-public
    # destinations (see BraveSearchResourcesServer._verified_browse_proxies). Only an unreachable
    # proxy is retried: a proxy that answers without refusing fails the startup at once. With
    # these values an unreachable proxy fails it after ~2 minutes, which covers a squidward
    # renewal without --overlap-resubmit (30-60 s of downtime).
    browse_proxy_probe_timeout_sec: float = 5.0
    browse_proxy_probe_attempts: int = 6
    browse_proxy_probe_retry_sec: float = 15.0

    # Optional distributed rate limiter for Brave's own API rate limit, backed by a shared
    # Redis instance (see nemo_rl/utils/redis_job.py in the outer repo, which submits it as a
    # SLURM job and exports its host into NEMO_RL_REDIS_HOST). Disabled by default -- every
    # request to Brave's search API passes through this when enabled, matching the
    # per-request/`key`-scoped design of rate_limiter.py.
    rate_limiter_enabled: bool = False
    redis_host: Optional[str] = None
    redis_port: int = 6380
    redis_password: Optional[str] = None
    rate_limit_window_sec: int = 1
    rate_limit_count: int = 30  # Brave Search API: 30 requests/second
    rate_limit_max_wait_sec: int = 10
    rate_limit_raise_after: int = 60

    # [CUSTOM-SEARCH-PREFLIGHT 2026-12-11] Before each rollout, /seed_session checks that a fixed
    # query gets search results (see BraveSearchResourcesServer._search_preflight_error). If it
    # does not, the rollout is skipped and masked (simple_agent reads mask_sample from the
    # /seed_session response) instead of generating a whole episode without search. The result
    # is shared by every rollout seeded within search_preflight_ttl_sec, so a step costs a few
    # Brave requests, not one per rollout.
    search_preflight_enabled: bool = True
    search_preflight_query: str = "wikipedia"
    search_preflight_ttl_sec: float = 15.0
    search_preflight_timeout_sec: float = 30.0

    # [CUSTOM-VERIFIER-DISPATCH 2026-11-06] Per-row verifier selection, mirroring ns_tools's
    # own default_verifier/verifiers dispatch (resources_servers/ns_tools/app.py) -- added so
    # brave_search's shared tools (search/browse) can be reused by datasets needing a different
    # grading strategy than MCQA's box_parser exact-match (e.g. wikidata-triplet-qa's free-text
    # answers, graded via equivalence_llm_judge) without forking a near-duplicate resources
    # server. "box_parser" (not "exact_match"/"mcqa") is the name used here since no other
    # multi-verifier config in this repo has already established a canonical name for this kind
    # of default/parser-based path -- ns_tools's own default_verifier is math_with_judge itself,
    # not a plain-parser fallback, so there's no existing convention to match.
    default_verifier: str = "box_parser"
    verifiers: Dict[str, ResourcesServerRef] = Field(default_factory=dict)


class BaseSearchQueryRequest(BaseModel):
    query: str


class BaseGetPageContentRequest(BaseModel):
    url: str


class BaseGetPageContentResponse(BaseModel):
    page_content: str


class BaseGetSearchQueryResponse(BaseModel):
    search_results: str


class BraveSearchRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    expected_answer: str

    # [CUSTOM-VERIFIER-DISPATCH 2026-11-06] Optional per-row verifier selection -- see
    # BraveSearchResourcesServerConfig.default_verifier/verifiers. None (the default) preserves
    # today's behavior for all existing MCQA rows, which carry no such field.
    verifier_type: Optional[str] = None


class BraveSearchVerifyRequest(BraveSearchRunRequest, BaseVerifyRequest):
    pass


class BraveSearchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    parsed_option: Optional[str] = None
    delegated_response: Optional[Dict[str, Any]] = None


class BraveSearchSeedSessionResponse(BaseSeedSessionResponse):
    """[CUSTOM-SEARCH-PREFLIGHT 2026-12-11] mask_sample: skip the rollout, search is down."""

    mask_sample: bool = False
    mask_reason: Optional[str] = None


_BOXED = "\\boxed"
# LaTeX wrappers a model puts around an option letter, e.g. \boxed{\text{C}}.
_OPTION_WRAPPERS = ("\\textbf", "\\text", "\\mathrm", "\\mathbf", "\\rm ", "\\bf ")


def box_parser(output_str: Optional[str]) -> Optional[str]:
    """Content of the last \\boxed{...} in output_str, matching nested braces, or None.

    [CUSTOM-BOX-PARSER 2026-11-27] Was a non-greedy regex on the first box: it ignored a revised
    answer in a later box, and cut \\boxed{\\text{C}} at the first closing brace.
    """
    if output_str is None:
        return None
    if not isinstance(output_str, str):
        output_str = str(output_str)
    start = output_str.rfind(_BOXED)
    while start != -1:
        i = start + len(_BOXED)
        while i < len(output_str) and output_str[i].isspace():
            i += 1
        if i < len(output_str) and output_str[i] == "{":
            depth = 0
            for j in range(i, len(output_str)):
                if output_str[j] == "{":
                    depth += 1
                elif output_str[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return output_str[i + 1 : j]
        start = output_str.rfind(_BOXED, 0, start)
    return None


def _normalize_option(option: Optional[str]) -> Optional[str]:
    """Strips whitespace and LaTeX wrappers around a boxed option: "{\\text{ C }}" -> "C"."""
    if option is None:
        return None
    while True:
        stripped = option.strip()
        for wrapper in _OPTION_WRAPPERS:
            if stripped.startswith(wrapper):
                stripped = stripped[len(wrapper) :].strip()
                break
        if stripped.startswith("{") and stripped.endswith("}"):
            stripped = stripped[1:-1]
        if stripped == option:
            return option
        option = stripped


def _extract_last_assistant_text(body: BraveSearchVerifyRequest) -> Optional[str]:
    last_message = body.response.output[-1]
    if last_message.type != "message" or last_message.role != "assistant":
        return None
    # [CUSTOM-BOX-PARSER 2026-11-27] content is a list of output_text parts. It used to be
    # returned as is, and box_parser ran on its str(), where backslashes are doubled.
    content = last_message.content
    if isinstance(content, str):
        return content
    return "".join(getattr(part, "text", None) or "" for part in content)


# [CUSTOM-SEARCH-OUTAGE-MASK 2026-12-10] The search result of a call that never reached Brave.
# The Brave MCP server returns a thrown error's message as the tool's text, and Node's fetch
# throws "fetch failed" on a network failure (proxy or internet down). Errors Brave's API
# returns, which the policy can cause (a query over 400 characters, invalid parameters), carry
# an HTTP status and body instead, and that body can echo the query: only an exact match counts.
_SEARCH_OUTAGE_RESULT = "Error: fetch failed"


def _every_search_hit_an_outage(body: BraveSearchVerifyRequest) -> bool:
    """True if the rollout called the search tool and no call reached Brave.

    [CUSTOM-SEARCH-OUTAGE-MASK 2026-12-10] During a Brave API outage every search returns
    {"search_results": "Error: fetch failed"}: in edge-agenticv3-32node-1e-6, steps 261-266,
    399 rollouts saw it and 81% of them scored 0, trained as the policy's own failures. A
    rollout where at least one search worked or failed for another reason, or that never
    searched, is a real outcome. The /seed_session pre-flight catches an outage that is already
    there when the rollout starts; this catches one that starts during the rollout.
    """
    tool_names = {}
    search_outputs = []
    for item in body.response.output:
        item_type = getattr(item, "type", None)
        if item_type == "function_call":
            tool_names[item.call_id] = item.name
        elif item_type == "function_call_output":
            search_outputs.append(item)
    search_outputs = [item.output for item in search_outputs if tool_names.get(item.call_id) == "search"]
    if not search_outputs:
        return False

    def hit_an_outage(raw_output: Any) -> bool:
        try:
            text = json.loads(raw_output).get("search_results", "")
        except (TypeError, ValueError, AttributeError):
            text = str(raw_output)
        return isinstance(text, str) and text.strip() == _SEARCH_OUTAGE_RESULT

    return all(hit_an_outage(raw_output) for raw_output in search_outputs)


class _BlockedURLError(Exception):
    """browse() refused a URL: non-HTTP scheme, or a host that is not a public internet address."""


async def _check_public_url(url: httpx.URL, resolve: bool = True) -> None:
    """Raises _BlockedURLError unless url is http(s) and its host is a public internet address.

    [CUSTOM-BROWSE-FIXES 2026-11-27] browse() used to fetch any URL, so the model could reach
    services on the node or the cluster network (e.g. http://localhost:8000 in the 2026-11-26
    audit). Called for every request, redirects included (event hook in browse()).

    [CUSTOM-BROWSE-PROXY-DST 2026-11-30] Who checks the destination depends on the proxy:
    - With a forward proxy in the environment, it must refuse non-public destinations: the
      server checks this at startup and does not start otherwise (see
      BraveSearchResourcesServer._verified_browse_proxies). browse() then sends every request
      through it and calls this with resolve=False: only literal IPs are checked here, and
      hostnames are left to the proxy. The proxy is what connects, and it checks the addresses
      it resolves itself, so this also covers DNS rebinding (a host that resolves to a public
      address for one lookup and to a private one for the next), and browse() does not depend
      on DNS on the node (a node that cannot resolve public names would otherwise refuse every
      URL).
    - Without a proxy (e.g. a machine with direct internet access), the host is resolved here
      and refused if any address is not public. The client resolves it again to connect, so
      DNS rebinding is not covered. Pinning the
      checked addresses is not an option behind a proxy: the proxy would get IPs instead of
      hostnames, which breaks the Host header of plain-http requests, and httpcore ignores
      sni_hostname in CONNECT tunnels. httpx also ignores CIDR entries in NO_PROXY, so URLs
      with a 10.x address reach a proxy, not the node directly.

    The host is resolved as raw_host, the IDNA-encoded name httpx connects to: url.host is the
    Unicode form, which getaddrinfo encodes with IDNA 2003 and may turn into another domain
    ("straße.de" -> "strasse.de" instead of "xn--strae-oqa.de").
    """
    if url.scheme not in ("http", "https"):
        raise _BlockedURLError(f"unsupported URL scheme {url.scheme!r}")
    host = url.raw_host.decode("ascii")
    if not host:
        raise _BlockedURLError("URL has no host")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        if not resolve:
            return
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, url.port or 443)
        except OSError as e:
            raise _BlockedURLError(f"could not resolve host {url.host!r}") from e
        addresses = [ipaddress.ip_address(info[4][0].split("%", 1)[0]) for info in infos]
    for address in addresses:
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        if not address.is_global:
            raise _BlockedURLError(f"host {url.host!r} is not a public internet address")


# [CUSTOM-BROWSE-PROXY-DST 2026-11-30] Squid adds this header to the responses it generates itself
# (a refusal, a DNS failure), as opposed to the ones it relays from the site.
_SQUID_ERROR_HEADER = "x-squid-error"
# A destination the proxy must refuse: Squid answers 403 ERR_ACCESS_DENIED if it denies non-public
# destinations, and tries to connect (ERR_CONNECT_FAIL or a page) if it does not.
_PROXY_PROBE_URL = "http://127.0.0.1/"


def _env_proxies() -> Dict[str, str]:
    """Forward proxies set in the environment, by URL scheme; lowercase variables win, as in httpx."""
    proxies = {}
    for scheme in ("http", "https"):
        proxy_url = os.environ.get(f"{scheme}_proxy") or os.environ.get(f"{scheme.upper()}_PROXY")
        if proxy_url:
            proxies[scheme] = proxy_url
    return proxies


def _proxy_transport(proxy_url: str) -> httpx.AsyncBaseTransport:
    return httpx.AsyncHTTPTransport(proxy=proxy_url)


def _redact_proxy_url(proxy_url: str) -> str:
    url = httpx.URL(proxy_url)
    return f"{url.scheme}://{url.host}:{url.port}"


class ProxyCheckError(RuntimeError):
    """The forward proxy in the environment cannot be used by browse(): see _verified_browse_proxies."""


async def _proxy_denies_non_public(proxy_url: str, timeout: float) -> Optional[bool]:
    """Whether the forward proxy at proxy_url refuses a loopback destination with Squid's ERR_ACCESS_DENIED.

    True: it does. False: it answered without refusing (final). None: it could not be reached (worth a retry).
    """
    try:
        async with httpx.AsyncClient(
            transport=_proxy_transport(proxy_url), trust_env=False, timeout=timeout
        ) as client:
            response = await client.get(_PROXY_PROBE_URL)
    except httpx.HTTPError as e:
        logger.warning(f"brave_search: proxy check failed for {_redact_proxy_url(proxy_url)}: {type(e).__name__}: {e}")
        return None
    return response.status_code == 403 and response.headers.get(_SQUID_ERROR_HEADER, "").startswith(
        "ERR_ACCESS_DENIED"
    )


def _proxy_refusal(response: httpx.Response) -> Optional[str]:
    """The reason the proxy refused the request, if response is Squid's own refusal or DNS error."""
    squid_error = response.headers.get(_SQUID_ERROR_HEADER, "")
    host = response.request.url.host
    if squid_error.startswith("ERR_DNS_FAIL"):
        return f"could not resolve host {host!r}"
    if squid_error.startswith("ERR_ACCESS_DENIED"):
        return f"the proxy refused {host!r} (only public internet addresses on ports 80 and 443 are allowed)"
    return None


def _proxy_tunnel_refusal(error: httpx.ProxyError, url: str) -> Optional[str]:
    """The reason the proxy refused an https request, from the ProxyError httpcore raises on a failed CONNECT.

    httpcore drops the CONNECT response, X-Squid-Error included, and keeps only "<status> <reason>": a 403
    is a refusal, a 503 a DNS or connection failure (the two cannot be told apart without the header).
    """
    try:
        host = error.request.url.host
    except RuntimeError:  # no request attached to the exception
        host = httpx.URL(url).host
    status = str(error).split(" ", 1)[0]
    if status == "403":
        return f"the proxy refused {host!r} (only public internet addresses on ports 80 and 443 are allowed)"
    if status == "503":
        return f"could not resolve or connect to host {host!r}"
    return None


def _extract_page_text(
    content: bytes, content_type: str, encoding: Optional[str], max_pdf_pages: int
) -> Optional[str]:
    """Text of a fetched page: trafilatura for HTML, pypdf for PDF, as is for plain text.

    Runs in a worker process of BraveSearchResourcesServer's extraction pool, so it takes the
    response's parts rather than the httpx.Response.
    """
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    content_type = content_type.lower()
    if "application/pdf" in content_type or content[:5] == b"%PDF-":
        reader = pypdf.PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages[:max_pdf_pages]).strip() or None
    text = content.decode(encoding or "utf-8", errors="replace")
    if content_type.startswith(("text/plain", "text/markdown")):
        return text.strip() or None
    return trafilatura.extract(text)


# Extra wait, on top of browse_extract_timeout_sec, before the workers of a retired extraction
# pool are killed (see BraveSearchResourcesServer._retire_extract_pool).
_EXTRACT_POOL_KILL_GRACE_SEC = 1.0


class BraveSearchResourcesServer(SimpleResourcesServer):
    config: BraveSearchResourcesServerConfig

    _mcp_exit_stack: Optional[AsyncExitStack] = None
    _mcp_session: Optional[ClientSession] = None
    _mcp_process: Optional[subprocess.Popen] = None
    _rate_limiter: Optional["RateLimiter"] = None
    _extract_pool: Optional[ProcessPoolExecutor] = None
    # Pools retired after a timeout, until their workers are killed.
    _retired_extract_pools: set = PrivateAttr(default_factory=set)
    # Forward proxies (by URL scheme) that browse() sends every request through, set at startup after
    # checking that they refuse non-public destinations (see _check_public_url). None: no proxy in
    # the environment, browse() connects directly and checks hosts itself.
    _browse_proxies: Optional[Dict[str, str]] = None
    # [CUSTOM-SEARCH-PREFLIGHT] The last pre-flight check: when it ran (time.monotonic()) and its
    # error (None: search worked). The lock makes concurrent rollouts wait for one check.
    _preflight_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _preflight_checked_at: Optional[float] = PrivateAttr(default=None)
    _preflight_error: Optional[str] = PrivateAttr(default=None)

    async def _search_preflight_error(self) -> Optional[str]:
        """[CUSTOM-SEARCH-PREFLIGHT 2026-12-11] Why search is down, or None if a fixed query works.

        Runs search() itself, so the check goes through the rate limiter, the MCP session and the
        Brave MCP server's proxy exactly as the policy's calls do. The query is fixed, so any
        error means search is down, not that the policy asked for something Brave rejects. The
        result is reused for search_preflight_ttl_sec.
        """
        async with self._preflight_lock:
            now = time.monotonic()
            if self._preflight_checked_at is not None and now - self._preflight_checked_at < (
                self.config.search_preflight_ttl_sec
            ):
                return self._preflight_error
            try:
                response = await asyncio.wait_for(
                    self.search(BaseSearchQueryRequest(query=self.config.search_preflight_query)),
                    timeout=self.config.search_preflight_timeout_sec,
                )
                results = response.search_results
                error = results if results.startswith("Error:") or not results.strip() else None
            except asyncio.TimeoutError:
                error = f"no answer within {self.config.search_preflight_timeout_sec:g}s"
            if error is not None:
                logger.error(f"brave_search: search pre-flight failed, masking new rollouts: {error[:500]}")
            elif self._preflight_error is not None:
                logger.warning("brave_search: search pre-flight works again")
            self._preflight_checked_at = time.monotonic()
            self._preflight_error = error
            return error

    async def seed_session(self, body: BaseSeedSessionRequest) -> BraveSearchSeedSessionResponse:
        """[CUSTOM-SEARCH-PREFLIGHT 2026-12-11] Mask the rollout if search is down before it starts."""
        if not self.config.search_preflight_enabled:
            return BraveSearchSeedSessionResponse()
        error = await self._search_preflight_error()
        if error is None:
            return BraveSearchSeedSessionResponse()
        return BraveSearchSeedSessionResponse(mask_sample=True, mask_reason=f"search pre-flight failed: {error[:500]}")

    async def _verified_browse_proxies(self) -> Optional[Dict[str, str]]:
        """The environment's forward proxies, after checking that they refuse non-public destinations.

        Returns None without a proxy. Raises ProxyCheckError if a proxy is set for only one of http and
        https, answers without refusing a loopback destination, or stays unreachable after
        browse_proxy_probe_attempts attempts: browse() relies on the proxy to refuse non-public hosts.
        """
        proxies = _env_proxies()
        if not proxies:
            logger.warning(
                "brave_search: no forward proxy; browse() resolves hosts itself and refuses non-public ones, "
                "which does not cover DNS rebinding"
            )
            return None
        redacted = {scheme: _redact_proxy_url(url) for scheme, url in proxies.items()}
        if set(proxies) != {"http", "https"}:
            raise ProxyCheckError(
                f"forward proxy set only for {sorted(proxies)} ({redacted}): set http_proxy and https_proxy both"
            )
        for proxy_url in set(proxies.values()):
            await self._check_proxy(proxy_url)
        logger.info(
            f"brave_search: forward proxy {redacted} refuses non-public destinations; browse() sends every "
            "request through it"
        )
        return proxies

    async def _check_proxy(self, proxy_url: str) -> None:
        """Raises ProxyCheckError unless the proxy refuses non-public destinations; retries only if unreachable."""
        attempts = self.config.browse_proxy_probe_attempts
        for attempt in range(1, attempts + 1):
            denies = await _proxy_denies_non_public(proxy_url, self.config.browse_proxy_probe_timeout_sec)
            if denies is True:
                return
            if denies is False:
                raise ProxyCheckError(
                    f"forward proxy {_redact_proxy_url(proxy_url)} does not refuse non-public destinations: start "
                    "squidward with DENY_NON_PUBLIC_DST=true (or --deny-non-public-dst)"
                )
            if attempt < attempts:
                logger.warning(
                    f"brave_search: forward proxy {_redact_proxy_url(proxy_url)} unreachable (attempt "
                    f"{attempt}/{attempts}); retrying in {self.config.browse_proxy_probe_retry_sec:g}s"
                )
                await asyncio.sleep(self.config.browse_proxy_probe_retry_sec)
        raise ProxyCheckError(f"forward proxy {_redact_proxy_url(proxy_url)} unreachable after {attempts} attempts")

    def _get_extract_pool(self) -> ProcessPoolExecutor:
        if self._extract_pool is None:
            # forkserver, not fork: this process runs uvicorn, the MCP client and other threads.
            self._extract_pool = ProcessPoolExecutor(
                max_workers=self.config.browse_extract_workers,
                mp_context=multiprocessing.get_context("forkserver"),
            )
        return self._extract_pool

    def _shutdown_extract_pool(self) -> None:
        if self._extract_pool is not None:
            self._extract_pool.shutdown(wait=False, cancel_futures=True)
            self._extract_pool = None

    def _retire_extract_pool(self, pool: ProcessPoolExecutor) -> None:
        """Stops using pool after one of its jobs timed out, and later kills its workers.

        wait_for() gives up on a job but cannot stop it, so a few slow pages could occupy every
        worker and make all later extractions time out. The next call gets a fresh pool. Every
        job sent to this one started its browse_extract_timeout_sec countdown before now, so
        once that time has passed each has finished or been given up on, and killing the
        workers interrupts no request.
        """
        if pool in self._retired_extract_pools:
            return
        if self._extract_pool is pool:
            self._extract_pool = None
        self._retired_extract_pools.add(pool)
        asyncio.get_running_loop().call_later(
            self.config.browse_extract_timeout_sec + _EXTRACT_POOL_KILL_GRACE_SEC, self._kill_extract_pool, pool
        )

    def _kill_extract_pool(self, pool: ProcessPoolExecutor) -> None:
        self._retired_extract_pools.discard(pool)
        # _processes is private (Python 3.14 adds a public kill_workers()); shutdown() clears it.
        processes = list((pool._processes or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            process.kill()

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        if self.config.rate_limiter_enabled:
            if not self.config.redis_host:
                raise ValueError("rate_limiter_enabled=true requires redis_host to be set.")
            RateLimiter = _load_rate_limiter_class()
            self._rate_limiter = RateLimiter(
                redis_host=self.config.redis_host,
                redis_port=self.config.redis_port,
                redis_pswd=self.config.redis_password,
                rate_limit_window_sec=self.config.rate_limit_window_sec,
                rate_limit_count=self.config.rate_limit_count,
                key="brave_search",
                raise_after=self.config.rate_limit_raise_after,
                max_wait_sec=self.config.rate_limit_max_wait_sec,
            )

        app.post("/search")(self.search)
        app.post("/browse")(self.browse)

        main_app_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan_wrapper(app):
            self._browse_proxies = await self._verified_browse_proxies()
            if self.config.brave_mcp_base_url is None:
                self._start_local_mcp_server()
            await self._connect_mcp_session()
            try:
                async with main_app_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self._close_mcp_session()
                self._stop_local_mcp_server()
                self._shutdown_extract_pool()
                for pool in list(self._retired_extract_pools):
                    self._kill_extract_pool(pool)

        app.router.lifespan_context = lifespan_wrapper

        return app

    def _mcp_url(self) -> str:
        if self.config.brave_mcp_base_url is not None:
            return self.config.brave_mcp_base_url
        return f"http://{self.config.brave_mcp_host}:{self.config.brave_mcp_port}/mcp"

    def _start_local_mcp_server(self) -> None:
        env = dict(os.environ)
        env["BRAVE_API_KEY"] = self.config.brave_api_key
        env["BRAVE_MCP_HOST"] = self.config.brave_mcp_host
        env["BRAVE_MCP_PORT"] = str(self.config.brave_mcp_port)
        # Node's global fetch (undici) does not honor HTTP_PROXY/HTTPS_PROXY on its own
        # (unlike Python's requests/httpx) -- confirmed via a real air-gapped test: MCP
        # session connect worked, but the server's own outbound call to Brave's API
        # failed with "fetch failed" until this hook patched in a ProxyAgent. No-ops if
        # no proxy env var is set. See proxy-hook.cjs and its sibling node_modules/undici
        # (installed by scripts/presync_baremetal_extras.sbatch in the outer repo).
        hook_path = Path(__file__).parent / "proxy-hook.cjs"
        node_options = f"--require {hook_path}"
        if env.get("NODE_OPTIONS"):
            node_options = f"{env['NODE_OPTIONS']} {node_options}"
        env["NODE_OPTIONS"] = node_options
        cmd = list(self.config.brave_mcp_command)
        logger.info(f"Starting Brave MCP server: {' '.join(cmd)}")
        # Don't pipe stdout/stderr so we can see output directly in logs (matches ns_tools).
        self._mcp_process = subprocess.Popen(cmd, env=env)
        self._wait_for_local_mcp_server_ready()

    def _wait_for_local_mcp_server_ready(self, timeout: float = 30.0, poll_interval: float = 0.5) -> None:
        url = self._mcp_url()
        start_time = time.time()

        while time.time() - start_time < timeout:
            if self._mcp_process is not None and self._mcp_process.poll() is not None:
                raise RuntimeError(
                    f"Brave MCP server died during startup (exit code: {self._mcp_process.returncode}). "
                    "Check logs above for details."
                )
            try:
                # trust_env=False: this is a loopback call to our own just-spawned subprocess,
                # never meant to leave the machine. Without it, httpx inherits HTTP_PROXY/
                # HTTPS_PROXY when proxy.enabled=true and routes this through the forward proxy,
                # which rejects it (squidward's Safe_ports ACL only allows 80/443, and our local
                # MCP server binds an arbitrary port) -- confirmed via a real 403. NO_PROXY alone
                # doesn't fix this: httpx's own NO_PROXY parsing doesn't do CIDR-range matching
                # despite its docstring's claim, only exact IPs/"localhost" (confirmed
                # empirically), so an explicit opt-out here is the only reliable fix.
                with httpx.Client(timeout=2.0, trust_env=False) as client:
                    response = client.post(url, json={})
                logger.info(f"Brave MCP server is ready (status: {response.status_code})")
                return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                time.sleep(poll_interval)
            except Exception as e:
                # Other errors might indicate server is up but returned an error - that's ok.
                logger.info(f"Brave MCP server responded with error (server is ready): {e}")
                return

        if self._mcp_process is not None and self._mcp_process.poll() is None:
            self._mcp_process.terminate()
            self._mcp_process.wait(timeout=5)
        raise TimeoutError(f"Brave MCP server did not start within {timeout}s. Check logs above for details.")

    def _stop_local_mcp_server(self) -> None:
        if self._mcp_process is None:
            return
        logger.info(f"Terminating Brave MCP server (PID: {self._mcp_process.pid})")
        self._mcp_process.terminate()
        try:
            self._mcp_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("Brave MCP server did not terminate gracefully, killing...")
            self._mcp_process.kill()
        self._mcp_process = None

    @staticmethod
    def _mcp_http_client_factory(
        headers: Optional[dict] = None,
        timeout: Optional[httpx.Timeout] = None,
        auth: Optional[httpx.Auth] = None,
    ) -> httpx.AsyncClient:
        # trust_env=False: this session talks only to our own just-spawned local MCP server,
        # never meant to leave the machine -- see _wait_for_local_mcp_server_ready's own comment
        # on why this matters and why NO_PROXY alone doesn't fix it for httpx. Reimplements
        # create_mcp_http_client's own kwarg-building (can't just wrap it and mutate the result:
        # httpx.AsyncClient resolves env proxies into its transport mounts once, in __init__ --
        # trust_env is only a read-only property afterwards, setting it post-construction is a
        # no-op for the already-built mounts).
        kwargs: dict = {"trust_env": False}
        if timeout is not None:
            kwargs["timeout"] = timeout
        if headers is not None:
            kwargs["headers"] = headers
        if auth is not None:
            kwargs["auth"] = auth
        return httpx.AsyncClient(**kwargs)

    async def _connect_mcp_session(self) -> None:
        self._mcp_exit_stack = AsyncExitStack()
        read_stream, write_stream, _ = await self._mcp_exit_stack.enter_async_context(
            streamablehttp_client(self._mcp_url(), httpx_client_factory=self._mcp_http_client_factory)
        )
        session = await self._mcp_exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._mcp_session = session
        logger.info(f"Connected to Brave MCP server at {self._mcp_url()}")

    async def _close_mcp_session(self) -> None:
        if self._mcp_exit_stack is not None:
            await self._mcp_exit_stack.aclose()
            self._mcp_exit_stack = None
            self._mcp_session = None

    async def _call_search_tool(self, body: BaseSearchQueryRequest):
        return await self._mcp_session.call_tool(
            "brave_web_search", {"query": body.query, "count": self.config.max_results}
        )

    async def search(self, body: BaseSearchQueryRequest) -> BaseGetSearchQueryResponse:
        try:
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire_lock()
            try:
                result = await self._call_search_tool(body)
            except Exception as e:
                # [CUSTOM-SEARCH-MCP-RECONNECT 2026-11-05] `_mcp_session` is connected once at
                # startup and kept alive for the whole process lifetime (see the module
                # docstring), with no reconnect logic -- confirmed directly against a real job's
                # rollout data that once this one long-lived session breaks (any transport-level
                # exception here), every subsequent search() call fails forever, for the rest of
                # the job. Since we never pinned down the exact exception that kills it, self-heal
                # regardless of cause: tear down the stale session/exit stack and reconnect once,
                # then retry the call exactly once before falling back to the generic error
                # response below. `_close_mcp_session()` must run first -- `_connect_mcp_session()`
                # just overwrites `_mcp_exit_stack` with a fresh `AsyncExitStack()` and would
                # otherwise leak the old streams/process pipes on every reconnect over a long job.
                logger.warning(
                    f"brave_search.search() call_tool failed: {type(e).__name__}: {e} -- "
                    "attempting one MCP session reconnect + retry."
                )
                await self._close_mcp_session()
                await self._connect_mcp_session()
                result = await self._call_search_tool(body)
            text = "\n".join(part.text for part in result.content if hasattr(part, "text"))
            if result.isError:
                # [CUSTOM-SEARCH-OUTAGE-MASK 2026-12-10] Logged: a Brave API outage (every
                # call "fetch failed", steps 261-266 of edge-agenticv3-32node-1e-6) used to
                # show up only in the rollouts.
                logger.error(f"brave_search.search() tool returned an error: {text[:500]}")
                return BaseGetSearchQueryResponse(search_results=f"Error: {text}")
            return BaseGetSearchQueryResponse(search_results=text)
        except Exception as e:
            # This used to fail silently into the response body only -- the agent would see
            # "Error: ..." as if it were a search result, but nothing in our own logs would show
            # it. A connection failure here means we've actually lost internet access,
            # log it more clearly.
            logger.error(f"brave_search.search() failed: {type(e).__name__}: {e}")
            return BaseGetSearchQueryResponse(search_results=f"Error: Unexpected error - {str(e)}")

    async def browse(self, body: BaseGetPageContentRequest) -> BaseGetPageContentResponse:
        # Brave's MCP server exposes no page-fetch tool, so this is unchanged from
        # google_search's browse() -- fetching/cleaning a page is orthogonal to which search
        # backend produced the URL.
        #
        # [CUSTOM-BROWSE-HTTPX-FETCH 2026-11-05] Was trafilatura.fetch_url(body.url) -- its own
        # urllib3-based downloader cannot use our plain HTTP forward proxy under any
        # configuration: confirmed directly on a real air-gapped compute node. trafilatura's
        # PROXY_URL detection (trafilatura/downloads.py) is gated behind
        # `from urllib3.contrib.socks import SOCKSProxyManager` succeeding (silently falls back
        # to None, i.e. no proxy at all, if the optional `pysocks` dependency isn't installed --
        # it isn't, here), and even with pysocks installed, SOCKSProxyManager only understands
        # socks4/socks5 URLs and raises "Unable to determine SOCKS version" against our plain
        # http://squid proxy URL. Fetching with httpx instead sidesteps this entirely --
        # confirmed working end-to-end on the same compute node (real 200s, real extracted
        # content) -- and reuses this module's own existing, already-reasoned exception to the
        # aiohttp mandate (see the module docstring: MCP tool calls, and now this fetch, happen
        # at most a few times per rollout turn, not at the 16k-concurrent-request scale that
        # mandate is about). trafilatura is still used for the network-free HTML-to-text
        # extraction step below, which is the part actually worth keeping it for.
        #
        # [CUSTOM-BROWSE-FIXES 2026-11-27] 70% of browse calls failed in the 2026-11-26 audit:
        # httpx's default User-Agent got 403s (Wikipedia: 370/370), PDFs and text/plain pages
        # came back as "No text found", and non-200 answers as an uninformative "No HTML found".
        # Now: a crawler User-Agent (browser one as fallback), PDF and plain-text extraction in a
        # process pool, the HTTP status in the error, and no requests to loopback/private
        # addresses (see _check_public_url).
        #
        # [CUSTOM-BROWSE-PROXY-DST 2026-11-30] Behind a proxy that refuses non-public destinations
        # (_browse_proxies), every request goes through it, NO_PROXY included, and the proxy checks
        # hostnames; its own refusals and DNS errors come back as the usual "URL not allowed" errors.
        proxies = self._browse_proxies
        if proxies is None:
            client_kwargs: Dict[str, Any] = {}
        else:
            client_kwargs = {
                "trust_env": False,
                "mounts": {f"{scheme}://": _proxy_transport(url) for scheme, url in proxies.items()},
            }

        async def check_request(request: httpx.Request) -> None:
            await _check_public_url(request.url, resolve=proxies is None)

        def refusal(response: httpx.Response) -> Optional[str]:
            return _proxy_refusal(response) if proxies is not None else None

        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=self.config.browse_timeout_sec,
                headers={"User-Agent": self.config.browse_user_agent},
                event_hooks={"request": [check_request]},
                **client_kwargs,
            ) as client:
                response = await client.get(body.url)
                fallback_ua = self.config.browse_fallback_user_agent
                if (
                    fallback_ua
                    and response.status_code in self.config.browse_fallback_statuses
                    and refusal(response) is None
                ):
                    response = await client.get(body.url, headers={"User-Agent": fallback_ua})
            if not response.is_success:
                reason = refusal(response)
                if reason is not None:
                    return BaseGetPageContentResponse(page_content=f"Error: URL not allowed: {reason}")
                return BaseGetPageContentResponse(
                    page_content=f"Error: HTTP {response.status_code} {response.reason_phrase}"
                )
            pool = self._get_extract_pool()
            try:
                text = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        pool,
                        _extract_page_text,
                        response.content,
                        response.headers.get("content-type", ""),
                        response.encoding,
                        self.config.browse_max_pdf_pages,
                    ),
                    timeout=self.config.browse_extract_timeout_sec,
                )
            except TimeoutError:
                # The worker keeps going: the pool is retired, and its workers killed later.
                logger.warning(f"brave_search.browse() text extraction timed out for url={body.url!r}")
                self._retire_extract_pool(pool)
                return BaseGetPageContentResponse(page_content="Error: could not extract the page text in time")
            except BrokenProcessPool:
                # A worker died (e.g. killed for memory): the pool rejects all work from now on.
                logger.error(f"brave_search.browse() extraction pool broke on url={body.url!r}; recreating it")
                if self._extract_pool is pool:
                    self._shutdown_extract_pool()
                return BaseGetPageContentResponse(page_content="Error: could not extract the page text")
            if not text:
                return BaseGetPageContentResponse(page_content="No text found")
            if len(text.split()) > 10000:
                text = text[:5000] + "..." + text[-5000:]
            return BaseGetPageContentResponse(page_content=text)
        except _BlockedURLError as e:
            return BaseGetPageContentResponse(page_content=f"Error: URL not allowed: {e}")
        except httpx.TimeoutException:
            return BaseGetPageContentResponse(
                page_content=f"Error: timed out after {self.config.browse_timeout_sec:g}s"
            )
        except httpx.ProxyError as e:
            reason = _proxy_tunnel_refusal(e, body.url) if proxies is not None else None
            if reason is not None:
                return BaseGetPageContentResponse(page_content=f"Error: URL not allowed: {reason}")
            logger.error(f"brave_search.browse() failed for url={body.url!r}: {type(e).__name__}: {e}")
            return BaseGetPageContentResponse(page_content=f"Error: Unexpected error = {str(e)}")
        except Exception as e:
            # [ADDED 2026-11-04] See the matching comment in search() -- trafilatura.fetch_url
            # is a genuine internet-bound call (through the proxy when enabled), so a failure
            # here is worth a loud log line, not just a string buried in the response body.
            logger.error(f"brave_search.browse() failed for url={body.url!r}: {type(e).__name__}: {e}")
            return BaseGetPageContentResponse(page_content=f"Error: Unexpected error = {str(e)}")

    async def verify(self, body: BraveSearchVerifyRequest) -> BraveSearchVerifyResponse:
        # [CUSTOM-VERIFIER-DISPATCH 2026-11-06] Mirrors ns_tools.app.py's verify() dispatch
        # (resources_servers/ns_tools/app.py) -- the default/box_parser path stays in-process
        # (no self-HTTP-call) since it's this server's own original logic, not a delegation
        # target; any other verifier_type (e.g. equivalence_llm_judge, for wikidata-triplet-qa's
        # free-text answers sharing these same search/browse tools) delegates over HTTP to the
        # resources server registered for it in `verifiers`, exactly like ns_tools delegates to
        # math_with_judge.
        verifier_type = body.verifier_type or self.config.default_verifier
        # [CUSTOM-SEARCH-OUTAGE-MASK 2026-12-10] A zero reward while search was down is masked
        # from training (see _every_search_hit_an_outage). mask_sample is read by NeMo-RL.
        search_outage = _every_search_hit_an_outage(body)

        if verifier_type == self.config.default_verifier:
            # Normalized like the response, so an expected "{C}" or "C " still matches.
            expected_answer = _normalize_option(body.expected_answer)
            response_text = _extract_last_assistant_text(body)
            parsed_option = _normalize_option(box_parser(response_text))
            reward = 1.0 if parsed_option == expected_answer else 0.0
            return BraveSearchVerifyResponse(
                **body.model_dump(),
                reward=reward,
                parsed_option=parsed_option,
                search_outage=search_outage,
                mask_sample=search_outage and reward <= 0.0,
            )

        if verifier_type not in self.config.verifiers:
            raise ValueError(
                f"Unknown verifier: {verifier_type}. Configure it in 'verifiers' or check 'default_verifier'."
            )

        verifier_ref = self.config.verifiers[verifier_type]
        response = await self.server_client.post(
            server_name=verifier_ref.name,
            url_path="/verify",
            json=body.model_dump(),
        )
        result = await response.json()
        if "reward" not in result:
            raise ValueError(f"Verifier did not return 'reward' field. Response: {result}")

        return BraveSearchVerifyResponse(
            **body.model_dump(),
            reward=result["reward"],
            delegated_response=result,
            search_outage=search_outage,
            mask_sample=search_outage and result["reward"] <= 0.0,
        )


if __name__ == "__main__":
    BraveSearchResourcesServer.run_webserver()
