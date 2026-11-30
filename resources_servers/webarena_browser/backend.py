# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""WebArena site policy for the shared headed visual-browser driver."""

from __future__ import annotations

import logging
import os
import time
from typing import Any
from urllib.parse import urlparse

from nemo_gym.web import (
    NAVIGATION_WAIT_UNTIL,
    RESET_WAIT_UNTIL,
    TRANSPORT,
    BrowserSessionHandle,
    ComposedWebBackend,
    RemoteWebBackend,
    VisualBrowserDriver,
    VisualBrowserEvaluationContext,
    WebArtifactStore,
    WebTask,
    is_retryable_navigation_transport_error,
)
from nemo_gym.web.visual_browser import _paste_unicode, _type_browser_text, _url_origin
from resources_servers.webarena_browser.config import WebArenaBrowserResourcesServerConfig
from resources_servers.webarena_browser.site_auth import (
    SITE_URL_ENVS,
    configured_site_replicas,
    configured_site_urls,
    login_sites,
    resolve_start_urls,
)


LOG = logging.getLogger("nemo_gym.resources_servers.webarena_browser")

# WebArena policy-driven navigation keeps the existing bounded transport
# recovery, while initial local-site setup additionally retries any Playwright
# failure because containers can still be settling after a reset.
NAVIGATION_RETRY_DELAYS_S = (4.0, 4.0, 4.0, 8.0)
LOCAL_SETUP_RETRY_DELAYS_S = (1.0, 2.0)


class WebArenaBrowserDriver(VisualBrowserDriver):
    """Shared visual browser specialized for local WebArena sites."""

    config: WebArenaBrowserResourcesServerConfig

    def _navigation_retry_delays(self) -> tuple[float, ...]:
        return NAVIGATION_RETRY_DELAYS_S

    def _should_retry_navigation(self, exc: Exception) -> bool:
        return is_retryable_navigation_transport_error(exc)

    def _allowed_local_hosts(self, site_urls: dict[str, str]) -> frozenset[str]:
        hosts = {"127.0.0.1", "localhost", "::1"}
        candidates = list(site_urls.values())
        for env_name in SITE_URL_ENVS.values():
            val = os.environ.get(env_name, "").strip()
            if val:
                candidates.append(val)
        for urls in configured_site_replicas(self.config.site_replicas).values():
            candidates.extend(urls)
        for url in candidates:
            host = (urlparse(url).hostname or "").strip().lower()
            if host:
                hosts.add(host)
        return frozenset(hosts)

    def _install_external_host_blocker(self, site_urls: dict[str, str]) -> None:
        if not self.config.block_external_hosts or self._context is None:
            return
        route_fn = getattr(self._context, "route", None)
        if not callable(route_fn):
            return
        allowed = self._allowed_local_hosts(site_urls)

        def _handle(route: Any) -> None:
            parsed = urlparse(str(route.request.url))
            if parsed.scheme in {"http", "https"}:
                host = (parsed.hostname or "").strip().lower()
                if host and host not in allowed:
                    route.abort("connectionrefused")
                    return
            route.continue_()

        route_fn("**/*", _handle)

    def _prepare_task(self, task: WebTask) -> list[str]:
        site_urls = configured_site_urls(task)
        self._install_external_host_blocker(site_urls)
        login_sites(
            task,
            context=self._context,
            site_urls=site_urls,
            goto=lambda page, url: self._goto(page, url, wait_until=RESET_WAIT_UNTIL),
        )
        return resolve_start_urls(task, site_urls)

    def _after_start_navigation(self, page: Any, url: str) -> None:
        del url
        wait_for_load_state = getattr(page, "wait_for_load_state", None)
        if callable(wait_for_load_state):
            try:
                wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
        time.sleep(1)
        page.bring_to_front()

    def _reset_metadata(self) -> dict[str, Any]:
        return {"site_login_enabled": True}

    def _goto_task_start(self, page: Any, url: str) -> Any:
        attempts = len(LOCAL_SETUP_RETRY_DELAYS_S) + 1
        for attempt in range(1, attempts + 1):
            try:
                return self._goto(page, url, wait_until=RESET_WAIT_UNTIL)
            except Exception as exc:
                if attempt >= attempts:
                    raise
                delay_seconds = LOCAL_SETUP_RETRY_DELAYS_S[attempt - 1]
                LOG.warning(
                    "event=webarena_site_setup_retry session=%s task=%s origin=%s "
                    "attempt=%d/%d error_type=%s sleep_seconds=%.1f",
                    self.session_id,
                    self._task.task_id if self._task is not None else "unknown",
                    _url_origin(url),
                    attempt,
                    attempts,
                    type(exc).__name__,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
        raise RuntimeError("local site setup retry loop exited without a result")


def webarena_backend_factory(
    config: WebArenaBrowserResourcesServerConfig,
    session_id: str,
    artifacts: WebArtifactStore,
    browser_lease: BrowserSessionHandle,
):
    """Run site setup and evaluation in the process owning the browser lease."""

    if browser_lease.transport == TRANSPORT:
        return RemoteWebBackend(
            handle=browser_lease,
            config=config,
            session_id=session_id,
            backend_factory="resources_servers.webarena_browser.backend:webarena_backend_factory",
        )

    from resources_servers.webarena_browser.evaluators import WebArenaTaskEvaluator

    return ComposedWebBackend(
        WebArenaBrowserDriver(config, session_id, artifacts, browser_lease),
        WebArenaTaskEvaluator(config=config),
    )


__all__ = [
    "LOCAL_SETUP_RETRY_DELAYS_S",
    "NAVIGATION_RETRY_DELAYS_S",
    "NAVIGATION_WAIT_UNTIL",
    "VisualBrowserEvaluationContext",
    "WebArenaBrowserDriver",
    "_paste_unicode",
    "_type_browser_text",
    "webarena_backend_factory",
]
