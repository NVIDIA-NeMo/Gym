# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from unittest.mock import MagicMock, Mock

import pytest

from nemo_gym.web import WebTask
from resources_servers.webarena_browser.site_auth import (
    _verify_reddit_login,
    _verify_shopping_login,
    configured_site_replicas,
    configured_site_urls,
    login_sites,
    resolve_site_templates,
    resolve_start_urls,
)


def _task(**updates) -> WebTask:
    values = {
        "benchmark": "webarena",
        "task_id": "0",
        "runtime_profile": "visual_browser",
        "action_profile": "computer_use",
        "sites": ["gitlab", "reddit"],
        "start_urls": ["__GITLAB__/group/project", "__REDDIT__ |AND| __GITLAB_SSH__"],
    }
    values.update(updates)
    return WebTask.model_validate(values)


def test_site_urls_are_resolved_from_task_scoped_environment(monkeypatch) -> None:
    monkeypatch.setenv("WA_GITLAB", "http://sites.test:8023/")
    monkeypatch.setenv("WA_REDDIT", "http://sites.test:9999")
    task = _task()

    urls = configured_site_urls(task)

    assert urls == {
        "gitlab": "http://sites.test:8023",
        "reddit": "http://sites.test:9999",
    }
    assert resolve_start_urls(task, urls) == [
        "http://sites.test:8023/group/project",
        "http://sites.test:9999 |AND| sites.test:2222",
    ]


def test_missing_required_site_url_fails_before_browser_launch(monkeypatch) -> None:
    monkeypatch.delenv("WA_GITLAB", raising=False)
    monkeypatch.setenv("WA_REDDIT", "http://sites.test:9999")

    with pytest.raises(ValueError, match="WA_GITLAB"):
        configured_site_urls(_task())


def test_evaluator_placeholders_require_and_resolve_nested_site_urls(monkeypatch) -> None:
    monkeypatch.setenv("WA_GITLAB", "http://sites.test:8023")
    task = _task(
        sites=[],
        start_urls=[],
        original_metadata={
            "eval": {
                "program_html": [
                    {
                        "url": "__GITLAB__/group/project/-/issues/1",
                        "locator": "document.querySelector('body').innerText",
                    }
                ]
            }
        },
    )

    urls = configured_site_urls(task)
    resolved = resolve_site_templates(task.original_metadata, urls)

    assert urls == {"gitlab": "http://sites.test:8023"}
    assert resolved["eval"]["program_html"][0]["url"] == "http://sites.test:8023/group/project/-/issues/1"


@pytest.mark.parametrize("path", ["/customer/account/", "/customer/account/index/"])
def test_shopping_login_requires_a_visible_authenticated_dashboard(path) -> None:
    page = MagicMock(url="http://sites.test" + path)
    goto = Mock()

    _verify_shopping_login(page, base_url="http://sites.test", goto=goto)

    goto.assert_called_once_with(page, "http://sites.test/customer/account/")
    page.get_by_role.assert_called_once_with("heading", name="My Account", exact=True)
    page.get_by_role.return_value.wait_for.assert_called_once_with(state="visible", timeout=10000)


@pytest.mark.parametrize(
    "url",
    [
        "http://sites.test/customer/account/login/",
        "http://sites.test/",
        "http://other.test/customer/account/",
    ],
)
def test_shopping_login_rejects_a_login_redirect_or_unexpected_page(url) -> None:
    page = MagicMock(url=url)

    with pytest.raises(RuntimeError, match="authenticated account page"):
        _verify_shopping_login(page, base_url="http://sites.test", goto=Mock())

    page.get_by_role.assert_not_called()


def test_shopping_login_does_not_accept_account_url_without_dashboard() -> None:
    page = MagicMock(url="http://sites.test/customer/account/")
    page.get_by_role.return_value.wait_for.side_effect = TimeoutError("dashboard missing")

    with pytest.raises(TimeoutError, match="dashboard missing"):
        _verify_shopping_login(page, base_url="http://sites.test", goto=Mock())


@pytest.mark.parametrize("recover", [True, False])
def test_shopping_failed_auth_uses_bounded_setup_retries_and_closes_pages(monkeypatch, caplog, recover) -> None:
    monkeypatch.setattr("resources_servers.webarena_browser.site_auth.time.sleep", Mock())
    monkeypatch.setenv("WA_SHOPPING_USERNAME", "fixture-user")
    monkeypatch.setenv("WA_SHOPPING_PASSWORD", "fixture-password")
    caplog.set_level(logging.INFO, logger="nemo_gym.resources_servers.webarena_browser")
    pages = [MagicMock(url="http://sites.test/customer/account/login/") for _ in range(3)]
    if recover:
        pages[1].url = "http://sites.test/customer/account/"
    context = Mock()
    context.new_page.side_effect = pages
    task = _task(sites=["shopping"], start_urls=["__SHOPPING__/product.html"])
    original = task.model_dump()

    def run_login():
        login_sites(task, context=context, site_urls={"shopping": "http://sites.test"}, goto=Mock())

    if recover:
        run_login()
    else:
        with pytest.raises(RuntimeError, match="authenticated account page"):
            run_login()

    attempts = 2 if recover else 3
    assert context.new_page.call_count == attempts
    for page in pages[:attempts]:
        page.close.assert_called_once_with()
    for page in pages[attempts:]:
        page.close.assert_not_called()
    assert sum("webarena_site_login_complete" in r.message for r in caplog.records) == int(recover)
    assert sum("webarena_site_login_verified" in r.message for r in caplog.records) == int(recover)
    assert task.model_dump() == original


def test_reddit_login_requires_messages_page_and_visible_username() -> None:
    page = MagicMock(url="http://sites.test:9999/messages")
    goto = Mock()

    _verify_reddit_login(page, base_url="http://sites.test:9999", username="MarvelsGrantMan136", goto=goto)

    goto.assert_called_once_with(page, "http://sites.test:9999/messages")
    page.locator.assert_called_once_with(".site-nav")
    page.locator.return_value.get_by_text.assert_called_once_with("MarvelsGrantMan136", exact=False)
    page.locator.return_value.get_by_text.return_value.first.wait_for.assert_called_once_with(
        state="visible", timeout=10000
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://sites.test:9999/login",
        "http://sites.test:9999/",
        "http://other.test:9999/messages",
    ],
)
def test_reddit_login_rejects_login_redirect_or_unexpected_page(url) -> None:
    page = MagicMock(url=url)

    with pytest.raises(RuntimeError, match="authenticated messages page"):
        _verify_reddit_login(page, base_url="http://sites.test:9999", username="MarvelsGrantMan136", goto=Mock())

    page.locator.assert_not_called()


def test_reddit_login_does_not_accept_messages_url_without_username_nav() -> None:
    page = MagicMock(url="http://sites.test:9999/messages")
    page.locator.return_value.get_by_text.return_value.first.wait_for.side_effect = TimeoutError("nav missing")

    with pytest.raises(TimeoutError, match="nav missing"):
        _verify_reddit_login(page, base_url="http://sites.test:9999", username="MarvelsGrantMan136", goto=Mock())


@pytest.mark.parametrize("recover", [True, False])
def test_reddit_failed_auth_uses_bounded_setup_retries_and_closes_pages(monkeypatch, caplog, recover) -> None:
    monkeypatch.setattr("resources_servers.webarena_browser.site_auth.time.sleep", Mock())
    monkeypatch.setenv("WA_REDDIT_USERNAME", "fixture-reddit-user")
    monkeypatch.setenv("WA_REDDIT_PASSWORD", "fixture-password")
    caplog.set_level(logging.INFO, logger="nemo_gym.resources_servers.webarena_browser")
    pages = [MagicMock(url="http://sites.test:9999/login") for _ in range(3)]
    if recover:
        pages[1].url = "http://sites.test:9999/messages"
    context = Mock()
    context.new_page.side_effect = pages
    task = _task(sites=["reddit"], start_urls=["__REDDIT__"])
    original = task.model_dump()

    def run_login():
        login_sites(task, context=context, site_urls={"reddit": "http://sites.test:9999"}, goto=Mock())

    if recover:
        run_login()
    else:
        with pytest.raises(RuntimeError, match="authenticated messages page"):
            run_login()

    attempts = 2 if recover else 3
    assert context.new_page.call_count == attempts
    for page in pages[:attempts]:
        page.close.assert_called_once_with()
    for page in pages[attempts:]:
        page.close.assert_not_called()
    assert sum("webarena_site_login_complete" in r.message for r in caplog.records) == int(recover)
    assert sum("webarena_site_login_verified" in r.message for r in caplog.records) == int(recover)
    assert task.model_dump() == original


def test_configured_site_replicas_and_per_session_url_overrides(monkeypatch) -> None:
    monkeypatch.setenv("WA_SHOPPING", "http://sites.test:7770")
    monkeypatch.setenv("WA_SHOPPING_REPLICAS", "http://sites.test:7770/, http://sites.test:7771/")
    monkeypatch.setenv("WA_REDDIT", "http://sites.test:9999")

    assert configured_site_replicas() == {
        "shopping": ["http://sites.test:7770", "http://sites.test:7771"],
    }
    assert configured_site_replicas({"shopping": ["http://override.test:8000/"]}) == {
        "shopping": ["http://override.test:8000"],
    }

    task = _task(
        sites=["shopping", "reddit"],
        start_urls=["__SHOPPING__/cart", "__REDDIT__"],
        task_kwargs={"site_url_overrides": {"shopping": "http://sites.test:7771/"}},
    )
    urls = configured_site_urls(task)
    assert urls == {"shopping": "http://sites.test:7771", "reddit": "http://sites.test:9999"}
    assert resolve_start_urls(task, urls) == ["http://sites.test:7771/cart", "http://sites.test:9999"]


def test_scoped_site_env_temporarily_binds_replica_urls_and_restores(monkeypatch) -> None:
    import os

    from resources_servers.webarena_browser.evaluators import _scoped_site_env

    monkeypatch.setenv("WA_SHOPPING", "http://sites.test:7770")
    monkeypatch.delenv("WA_REDDIT", raising=False)
    with _scoped_site_env({"shopping": "http://sites.test:7775", "reddit": "http://sites.test:10000"}):
        assert os.environ["WA_SHOPPING"] == "http://sites.test:7775"
        assert os.environ["WA_REDDIT"] == "http://sites.test:10000"
    assert os.environ["WA_SHOPPING"] == "http://sites.test:7770"
    assert "WA_REDDIT" not in os.environ


def test_webarena_driver_aborts_external_hosts_and_allows_local_sites(tmp_path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from nemo_gym.web import BrowserSessionHandle, WebArtifactStore
    from resources_servers.webarena_browser.backend import WebArenaBrowserDriver
    from resources_servers.webarena_browser.config import WebArenaBrowserResourcesServerConfig

    cfg = WebArenaBrowserResourcesServerConfig(
        name="webarena-browser",
        host="localhost",
        port=8010,
        entrypoint="app.py",
        domain="agent",
        headless=False,
        block_external_hosts=True,
    )
    driver = WebArenaBrowserDriver(
        cfg,
        "s-ext",
        WebArtifactStore(tmp_path),
        BrowserSessionHandle(session_id="s-ext", provider_name="local_process", owner_pid=1),
    )
    registered = {}

    class _Ctx:
        def route(self, pattern, handler):
            registered[pattern] = handler

    driver._context = _Ctx()
    driver._install_external_host_blocker({"reddit": "http://127.0.0.1:10000"})
    handler = registered["**/*"]

    local_route = SimpleNamespace(
        request=SimpleNamespace(url="http://127.0.0.1:10000/f/memes"), abort=Mock(), continue_=Mock()
    )
    handler(local_route)
    local_route.continue_.assert_called_once()
    local_route.abort.assert_not_called()

    ext_route = SimpleNamespace(
        request=SimpleNamespace(url="https://imgur.com/a/deadlink"), abort=Mock(), continue_=Mock()
    )
    handler(ext_route)
    ext_route.abort.assert_called_once_with("connectionrefused")
    ext_route.continue_.assert_not_called()


def test_visualwebarena_lambda_locator_missing_dom_element_returns_none_not_infra_error() -> None:
    from resources_servers.webarena_browser.reference_evaluation.visualwebarena_evaluation import _select_content_sync

    class _NullSelectorPage:
        def evaluate(self, _expr: str):
            raise RuntimeError("Page.evaluate: TypeError: Cannot read properties of null (reading 'outerText')")

    class _BrokenBrowserPage:
        def evaluate(self, _expr: str):
            raise RuntimeError("TargetClosedError: Target page, context or browser has been closed")

    target = {"locator": "lambda:(() => document.querySelector('#missing').outerText)()"}
    assert _select_content_sync(target, _NullSelectorPage()) is None
    with pytest.raises(RuntimeError, match="TargetClosedError"):
        _select_content_sync(target, _BrokenBrowserPage())


def test_after_start_navigation_waits_for_networkidle_best_effort(monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import resources_servers.webarena_browser.backend as backend_mod
    from resources_servers.webarena_browser.backend import WebArenaBrowserDriver

    monkeypatch.setattr(backend_mod.time, "sleep", lambda _s: None)
    driver = object.__new__(WebArenaBrowserDriver)
    page = SimpleNamespace(wait_for_load_state=Mock(), bring_to_front=Mock())
    driver._after_start_navigation(page, "http://127.0.0.1:7770/")
    page.wait_for_load_state.assert_called_once_with("networkidle", timeout=5000)
    page.bring_to_front.assert_called_once()

    slow_page = SimpleNamespace(
        wait_for_load_state=Mock(side_effect=TimeoutError("still polling")),
        bring_to_front=Mock(),
    )
    driver._after_start_navigation(slow_page, "http://127.0.0.1:7770/")
    slow_page.bring_to_front.assert_called_once()
