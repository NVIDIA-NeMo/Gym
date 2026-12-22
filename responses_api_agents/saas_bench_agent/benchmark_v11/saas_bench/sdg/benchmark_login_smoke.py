# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/sdg/benchmark_login_smoke.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/sdg/benchmark_login_smoke.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Redacted login smoke test using only benchmark credential blocks.

This utility deliberately reads only the ``Login Credentials`` section of task
descriptions.  It never opens verifier code, task requirements, evaluator
configuration, or trajectories.  Credential values remain in process memory
and are excluded from the JSON output, screenshots, and log messages.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


_LOGIN_BLOCK = re.compile(r"(?ims)^\*\*Login Credentials:\*\*\s*(.*?)(?=^\*\*[^\n]+\*\*|\Z)")
_CREDENTIAL_LINE = re.compile(r"(?m)^\s*-\s*([^:]+):\s*(\S.*)\s*$")
_ALIASES = {"hrms": {"hrms", "frappe-hrms"}, "roundcubemail": {"roundcubemail", "roundcube"}}


@dataclass(frozen=True)
class Credential:
    kind: str
    username: str | None = None
    password: str | None = None
    access_code: str | None = None


def _names(app: str) -> set[str]:
    return {app.lower(), *_ALIASES.get(app, set())}


def credentials_from_descriptions(*, app: str, tasks_root: Path) -> list[Credential]:
    """Extract only credentials for ``app`` from benchmark descriptions.

    Values are returned to the caller but must never be serialized.  The
    supported formats are ``user / password`` and ``accessAuthCode=value``.
    """
    values: list[Credential] = []
    seen: set[tuple[str, str | None, str | None, str | None]] = set()
    for description in sorted(tasks_root.glob("*/*/*/description.md")):
        text = description.read_text(encoding="utf-8", errors="replace")
        match = _LOGIN_BLOCK.search(text)
        if not match:
            continue
        for name, raw in _CREDENTIAL_LINE.findall(match.group(1)):
            if name.strip().lower() not in _names(app):
                continue
            if raw.startswith("accessAuthCode="):
                item = Credential(kind="access_code", access_code=raw.split("=", 1)[1])
            elif " / " in raw:
                username, password = raw.split(" / ", 1)
                item = Credential(kind="username_password", username=username, password=password)
            else:
                # Some browser services (for example code editors) accept a
                # password-only login.  Keep the exact value private.
                item = Credential(kind="password_only", password=raw)
            fingerprint = (item.kind, item.username, item.password, item.access_code)
            if fingerprint not in seen:
                seen.add(fingerprint)
                values.append(item)
    return values


def _safe_url(url: str) -> str:
    """Drop query and fragment in case a service embeds a token there."""
    return url.split("?", 1)[0].split("#", 1)[0]


def _visible(locator) -> list:
    """Return only interactable fields.

    Several app bundles retain hidden sign-up/reset forms in the DOM.  Filling
    the first matching input can therefore fail even when the visible login
    form is valid.  Visibility is a UI property, not credential information.
    """
    result = []
    for item in locator.all():
        try:
            if item.is_visible():
                result.append(item)
        except Exception:
            continue
    return result


def _text_inputs(page) -> list:
    """Return visible identity fields, preferring an explicitly named login field.

    Some applications render a global search box before their login form.  A
    positional ``input[type=text]`` selection would type the credential into
    that unrelated control.  Only control metadata is used for ordering; the
    values remain untouched outside the browser fill operation.
    """
    fields = [
        item
        for item in _visible(page.locator("input"))
        if item.get_attribute("type") in {None, "", "text", "email", "username"}
    ]

    def rank(item) -> tuple[int, int]:
        metadata = " ".join(
            filter(
                None,
                [
                    item.get_attribute("type"),
                    item.get_attribute("name"),
                    item.get_attribute("id"),
                    item.get_attribute("autocomplete"),
                    item.get_attribute("aria-label"),
                    item.get_attribute("placeholder"),
                ],
            )
        ).lower()
        identity_hint = any(word in metadata for word in ("username", "email", "user-name", "login"))
        email_type = item.get_attribute("type") == "email"
        return (0 if identity_hint else 1, 0 if email_type else 1)

    return sorted(fields, key=rank)


def _submit(page, *, password_field=None) -> bool:
    """Submit the credential form containing ``password_field`` when known.

    A SaaS application may expose a navigation-level "Log in" link or other
    visible buttons alongside the actual form.  Prefer the password field's
    owning form so a successful click is evidence about the supplied form,
    rather than a generic navigation action.  The fallback remains for apps
    whose login controls are not represented by a HTML ``form`` element.
    """
    candidates = []
    if password_field is not None:
        try:
            form = password_field.locator("xpath=ancestor::form[1]")
            if form.count():
                candidates = _visible(form.locator("button, input[type=submit]"))
        except Exception:
            # This is purely a selector preference.  Never expose browser
            # exception details, which may contain values typed into a form.
            candidates = []
    if not candidates:
        candidates = _visible(page.locator("button, input[type=submit]"))
    for item in candidates:
        try:
            label = (
                (
                    (
                        item.inner_text()
                        if item.evaluate("e => e.tagName === 'BUTTON'")
                        else item.get_attribute("value")
                    )
                    or ""
                )
                .strip()
                .lower()
            )
            if any(word in label for word in ("log in", "login", "sign in", "continue", "submit", "unlock")):
                item.click(timeout=5000)
                return True
        except Exception:
            continue
    try:
        page.locator("input[type=password]").first.press("Enter", timeout=3000)
        return True
    except Exception:
        return False


def _login_surface(page) -> dict[str, object]:
    """Return redacted, structural diagnostics for a rendered login page.

    This is deliberately limited to element counts and HTML control metadata.
    It must never return input values, page text, cookies, or network URLs.
    The structure is useful when a generic form filler selects the wrong
    visible control or a service changes its login form.
    """
    inputs: list[dict[str, str | None]] = []
    for item in _visible(page.locator("input")):
        inputs.append(
            {
                "type": item.get_attribute("type"),
                "name": item.get_attribute("name"),
                "id": item.get_attribute("id"),
                "autocomplete": item.get_attribute("autocomplete"),
            }
        )
    return {
        "visible_input_count": len(inputs),
        "visible_password_count": len(_visible(page.locator("input[type=password]"))),
        "inputs": inputs,
        "visible_submit_control_count": len(_visible(page.locator("button, input[type=submit]"))),
    }


def _authenticated(page, *, login_url: str, app=None) -> bool:
    """Check browser-authenticated state without examining page content."""
    if _visible(page.locator("input[type=password]")):
        return False
    if app == "twenty":
        return bool(
            page.locator('a[href="/settings/profile"]').count() and page.locator('a[href="/objects/people"]').count()
        )
    if app == "roundcubemail":
        return bool(
            page.locator("#mailsearchform").count()
            and page.locator("#messagelist, #mailboxlist, #messagelistcontainer").count()
        )
    if app == "code-server":
        return bool(page.locator(".monaco-workbench").count())
    if app == "openemr":
        # The login document briefly hides its form during failed submissions.
        # Require the actual authenticated main UI, never that transient gap.
        return "/interface/main/" in page.url and bool(page.locator("#framesDisplay, #mainMenu, #logout_link").count())
    return _safe_url(page.url) != _safe_url(login_url)


def _try_login(page, credential: Credential, *, app=None) -> tuple[bool, str]:
    passwords = _visible(page.locator("input[type=password]"))
    if not passwords:
        return False, "no_password_field"
    password = credential.password or credential.access_code
    if not password:
        return False, "unsupported_credential_shape"
    texts = _text_inputs(page)
    stage = "fill"
    try:
        # A benchmark credential can be expressed as user/password even when
        # the target app is configured as password-only (notably code-server).
        # In that case the username is intentionally not treated as a failure.
        if credential.username and texts:
            texts[0].fill(credential.username, timeout=5000)
        passwords[0].fill(password, timeout=5000)
        stage = "submit"
        login_url = page.url
        if not _submit(page, password_field=passwords[0]):
            return False, "no_submit_control"
        stage = "wait"
        # OpenProject can take several seconds to complete a server-side
        # session redirect on a cold isolated stack.  Two seconds made a
        # successful submission indistinguishable from an invalid credential.
        stable = 0
        for _ in range(15):
            page.wait_for_timeout(1000)
            stable = stable + 1 if _authenticated(page, login_url=login_url, app=app) else 0
            if stable >= 3:
                return True, "authenticated_after_submit"
    except Exception as exc:
        # Exception classes are safe diagnostics and make an infrastructure
        # failure distinguishable from a rejected credential.  Never emit the
        # exception message because browsers may echo form values in it.
        return False, "browser_interaction_error:%s:%s" % (stage, type(exc).__name__)
    # A password field disappearing, or a redirect out of the login route, is
    # a stable, credential-independent signal.  Do not inspect text: a page
    # may echo submitted identity values in its error message.
    if _authenticated(page, login_url=page.url, app=app):
        return True, "authenticated_after_submit"
    return False, "password_field_remains"


def _open_login_page(page, base_url: str, *, attempts: int = 4) -> tuple[bool, str]:
    """Open an app after a bounded post-readiness stability check.

    A single successful HTTP probe establishes only that the publish forwarder
    happened to be listening once.  On rootless Podman a just-started service
    can briefly re-exec its web process or replace the slirp forwarder.  Retry
    only navigation failures here: this is an infrastructure gate, never a
    credential retry, and its diagnostics contain no browser exception text.
    """
    for attempt in range(1, max(1, attempts) + 1):
        try:
            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1000)
            return True, "opened"
        except Exception as exc:  # Playwright errors may include URL details.
            last = type(exc).__name__
            if attempt < attempts:
                page.wait_for_timeout(1500)
    return False, "browser_navigation_unstable:%s" % last


def smoke(
    *,
    app: str,
    base_url: str,
    tasks_root: Path,
    output: Path,
    credentials_override=None,
    private_diagnostics_path=None,
) -> dict:
    if output.exists():
        raise FileExistsError("refusing to overwrite login-smoke output: %s" % output)
    credentials = (
        credentials_override
        if credentials_override is not None
        else credentials_from_descriptions(app=app, tasks_root=tasks_root)
    )
    result = {
        "schema_version": "saas_sdg_benchmark_login_smoke_v1",
        "app": app,
        "credential_source": "runtime_bootstrap"
        if credentials_override is not None
        else "benchmark_description_login_blocks_only",
        "credential_candidate_count": len(credentials),
        "credential_kinds": sorted({item.kind for item in credentials}),
        "credential_values_persisted": False,
        "benchmark_task_requirements_read": False,
        "benchmark_verifier_code_read": False,
        "base_url": _safe_url(base_url),
    }
    login_paths = {
        "mattermost": "/login",
        "pretix": "/control/login",
        "openemr": "/interface/login/login.php?site=default",
        "mediacms": "/accounts/login/",
    }
    login_url = base_url.rstrip("/") + login_paths.get(app, "")
    if not credentials:
        result.update({"outcome": "inconclusive", "reason": "no_benchmark_credential_block_for_app"})
    else:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                try:
                    opened, open_reason = _open_login_page(page, login_url)
                    if not opened:
                        result.update({"outcome": "inconclusive", "reason": open_reason})
                        return _write_result(output, result)
                    entry_links = {"e-label": "Administration Dashboard", "opnform": "Login"}
                    if app in entry_links and not _visible(page.locator("input[type=password]")):
                        link = page.get_by_role("link", name=entry_links[app], exact=True)
                        if link.count():
                            link.first.click(timeout=8000)
                    if app == "mattermost":
                        from saas_bench.sdg.agent_exploration import _prepare_mattermost_browser_entry

                        _prepare_mattermost_browser_entry(page, app_url=base_url)
                    try:
                        page.locator("input[type=password]").first.wait_for(state="visible", timeout=15000)
                    except Exception:
                        pass
                    before_password_count = page.locator("input[type=password]").count()
                    result.update(
                        {
                            "title_before": page.title()[:200],
                            "url_before": _safe_url(page.url),
                            "password_field_count_before": before_password_count,
                            "login_surface_before": _login_surface(page),
                        }
                    )
                    if before_password_count == 0:
                        if app == "twenty" and _authenticated(page, login_url=login_url, app=app):
                            result.update(
                                {"outcome": "authenticated", "reason": "authenticated_application_navigation_observed"}
                            )
                        else:
                            result.update(
                                {"outcome": "not_required_or_already_authenticated", "reason": "no_password_field"}
                            )
                    else:
                        attempts = []
                        success = False
                        for credential in credentials[:3]:
                            ok, reason = _try_login(page, credential, app=app)
                            attempts.append({"credential_kind": credential.kind, "result": reason})
                            if ok:
                                success = True
                                break
                            opened, open_reason = _open_login_page(page, login_url)
                            if not opened:
                                result.update({"outcome": "inconclusive", "reason": open_reason})
                                return _write_result(output, result)
                        result.update(
                            {
                                "attempt_count": len(attempts),
                                "attempts": attempts,
                                "title_after": page.title()[:200],
                                "url_after": _safe_url(page.url),
                                "password_field_count_after": page.locator("input[type=password]").count(),
                                "login_surface_after": _login_surface(page),
                                "outcome": "authenticated" if success else "login_failed",
                            }
                        )
                except Exception as exc:
                    # Fresh-stack startup can race a browser connection even
                    # after the HTTP readiness probe succeeds. This is not a
                    # credential failure, so retain a redacted diagnostic and
                    # let the job complete with an inconclusive outcome.
                    result.update(
                        {"outcome": "inconclusive", "reason": "browser_navigation_error:%s" % type(exc).__name__}
                    )
                if private_diagnostics_path is not None:
                    from saas_bench.v5_exploration_guided.models import redact

                    secrets = [v for c in credentials for v in [c.username, c.password, c.access_code] if v]
                    private = Path(private_diagnostics_path)
                    private.write_text(
                        json.dumps(
                            redact(
                                {
                                    "body_text": page.locator("body").inner_text(timeout=5000),
                                    "frame_count": len(page.frames),
                                },
                                secrets,
                            )
                        )
                    )
                    private.chmod(0o600)
                page.close()
            finally:
                browser.close()
    return _write_result(output, result)


def _write_result(output: Path, result: dict) -> dict:
    """Persist the deliberately redacted result, including early outcomes."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a redacted benchmark-credential login smoke against one isolated app."
    )
    parser.add_argument("--app", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--tasks-root", type=Path, default=Path("tasks"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = smoke(**vars(args))
    print(json.dumps({"app": result["app"], "outcome": result["outcome"], "output": str(args.output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
