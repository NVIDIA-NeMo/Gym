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

import contextlib
import http.client
import logging
import os
import platform
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import NoReturn


LOG = logging.getLogger(__name__)

_INSTALL_URL = "https://app.primeintellect.ai/prime-agent/install.sh"
_INSTALL_HOST = (urllib.parse.urlsplit(_INSTALL_URL).hostname or "").lower()
_KNOWN_RELEASE_HOST = "pub-728493de92a943e2a9b2d17b4719f318.r2.dev"
_OBJECT_STORE_HOST_SUFFIXES = (".r2.dev", ".r2.cloudflarestorage.com", ".s3.amazonaws.com")
_NODE_VERSION = "22.15.0"
_NODE_ARCH = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"
_NODE_DIST_URL = f"https://nodejs.org/dist/v{_NODE_VERSION}/node-v{_NODE_VERSION}-linux-{_NODE_ARCH}.tar.xz"
_LOCAL_PREFIX = Path(__file__).parent / ".prime_agent_node"
_VENDOR_BLOCK_MARKERS = (
    "website filtered",
    "blocked.dnsfilter.com",
    "dnsfilter",
)
_BLOCK_PAGE_HOST_SUFFIXES = ("dnsfilter.com",)
_CHECKSUM_ERROR_MARKER = "expected one valid checksum"
_HTTP_451_RE = re.compile(r"(?i)\b(?:http(?:/\d(?:\.\d)?)?\s+|status[:=\s]+|returned error:\s*)451\b")
_NON_FILTER_HTTP_ERROR_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:http(?:/\d(?:\.\d)?)?\s+|status[:=\s]+|returned error:\s*)(?:4(?!51\b)\d{2}|5\d{2})\b"
    r"|\b(?:4(?!51\b)\d{2}|5\d{2})\s+(?:bad request|unauthorized|forbidden|access denied|not found|too many requests"
    r"|internal server error|bad gateway|service unavailable|gateway time-?out)\b"
    r")"
)
_HTML_START_RE = re.compile(r"(?i)(?:<!doctype\s+html\b|<html\b|<head\b|<body\b)")
_HTML_LINE_RE = re.compile(r"(?im)^\s*(?:<!doctype\s+html\b|<html\b)")
_HTML_CONTENT_TYPE_RE = re.compile(r"(?i)\bcontent-type\s*:\s*(?:text/html|application/xhtml\+xml)\b")
_RAW_URL_RE = re.compile(r"https?://[^\s'\"<>)\]`\}]+")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_DETERMINISTIC_DNS_ERRNOS = frozenset(
    errno for errno in (socket.EAI_NONAME, getattr(socket, "EAI_NODATA", None)) if errno is not None
)
_PROBE_TIMEOUT_SECONDS = 5
_PROBE_MAX_BYTES = 8192
_MAX_PROBE_TARGETS = 3
_SCRIPT_INSPECT_MAX_BYTES = 1024 * 1024
_LOG_OUTPUT_TAIL_CHARS = 2000
_PREINSTALL_HINT = (
    "To bypass the remote installer, preinstall the configured 'prime-agent' binary "
    "on PATH or at ~/.local/bin/prime-agent."
)


class PrimeAgentInstallerBlockedError(RuntimeError):
    """Raised when the Prime Agent installer fails due to DNS/web filtering."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents urllib from following redirects to arbitrary hosts or schemes."""

    def http_error_302(self, req, fp, code, msg, headers):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _npm_global_bin(npm_bin: str) -> str | None:
    prefix = subprocess.run([npm_bin, "prefix", "-g"], capture_output=True, text=True).stdout.strip()
    return str(Path(prefix) / "bin") if prefix else None


def _install_node_locally() -> Path:
    node_bin = _LOCAL_PREFIX / "bin" / "node"
    if node_bin.is_file():
        return _LOCAL_PREFIX / "bin"

    _LOCAL_PREFIX.mkdir(parents=True, exist_ok=True)
    tarball = _LOCAL_PREFIX / "node.tar.xz"
    LOG.info("downloading Node.js %s", _NODE_VERSION)
    urllib.request.urlretrieve(_NODE_DIST_URL, tarball)  # noqa: S310

    with tarfile.open(tarball, "r:xz") as archive:
        archive.extractall(_LOCAL_PREFIX, filter="data")

    nested = next(path for path in _LOCAL_PREFIX.iterdir() if path.is_dir() and path.name.startswith("node-"))
    for item in nested.iterdir():
        item.rename(_LOCAL_PREFIX / item.name)
    nested.rmdir()
    tarball.unlink(missing_ok=True)
    return _LOCAL_PREFIX / "bin"


def _is_html_content_type(content_type: str) -> bool:
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type in {"text/html", "application/xhtml+xml"}


def _skip_ws_and_bom(text: str, pos: int) -> int:
    end = len(text)
    while pos < end and (text[pos].isspace() or text[pos] == "\ufeff"):
        pos += 1
    return pos


def _is_html_document(text: str) -> bool:
    pos = _skip_ws_and_bom(text, 0)
    length = len(text)
    while pos < length:
        if text.startswith("<?xml", pos):
            end = text.find("?>", pos + 5)
            if end == -1:
                break
            pos = _skip_ws_and_bom(text, end + 2)
        elif text.startswith("<!--", pos):
            end = text.find("-->", pos + 4)
            if end == -1:
                break
            pos = _skip_ws_and_bom(text, end + 3)
        else:
            break
    return bool(_HTML_START_RE.match(text, pos))


def _find_vendor_block_marker(text: str) -> str | None:
    lowered = text.lower()
    for marker in _VENDOR_BLOCK_MARKERS:
        if marker in lowered:
            return marker
    return None


def _detect_output_block_reason(output: str) -> str | None:
    marker = _find_vendor_block_marker(output)
    if marker:
        return f"DNS/web filter block page ({marker!r})"
    if _HTTP_451_RE.search(output):
        return "HTTP 451 blocked response"
    if _NON_FILTER_HTTP_ERROR_RE.search(output):
        return None
    if _HTML_CONTENT_TYPE_RE.search(output):
        return "unexpected HTML Content-Type response"
    if _is_html_document(output) or (_CHECKSUM_ERROR_MARKER in output.lower() and _HTML_LINE_RE.search(output)):
        return "unexpected HTML document instead of release artifact"
    return None


def _is_block_page_host(hostname: str) -> bool:
    normalized = hostname.removesuffix(".")
    return any(normalized == suffix or normalized.endswith(f".{suffix}") for suffix in _BLOCK_PAGE_HOST_SUFFIXES)


def _is_object_store_host(hostname: str) -> bool:
    return hostname == _KNOWN_RELEASE_HOST or hostname.endswith(_OBJECT_STORE_HOST_SUFFIXES)


def _is_valid_release_hostname(hostname: str) -> bool:
    if not hostname or len(hostname) > 253:
        return False
    if not _is_object_store_host(hostname):
        return False
    return all(_DNS_LABEL_RE.match(label) for label in hostname.split("."))


def _parse_probe_target(raw_url: str) -> tuple[str, str] | None:
    cleaned = raw_url.rstrip(".,;:)`}")
    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme != "https":
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port not in (None, 443):
        return None
    hostname = (parsed.hostname or "").lower()
    if not _is_valid_release_hostname(hostname):
        return None
    path = "/" if (not parsed.path or "$" in parsed.path) else parsed.path
    return (f"https://{hostname}{path}", hostname)


def _extract_probe_targets(output: str, script_text: str, version: str | None) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    seen: set[str] = set()
    clean_version = version.removeprefix("v") if version else None

    for text in (output, script_text):
        for raw_url in _RAW_URL_RE.findall(text):
            target = _parse_probe_target(raw_url)
            if target is None:
                continue
            url, hostname = target
            if clean_version and hostname == _KNOWN_RELEASE_HOST and urllib.parse.urlsplit(url).path == "/":
                quoted_version = urllib.parse.quote(clean_version, safe="")
                url = f"https://{_KNOWN_RELEASE_HOST}/releases/v{quoted_version}/SHA256SUMS"
            if url in seen:
                continue
            seen.add(url)
            targets.append((url, hostname))

    known_targets = [item for item in targets if item[1] == _KNOWN_RELEASE_HOST]
    if known_targets:
        return known_targets[:_MAX_PROBE_TARGETS]
    return targets[:_MAX_PROBE_TARGETS]


def _select_blamed_host(output: str, script_text: str) -> str | None:
    targets = _extract_probe_targets(output, script_text, None)
    return targets[0][1] if targets else None


def _probe_release_target(url: str, *, allow_generic_html: bool) -> str | None:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nemo-gym-prime-agent-setup"})  # noqa: S310
        with opener.open(req, timeout=_PROBE_TIMEOUT_SECONDS) as resp:  # noqa: S310
            content_type = (resp.headers.get("Content-Type") or "") if resp.headers else ""
            body = resp.read(_PROBE_MAX_BYTES).decode("utf-8", errors="replace")
            marker = _find_vendor_block_marker(body)
            if marker:
                return f"DNS/web filter block page ({marker!r})"
            if allow_generic_html:
                if _is_html_content_type(content_type):
                    return f"unexpected HTML response (Content-Type: {content_type.strip()})"
                if _is_html_document(body):
                    return "unexpected HTML document instead of release artifact"
            return None
    except urllib.error.HTTPError as exc:
        try:
            location = (exc.headers.get("Location") or "") if exc.headers else ""
            if 300 <= exc.code < 400 and location:
                try:
                    loc_host = (urllib.parse.urlsplit(location).hostname or "").lower()
                except ValueError:
                    return None
                if loc_host and _is_block_page_host(loc_host):
                    return f"HTTP {exc.code} redirect to DNS/web filter ({loc_host})"
                return None
            try:
                body = exc.read(_PROBE_MAX_BYTES).decode("utf-8", errors="replace")
            except (OSError, http.client.HTTPException, UnicodeError, ValueError):
                body = ""
            marker = _find_vendor_block_marker(body)
            if marker:
                return f"HTTP {exc.code} DNS/web filter block page ({marker!r})"
            if exc.code == 451:
                return "HTTP 451 blocked response"
            return None
        finally:
            with contextlib.suppress(OSError, http.client.HTTPException):
                exc.close()
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, socket.gaierror) and exc.reason.errno in _DETERMINISTIC_DNS_ERRNOS:
            return f"release host DNS lookup failed ({exc.reason})"
        LOG.debug("Prime Agent probe inconclusive for %s: %s", url, exc)
        return None
    except (OSError, http.client.HTTPException, UnicodeError, ValueError) as exc:
        LOG.debug("Prime Agent probe failed for %s: %s", url, exc)
        return None


def _combine_process_output(exc: subprocess.CalledProcessError) -> str:
    return "\n".join(part for part in (exc.stdout, exc.stderr) if part)


def _log_installer_output(prefix: str, output: str) -> None:
    stripped = output.strip()
    if stripped:
        LOG.warning("%s: %s", prefix, stripped[-_LOG_OUTPUT_TAIL_CHARS:])


def _raise_blocked_error(*, host: str | None, reason: str, cause: Exception | None = None) -> NoReturn:
    target = host or "the Prime Agent release host"
    msg = f"Prime Agent installation blocked by likely DNS/web filtering for {target}: {reason}. {_PREINSTALL_HINT}"
    if cause is not None:
        raise PrimeAgentInstallerBlockedError(msg) from cause
    raise PrimeAgentInstallerBlockedError(msg)


def _run_installer(version: str | None) -> None:
    with tempfile.TemporaryDirectory(prefix="prime-agent-install-") as temp_dir:
        script = Path(temp_dir) / "install.sh"
        try:
            curl_result = subprocess.run(
                ["curl", "-fsSL", "-w", "%{content_type}", _INSTALL_URL, "-o", str(script)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.CalledProcessError as exc:
            output = _combine_process_output(exc)
            reason = _detect_output_block_reason(output)
            if reason:
                _raise_blocked_error(host=_INSTALL_HOST, reason=reason, cause=exc)
            _log_installer_output("Prime Agent installer download failed", output)
            raise

        curl_content_type = curl_result.stdout.strip()
        if _is_html_content_type(curl_content_type):
            _raise_blocked_error(
                host=_INSTALL_HOST,
                reason=f"unexpected HTML response (Content-Type: {curl_content_type})",
            )

        if script.is_file():
            with script.open("rb") as script_file:
                script_text = script_file.read(_SCRIPT_INSPECT_MAX_BYTES).decode("utf-8", errors="replace")
        else:
            script_text = ""
        if not script_text.lstrip("\ufeff").startswith("#!"):
            marker = _find_vendor_block_marker(script_text)
            if marker:
                _raise_blocked_error(
                    host=_INSTALL_HOST,
                    reason=f"DNS/web filter block page ({marker!r})",
                )
            if _is_html_document(script_text):
                _raise_blocked_error(
                    host=_INSTALL_HOST,
                    reason="unexpected HTML document instead of installer script",
                )

        env = {
            **os.environ,
            "PRIME_AGENT_INSTALLER_PLAIN": "1",
            "PRIME_AGENT_BOOTSTRAP_KERNEL_ON_INSTALL": "0",
        }
        cmd = ["sh", str(script)]
        if version:
            cmd.append(version)
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except subprocess.CalledProcessError as exc:
            output = _combine_process_output(exc)
            reason = _detect_output_block_reason(output)
            if reason:
                _raise_blocked_error(
                    host=_select_blamed_host(output, script_text),
                    reason=reason,
                    cause=exc,
                )
            if _CHECKSUM_ERROR_MARKER in output.lower():
                for url, host in _extract_probe_targets(output, script_text, version):
                    probe_reason = _probe_release_target(url, allow_generic_html=(host == _KNOWN_RELEASE_HOST))
                    if probe_reason:
                        _raise_blocked_error(
                            host=host,
                            reason=f"{probe_reason} after checksum error",
                            cause=exc,
                        )
            _log_installer_output("Prime Agent installer failed", output)
            raise


def _verify_version(command: str, expected: str | None) -> None:
    if expected is None:
        return
    result = subprocess.run([command, "--version"], check=True, capture_output=True, text=True)
    actual = (result.stdout or result.stderr).strip().removeprefix("v")
    if actual != expected.removeprefix("v"):
        raise RuntimeError(f"Prime Agent version {actual!r} does not match configured version {expected!r}")


def ensure_prime_agent(version: str | None = None) -> None:
    command = shutil.which("prime-agent")
    if command:
        _verify_version(command, version)
        return

    local_bin = Path.home() / ".local" / "bin"
    if (local_bin / "prime-agent").is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
        _verify_version(str(local_bin / "prime-agent"), version)
        return

    if shutil.which("npm") is None:
        LOG.info("npm not found. Installing local Node.js")
        bin_dir = _install_node_locally()
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

    for attempt in range(1, 4):
        try:
            LOG.info("installing Prime Agent with the official installer")
            _run_installer(version)
            break
        except (OSError, subprocess.CalledProcessError):
            if attempt == 3:
                raise
            LOG.warning("Prime Agent install failed (attempt %d/3), retrying", attempt)
            time.sleep(2 * attempt)

    if not shutil.which("prime-agent"):
        npm_bin_dir = _npm_global_bin(shutil.which("npm") or "npm")
        if npm_bin_dir and Path(npm_bin_dir).is_dir():
            os.environ["PATH"] = npm_bin_dir + os.pathsep + os.environ.get("PATH", "")

    if not shutil.which("prime-agent") and (local_bin / "prime-agent").is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")

    if not shutil.which("prime-agent"):
        raise RuntimeError("Prime Agent install appeared to succeed but 'prime-agent' is still not on PATH")

    command = shutil.which("prime-agent")
    assert command is not None
    _verify_version(command, version)
    LOG.info("Prime Agent is ready at %s", command)
