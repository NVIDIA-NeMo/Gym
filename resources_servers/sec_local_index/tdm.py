# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source checks shared by the finance search and page tools."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote

import aiohttp
from yarl import URL

from nemo_gym.client import request


class SourceBlocked(ValueError):
    """A safe, model-visible error without the rejected URL or its content."""

    def __init__(self):
        super().__init__("This source is unavailable under the configured source policy.")


def _hostname(url: URL) -> str:
    host = url.raw_host
    if url.scheme not in {"http", "https"} or not host or "%" in host:
        raise SourceBlocked()
    return host.lower().rstrip(".")


class TdmPolicy:
    """Read a versioned text and data mining opt-out registry once per server."""

    @classmethod
    def load(cls, path: str | None) -> TdmPolicy | None:
        return None if path is None else cls(Path(path).read_bytes())

    def __init__(self, raw: bytes):
        data = json.loads(raw)
        if data["format_version"] != "1.0":
            raise ValueError("Unsupported TDM registry format")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.domains: set[str] = set()
        self.channels: set[str] = set()
        self.names: dict[str, set[str]] = {"author_name": set(), "publisher_name": set()}
        for notice in data["notices"]:
            for prop in notice["properties"]:
                kind = prop["type"]
                value = prop["value"].strip().casefold()
                if not value:
                    raise ValueError("Empty TDM property")
                if kind == "domain":
                    host = value.rstrip(".").encode("idna").decode()
                    if "." not in host or not all(re.fullmatch(r"[a-z0-9-]+", label) for label in host.split(".")):
                        raise ValueError("Invalid TDM domain")
                    self.domains.add(host)
                elif kind == "youtube_channel":
                    channel = URL(value)
                    if _hostname(channel) not in {"youtube.com", "www.youtube.com"} or not channel.path.strip("/"):
                        raise ValueError("Invalid TDM channel")
                    self.channels.add(channel.path.rstrip("/"))
                elif kind in self.names:
                    self.names[kind].add(value)
                else:
                    raise ValueError(f"Unsupported TDM property type {kind!r}")
        if not self.domains:
            raise ValueError("TDM registry has no domains")
        logging.getLogger(__name__).info("Loaded TDM registry sha256=%s domains=%d", self.digest, len(self.domains))

    @property
    def exclude_domains(self) -> list[str]:
        # Tavily limits the request to 150. Always check the full set on return.
        return sorted(self.domains)[:150]

    def check(self, value: str | None) -> None:
        """Check the host and, for archived pages, the original source."""
        for _ in range(5):
            if not isinstance(value, str) or "\\" in value:
                raise SourceBlocked()
            try:
                url = URL(value)
                host = _hostname(url)
            except (TypeError, ValueError, UnicodeError):
                raise SourceBlocked() from None
            labels = host.split(".")
            if len(host) > 254 or any(".".join(labels[i:]) in self.domains for i in range(len(labels))):
                raise SourceBlocked()
            if host == "youtube.com" or host.endswith(".youtube.com"):
                path = url.path.rstrip("/").casefold()
                if any(path == channel or path.startswith(channel + "/") for channel in self.channels):
                    raise SourceBlocked()
            if host != "web.archive.org":
                return
            # Wayback embeds a timestamp (sometimes with a replay modifier) and the target.
            match = re.match(r"^/(?:web/)?(?:[^/]+/)?(https?):/+(.+)$", unquote(url.path), re.I)
            if not match:
                raise SourceBlocked()
            value = f"{match[1]}://{match[2]}"
        raise SourceBlocked()

    def filter_results(self, items: list[dict]) -> list[dict]:
        """Drop the whole hit before serialization, including title and snippets."""
        kept = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                self.check(item.get("url"))
            except SourceBlocked:
                continue
            if any(
                isinstance(item.get(key), str) and item[key].strip().casefold() in names
                for kind, names in self.names.items()
                for key in (kind, kind.removesuffix("_name"))
            ):
                continue
            kept.append(item)
        return kept

    async def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        check_redirect: Callable[[aiohttp.ClientResponse, str], None] | None = None,
    ) -> aiohttp.ClientResponse:
        """Validate every destination before issuing a GET. The caller owns the final response."""
        self.check(url)
        for _ in range(10):
            if URL(url).user is not None:
                raise SourceBlocked()
            response = await request(
                method="GET",
                url=url,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=timeout),
                allow_redirects=False,
                _max_num_tries=1,
                _max_connection_retries=0,
            )
            if response.status not in {301, 302, 303, 307, 308}:
                return response
            response.release()
            location = response.headers.get("Location")
            if not location:
                raise SourceBlocked()
            url = str(response.url.join(URL(location)))
            self.check(url)
            if check_redirect:
                check_redirect(response, url)
        raise SourceBlocked()
