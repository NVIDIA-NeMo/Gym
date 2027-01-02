# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Site-stack lease boundary and in-process reader/writer scheduling."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from nemo_gym.web.models import WebTask


@dataclass(frozen=True, slots=True)
class SiteLease:
    lease_id: str
    isolated: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class SitePool(Protocol):
    async def acquire(self, session_id: str, task: WebTask) -> SiteLease: ...

    async def release(self, lease: SiteLease, *, healthy: bool) -> None: ...

    async def health(self) -> dict[str, Any]: ...


class UnmanagedSitePool:
    """Use externally configured sites without reset or isolation guarantees."""

    def __init__(self) -> None:
        self._active: set[str] = set()

    async def acquire(self, session_id: str, task: WebTask) -> SiteLease:
        self._active.add(session_id)
        return SiteLease(
            lease_id=f"unmanaged:{session_id}",
            isolated=False,
            metadata={"benchmark": task.benchmark.value, "sites": task.sites},
        )

    async def release(self, lease: SiteLease, *, healthy: bool) -> None:
        del healthy
        self._active.discard(lease.lease_id.removeprefix("unmanaged:"))

    async def health(self) -> dict[str, Any]:
        return {
            "mode": "unmanaged",
            "isolated": False,
            "active_leases": len(self._active),
        }


class SiteCapacityError(RuntimeError):
    """A site already has its maximum number of concurrent sessions."""


class SiteConcurrencyLimitPool:
    """Cap concurrent sessions per site; tasks on other sites are unaffected.

    Public sites rate-limit by client IP. When many rollouts share one egress
    IP, a burst of sessions on one site (GitHub, Hugging Face) triggers those
    limits and turns tasks into site-access failures. A full site rejects the
    seed instead of queueing it, so the caller retries later and the slot it
    would have held stays free for other sites.
    """

    def __init__(self, max_sessions_per_site: int) -> None:
        if max_sessions_per_site < 1:
            raise ValueError("max_sessions_per_site must be at least 1")
        self._limit = max_sessions_per_site
        self._lock = asyncio.Lock()
        self._active: dict[str, tuple[str, ...]] = {}
        self._counts: Counter[str] = Counter()
        self._rejected = 0

    async def acquire(self, session_id: str, task: WebTask) -> SiteLease:
        sites = LocalSiteLockPool._sites(task)
        lease_id = f"site-limits:{session_id}"
        async with self._lock:
            if lease_id in self._active:
                raise RuntimeError(f"duplicate site lease {lease_id!r}")
            full = [site for site in sites if self._counts[site] >= self._limit]
            if full:
                self._rejected += 1
                raise SiteCapacityError(f"site {', '.join(full)} has {self._limit} active sessions")
            self._counts.update(sites)
            self._active[lease_id] = sites
        return SiteLease(
            lease_id=lease_id,
            isolated=False,
            metadata={"benchmark": task.benchmark.value, "sites": list(sites), "limit": self._limit},
        )

    async def release(self, lease: SiteLease, *, healthy: bool) -> None:
        del healthy
        async with self._lock:
            for site in self._active.pop(lease.lease_id, ()):
                self._counts[site] -= 1
                if self._counts[site] <= 0:
                    del self._counts[site]

    async def health(self) -> dict[str, Any]:
        async with self._lock:
            return {
                "mode": "site_limits",
                "scope": "resource_server_process",
                "isolated": False,
                "max_sessions_per_site": self._limit,
                "active_leases": len(self._active),
                "sessions_by_site": dict(sorted(self._counts.items())),
                "rejected_seeds": self._rejected,
            }


@dataclass(frozen=True, slots=True)
class _LocalLeaseState:
    locks: tuple[str, ...]
    replicas: tuple[tuple[str, int], ...]
    access: str


class LocalSiteLockPool:
    """Coordinate shared readers, fine-grained writers, per-site limits, and replicas.

    Locks prevent concurrent tasks from mutating the same resource on the same
    site replica; they do not reset or isolate site data. Cross-site tasks
    acquire all locks, per-site concurrency slots, and replica assignments in
    one condition critical section, avoiding partial acquisition and deadlocks.
    """

    _READER_MUTATIONS = frozenset({"read_only", "session_only"})

    def __init__(
        self,
        *,
        max_sessions_per_site: int | None = None,
        max_sessions_by_site: dict[str, int] | None = None,
        max_writers_by_site: dict[str, int] | None = None,
        site_replicas: dict[str, list[str]] | None = None,
    ) -> None:
        if max_sessions_per_site is not None and max_sessions_per_site < 1:
            raise ValueError("max_sessions_per_site must be at least 1")
        self._default_limit = max_sessions_per_site
        self._site_limits: dict[str, int] = {}
        for site, limit in (max_sessions_by_site or {}).items():
            key = str(site).strip().lower()
            if not key or limit < 1:
                raise ValueError("max_sessions_by_site keys must be non-empty and limits must be at least 1")
            self._site_limits[key] = int(limit)
        self._writer_limits: dict[str, int] = {}
        for site, limit in (max_writers_by_site or {}).items():
            key = str(site).strip().lower()
            if not key or limit < 1:
                raise ValueError("max_writers_by_site keys must be non-empty and limits must be at least 1")
            self._writer_limits[key] = int(limit)
        self._replicas: dict[str, tuple[str, ...]] = {}
        for site, urls in (site_replicas or {}).items():
            key = str(site).strip().lower()
            cleaned = tuple(str(url).strip().rstrip("/") for url in urls if str(url).strip())
            if not key or not cleaned:
                raise ValueError("site_replicas keys and URL lists must be non-empty")
            self._replicas[key] = cleaned
        self._condition = asyncio.Condition()
        self._readers: Counter[str] = Counter()
        self._writers: set[str] = set()
        self._replica_sessions: Counter[tuple[str, int]] = Counter()
        self._replica_writers: Counter[tuple[str, int]] = Counter()
        self._active: dict[str, _LocalLeaseState] = {}

    async def acquire(self, session_id: str, task: WebTask) -> SiteLease:
        raw_locks = self._sites(task)
        physical_sites = self._physical_sites(task, raw_locks)
        mutation_class = str(getattr(task, "mutation_class", "state_changing"))
        access = "reader" if mutation_class in self._READER_MUTATIONS else "writer"
        pin_primary = (getattr(task, "task_kwargs", None) or {}).get("shared_state") is not None
        lease_id = f"local-locks:{session_id}"

        async with self._condition:
            if lease_id in self._active:
                raise RuntimeError(f"duplicate site lease {lease_id!r}")
            chosen: dict[str, int] = {}
            scoped_locks: tuple[str, ...] = ()

            def try_select() -> bool:
                nonlocal chosen, scoped_locks
                selected = self._select_replicas(physical_sites, raw_locks, access, pin_primary=pin_primary)
                if selected is None:
                    return False
                chosen, scoped_locks = selected
                return True

            await self._condition.wait_for(try_select)
            if access == "reader":
                self._readers.update(scoped_locks)
            else:
                self._writers.update(scoped_locks)
            replica_pairs = tuple(sorted(chosen.items()))
            self._replica_sessions.update(replica_pairs)
            if access == "writer":
                self._replica_writers.update(replica_pairs)
            self._active[lease_id] = _LocalLeaseState(locks=scoped_locks, replicas=replica_pairs, access=access)

        metadata: dict[str, Any] = {
            "benchmark": task.benchmark.value,
            "sites": list(scoped_locks),
            "physical_sites": list(physical_sites),
            "access": access,
            "mutation_class": mutation_class,
        }
        site_urls = {site: self._replicas[site][index] for site, index in chosen.items() if site in self._replicas}
        if site_urls:
            metadata["site_urls"] = site_urls
            metadata["replicas"] = dict(chosen)
        return SiteLease(lease_id=lease_id, isolated=False, metadata=metadata)

    async def release(self, lease: SiteLease, *, healthy: bool) -> None:
        del healthy
        async with self._condition:
            state = self._active.pop(lease.lease_id, None)
            if state is None:
                return
            if state.access == "reader":
                for lock in state.locks:
                    self._readers[lock] -= 1
                    if self._readers[lock] <= 0:
                        del self._readers[lock]
            else:
                self._writers.difference_update(state.locks)
            for replica_key in state.replicas:
                self._replica_sessions[replica_key] -= 1
                if self._replica_sessions[replica_key] <= 0:
                    del self._replica_sessions[replica_key]
                if state.access == "writer":
                    self._replica_writers[replica_key] -= 1
                    if self._replica_writers[replica_key] <= 0:
                        del self._replica_writers[replica_key]
            self._condition.notify_all()

    async def health(self) -> dict[str, Any]:
        async with self._condition:
            payload: dict[str, Any] = {
                "mode": "local_locks",
                "isolated": False,
                "active_leases": len(self._active),
                "reader_leases_by_site": dict(sorted(self._readers.items())),
                "writer_sites": sorted(self._writers),
            }
            if self._replicas or self._default_limit is not None or self._site_limits:
                payload["sessions_by_site_replica"] = {
                    f"{site}#r{index}": count for (site, index), count in sorted(self._replica_sessions.items())
                }
                if self._replicas:
                    payload["replica_counts"] = {site: len(urls) for site, urls in sorted(self._replicas.items())}
            return payload

    def _site_limit(self, site: str) -> int | None:
        return self._site_limits.get(site, self._default_limit)

    def _can_acquire_locks(self, locks: tuple[str, ...], access: str) -> bool:
        if access == "reader":
            return all(lock not in self._writers for lock in locks)
        return all(lock not in self._writers and self._readers[lock] == 0 for lock in locks)

    def _lock_owner_site(self, lock: str, physical_sites: tuple[str, ...]) -> str | None:
        if lock in physical_sites:
            return lock
        prefix, sep, _ = lock.partition(":")
        if sep and prefix in physical_sites:
            return prefix
        return None

    def _scope_lock(self, lock: str, chosen: dict[str, int], physical_sites: tuple[str, ...]) -> str:
        site = self._lock_owner_site(lock, physical_sites)
        if site is None or len(self._replicas.get(site, ())) <= 1:
            return lock
        replica = chosen[site]
        if lock == site:
            return f"{site}#r{replica}"
        return f"{site}#r{replica}:{lock.split(':', 1)[1]}"

    def _select_replicas(
        self,
        physical_sites: tuple[str, ...],
        raw_locks: tuple[str, ...],
        access: str,
        *,
        pin_primary: bool,
    ) -> tuple[dict[str, int], tuple[str, ...]] | None:
        chosen: dict[str, int] = {}
        locks_by_site: dict[str | None, list[str]] = {}
        for lock in raw_locks:
            owner = self._lock_owner_site(lock, physical_sites)
            locks_by_site.setdefault(owner, []).append(lock)

        # Unscoped locks (not owned by any physical site) do not depend on replica choice.
        unscoped = tuple(locks_by_site.get(None, ()))
        if unscoped and not self._can_acquire_locks(unscoped, access):
            return None

        for site in physical_sites:
            replicas = self._replicas.get(site, ())
            replica_count = len(replicas) if len(replicas) > 1 else 1
            limit = self._site_limit(site)
            writer_limit = self._writer_limits.get(site) if access == "writer" else None
            candidates = (
                [0]
                if (pin_primary or replica_count == 1)
                else sorted(range(replica_count), key=lambda idx: (self._replica_sessions[(site, idx)], idx))
            )
            site_locks = locks_by_site.get(site, [])
            selected_replica: int | None = None
            for replica in candidates:
                if limit is not None and self._replica_sessions[(site, replica)] >= limit:
                    continue
                if writer_limit is not None and self._replica_writers[(site, replica)] >= writer_limit:
                    continue
                trial = {site: replica}
                scoped = tuple(self._scope_lock(lock, trial, physical_sites) for lock in site_locks)
                if self._can_acquire_locks(scoped, access):
                    selected_replica = replica
                    break
            if selected_replica is None:
                return None
            chosen[site] = selected_replica

        scoped_all = tuple(sorted({self._scope_lock(lock, chosen, physical_sites) for lock in raw_locks}))
        if not self._can_acquire_locks(scoped_all, access):
            return None
        return chosen, scoped_all

    @staticmethod
    def _physical_sites(task: WebTask, raw_locks: tuple[str, ...]) -> tuple[str, ...]:
        explicit = tuple(sorted({str(site).strip().lower() for site in task.sites if str(site).strip()}))
        if explicit:
            return explicit
        derived: set[str] = set()
        for lock in raw_locks:
            if lock.startswith("benchmark:"):
                continue
            prefix, sep, _ = lock.partition(":")
            derived.add(prefix if sep else lock)
        if derived:
            return tuple(sorted(derived))
        return (f"benchmark:{task.benchmark.value}",)

    @staticmethod
    def _sites(task: WebTask) -> tuple[str, ...]:
        configured = getattr(task, "site_locks", None) or task.sites
        sites = tuple(sorted({str(site).strip().lower() for site in configured if str(site).strip()}))
        if sites:
            return sites
        return (f"benchmark:{task.benchmark.value}",)
