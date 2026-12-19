# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from nemo_gym.web.models import WebBenchmark, WebTask
from nemo_gym.web.site_pool import LocalSiteLockPool, SiteLease, UnmanagedSitePool


def _task(task_id: str, sites: list[str], mutation_class: str = "state_changing") -> WebTask:
    return WebTask(
        benchmark=WebBenchmark.WEBVOYAGER,
        task_id=task_id,
        sites=sites,
        site_locks=sites,
        mutation_class=mutation_class,
    )


@pytest.mark.asyncio
async def test_unmanaged_site_pool_tracks_active_sessions() -> None:
    pool = UnmanagedSitePool()
    lease = await pool.acquire("session-a", _task("a", ["reddit"]))

    assert lease == SiteLease(
        lease_id="unmanaged:session-a",
        isolated=False,
        metadata={"benchmark": "webvoyager", "sites": ["reddit"]},
    )
    assert (await pool.health())["active_leases"] == 1
    await pool.release(lease, healthy=False)
    assert (await pool.health())["active_leases"] == 0


@pytest.mark.asyncio
async def test_local_site_pool_shares_readers_and_serializes_same_site_writer() -> None:
    pool = LocalSiteLockPool()
    first = await pool.acquire("reader-a", _task("a", ["Reddit"], "read_only"))
    second = await pool.acquire("reader-b", _task("b", ["reddit"], "session_only"))

    with pytest.raises(RuntimeError, match="duplicate site lease"):
        await pool.acquire("reader-a", _task("duplicate", ["reddit"], "read_only"))

    writer_future = asyncio.create_task(pool.acquire("writer", _task("c", ["reddit"])))
    await asyncio.sleep(0)
    assert not writer_future.done()

    other_site = await pool.acquire("shopping-writer", _task("d", ["shopping"]))
    assert other_site.metadata["access"] == "writer"

    await pool.release(first, healthy=True)
    await asyncio.sleep(0)
    assert not writer_future.done()
    await pool.release(second, healthy=True)
    writer = await asyncio.wait_for(writer_future, timeout=1)

    assert writer.metadata["sites"] == ["reddit"]
    assert (await pool.health())["writer_sites"] == ["reddit", "shopping"]
    await pool.release(writer, healthy=True)
    await pool.release(other_site, healthy=True)
    await pool.release(other_site, healthy=False)
    assert (await pool.health())["active_leases"] == 0


@pytest.mark.asyncio
async def test_cross_site_writer_acquires_all_sites_atomically() -> None:
    pool = LocalSiteLockPool()
    shopping_reader = await pool.acquire("shopping-reader", _task("a", ["shopping"], "read_only"))
    cross_future = asyncio.create_task(pool.acquire("cross-writer", _task("b", ["shopping", "reddit"])))
    await asyncio.sleep(0)
    assert not cross_future.done()

    reddit_reader = await pool.acquire("reddit-reader", _task("c", ["reddit"], "read_only"))
    await pool.release(shopping_reader, healthy=True)
    await asyncio.sleep(0)
    assert not cross_future.done()
    await pool.release(reddit_reader, healthy=True)

    cross_writer = await asyncio.wait_for(cross_future, timeout=1)
    assert (await pool.health())["writer_sites"] == ["reddit", "shopping"]
    await pool.release(cross_writer, healthy=True)


@pytest.mark.asyncio
async def test_empty_site_list_uses_benchmark_lock() -> None:
    pool = LocalSiteLockPool()
    lease = await pool.acquire("fallback", _task("empty", []))

    assert lease.metadata["sites"] == ["benchmark:webvoyager"]
    await pool.release(lease, healthy=True)


@pytest.mark.asyncio
async def test_site_limits_cap_each_site_independently() -> None:
    from nemo_gym.web.site_pool import SiteCapacityError, SiteConcurrencyLimitPool

    pool = SiteConcurrencyLimitPool(2)
    github = [await pool.acquire(f"g{i}", _task(f"GitHub--{i}", ["GitHub"])) for i in range(2)]
    with pytest.raises(SiteCapacityError, match="github"):
        await pool.acquire("g2", _task("GitHub--2", ["GitHub"]))
    # Another site is unaffected by GitHub being full.
    await pool.acquire("h0", _task("Huggingface--0", ["Huggingface"]))

    await pool.release(github[0], healthy=True)
    await pool.acquire("g2", _task("GitHub--2", ["GitHub"]))
    health = await pool.health()
    assert health["sessions_by_site"] == {"github": 2, "huggingface": 1}
    assert health["rejected_seeds"] == 1


@pytest.mark.asyncio
async def test_local_site_pool_fine_grained_locks_and_per_site_cap() -> None:
    pool = LocalSiteLockPool(max_sessions_by_site={"shopping": 2})

    def _res_task(tid: str, lock: str) -> WebTask:
        return WebTask(
            benchmark=WebBenchmark.VISUALWEBARENA,
            task_id=tid,
            sites=["shopping"],
            site_locks=[lock],
            mutation_class="state_changing",
        )

    # Distinct resource locks on shopping run concurrently up to max_sessions_by_site=2.
    first = await pool.acquire("s1", _res_task("1", "shopping:orders"))
    second = await pool.acquire("s2", _res_task("2", "shopping:task:2"))
    # Same resource lock blocks even if capacity weren't full; third also blocked by cap=2.
    same_order = asyncio.create_task(pool.acquire("s3", _res_task("3", "shopping:orders")))
    other_task = asyncio.create_task(pool.acquire("s4", _res_task("4", "shopping:task:4")))
    await asyncio.sleep(0)
    assert not same_order.done() and not other_task.done()

    # Releasing s2 frees a concurrency slot for s4, while s3 still waits on shopping:orders.
    await pool.release(second, healthy=True)
    fourth = await asyncio.wait_for(other_task, timeout=1)
    await asyncio.sleep(0)
    assert not same_order.done()

    await pool.release(first, healthy=True)
    third = await asyncio.wait_for(same_order, timeout=1)
    await pool.release(fourth, healthy=True)
    await pool.release(third, healthy=True)
    assert (await pool.health())["active_leases"] == 0


@pytest.mark.asyncio
async def test_local_site_pool_distributes_across_replicas_and_pins_protected_to_primary() -> None:
    pool = LocalSiteLockPool(
        max_sessions_by_site={"shopping": 2},
        site_replicas={"shopping": ["http://127.0.0.1:7770", "http://127.0.0.1:7771"]},
    )

    def _order(tid: str, *, protected: bool = False) -> WebTask:
        return WebTask(
            benchmark=WebBenchmark.VISUALWEBARENA,
            task_id=tid,
            sites=["shopping"],
            site_locks=["shopping:orders"],
            mutation_class="state_changing",
            task_kwargs={"shared_state": {"run_id": "a" * 32, "epoch": 1}} if protected else {},
        )

    # Two shopping:orders writers run concurrently on distinct Shopping replicas.
    r0 = await pool.acquire("s0", _order("1"))
    r1 = await pool.acquire("s1", _order("2"))
    assert {r0.metadata["site_urls"]["shopping"], r1.metadata["site_urls"]["shopping"]} == {
        "http://127.0.0.1:7770",
        "http://127.0.0.1:7771",
    }
    health = await pool.health()
    assert health["replica_counts"] == {"shopping": 2}
    assert health["sessions_by_site_replica"] == {"shopping#r0": 1, "shopping#r1": 1}

    # Protected tasks must always bind to replica 0, even if replica 1 frees up first.
    prot_wait = asyncio.create_task(pool.acquire("sp", _order("346", protected=True)))
    await asyncio.sleep(0)
    assert not prot_wait.done()
    await pool.release(r1, healthy=True)
    await asyncio.sleep(0)
    assert not prot_wait.done()
    await pool.release(r0, healthy=True)
    prot = await asyncio.wait_for(prot_wait, timeout=1)
    assert prot.metadata["site_urls"] == {"shopping": "http://127.0.0.1:7770"}
    assert prot.metadata["replicas"] == {"shopping": 0}
    await pool.release(prot, healthy=True)


@pytest.mark.asyncio
async def test_local_site_pool_decouples_reader_and_writer_limits() -> None:
    pool = LocalSiteLockPool(max_sessions_by_site={"reddit": 3}, max_writers_by_site={"reddit": 1})

    r1 = await pool.acquire(
        "r1", WebTask(benchmark=WebBenchmark.VISUALWEBARENA, task_id="1", sites=["reddit"], mutation_class="read_only")
    )
    r2 = await pool.acquire(
        "r2", WebTask(benchmark=WebBenchmark.VISUALWEBARENA, task_id="2", sites=["reddit"], mutation_class="read_only")
    )
    r3 = await pool.acquire(
        "r3", WebTask(benchmark=WebBenchmark.VISUALWEBARENA, task_id="3", sites=["reddit"], mutation_class="read_only")
    )
    for lease in (r1, r2, r3):
        await pool.release(lease, healthy=True)

    w1 = await pool.acquire(
        "w1",
        WebTask(
            benchmark=WebBenchmark.VISUALWEBARENA,
            task_id="10",
            sites=["reddit"],
            site_locks=["reddit:task:10"],
            mutation_class="state_changing",
        ),
    )
    w2_wait = asyncio.create_task(
        pool.acquire(
            "w2",
            WebTask(
                benchmark=WebBenchmark.VISUALWEBARENA,
                task_id="11",
                sites=["reddit"],
                site_locks=["reddit:task:11"],
                mutation_class="state_changing",
            ),
        )
    )
    await asyncio.sleep(0)
    assert not w2_wait.done()
    await pool.release(w1, healthy=True)
    w2 = await asyncio.wait_for(w2_wait, timeout=1)
    await pool.release(w2, healthy=True)
