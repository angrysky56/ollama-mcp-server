"""Tests for JobManager lifecycle, persistence, cancellation, and concurrency limits."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ollama_mcp_server.jobs import JobManager


async def test_submit_complete_get_and_list(tmp_path: Path) -> None:
    manager = JobManager(tmp_path, max_concurrent_jobs=2)

    async def runner() -> dict[str, str]:
        await asyncio.sleep(0.01)
        return {"response": "done"}

    job = manager.submit("generate", "qwen3:0.6b", {"prompt": "hi"}, runner)
    assert job["status"] == "running"

    await asyncio.sleep(0.05)
    fetched = manager.get(job["job_id"])
    assert fetched["status"] == "complete"
    assert fetched["result"] == {"response": "done"}
    assert fetched["completed_at"] is not None

    all_jobs = manager.list_jobs()
    assert all_jobs["running_count"] == 0
    assert all_jobs["total_count"] == 1
    assert manager.list_jobs(status="running")["total_count"] == 0
    assert manager.list_jobs(status="complete")["total_count"] == 1


async def test_failed_job_records_error(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)

    async def boom() -> dict[str, str]:
        raise RuntimeError("model exploded")

    job = manager.submit("generate", "bad", {}, boom)
    await asyncio.sleep(0.05)
    fetched = manager.get(job["job_id"])
    assert fetched["status"] == "failed"
    assert "model exploded" in fetched["error"]


async def test_cancel_running_job_and_already_finished(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)
    started = asyncio.Event()

    async def slow() -> dict[str, str]:
        started.set()
        await asyncio.sleep(10)
        return {"response": "never"}

    job = manager.submit("generate", "qwen3:0.6b", {}, slow)
    await started.wait()

    cancelled = await manager.cancel(job["job_id"])
    assert cancelled["status"] == "cancelled"

    again = await manager.cancel(job["job_id"])
    assert again["status"] == "already_finished"
    assert again["job_status"] == "cancelled"

    missing = await manager.cancel("550e8400-e29b-41d4-a716-446655440000")
    assert missing["status"] == "not_found"


async def test_concurrency_limit_enforced(tmp_path: Path) -> None:
    manager = JobManager(tmp_path, max_concurrent_jobs=2)
    active = 0
    peak = 0

    async def work() -> dict[str, int]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return {"peak": peak}

    jobs = [manager.submit("generate", "m", {"i": i}, work) for i in range(5)]
    await asyncio.sleep(0.25)

    assert peak == 2
    for job in jobs:
        assert manager.get(job["job_id"])["status"] == "complete"


async def test_shutdown_cancels_inflight_jobs(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)
    started = asyncio.Event()

    async def hang() -> dict[str, str]:
        started.set()
        await asyncio.sleep(30)
        return {}

    job = manager.submit("generate", "m", {}, hang)
    await started.wait()

    await manager.shutdown()
    assert manager.get(job["job_id"])["status"] == "cancelled"


def test_job_path_traversal_rejected(tmp_path: Path) -> None:
    manager = JobManager(tmp_path)
    with pytest.raises(ValueError):
        manager.get("../other")
    with pytest.raises(ValueError):
        manager.list_jobs(limit=0)
