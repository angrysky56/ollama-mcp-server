"""In-process async job manager with bounded concurrency and atomic JSON persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import resolve_under_dir, validate_safe_name

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Persist ``payload`` to ``path`` atomically as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class JobManager:
    """Tracks background ``asyncio`` jobs and persists their state as JSON files."""

    def __init__(self, outputs_dir: Path, max_concurrent_jobs: int = 4) -> None:
        self.outputs_dir = outputs_dir
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_jobs))
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def _job_path(self, job_id: str) -> Path:
        safe_id = validate_safe_name(job_id, label="job_id")
        return resolve_under_dir(self.outputs_dir, f"{safe_id}.json")

    def _read_record(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read job record %s: %s", path.name, exc)
            return None
        return data if isinstance(data, dict) else None

    def submit(
        self,
        kind: str,
        model: str,
        params: dict[str, Any],
        runner: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Schedule an async job and immediately return its initial metadata."""
        job_id = str(uuid.uuid4())
        path = self._job_path(job_id)
        record: dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "status": "running",
            "model": model,
            "created_at": _utc_now_iso(),
            "completed_at": None,
            "params": params,
            "result": None,
            "error": None,
        }
        _atomic_write_json(path, record)

        async def _execute() -> None:
            try:
                async with self._semaphore:
                    result = await runner()
                record["status"] = "complete"
                record["result"] = result
                record["completed_at"] = _utc_now_iso()
                _atomic_write_json(path, record)
            except asyncio.CancelledError:
                record["status"] = "cancelled"
                record["completed_at"] = _utc_now_iso()
                _atomic_write_json(path, record)
                raise
            except Exception as exc:
                logger.warning("Job %s (%s) failed: %s", job_id, kind, exc)
                record["status"] = "failed"
                record["error"] = str(exc)
                record["completed_at"] = _utc_now_iso()
                _atomic_write_json(path, record)
            finally:
                self._tasks.pop(job_id, None)

        task = asyncio.create_task(_execute(), name=f"ollama-job-{job_id}")
        self._tasks[job_id] = task
        return dict(record)

    def get(self, job_id: str) -> dict[str, Any]:
        """Return the current state of a job, or a ``not_found`` payload."""
        path = self._job_path(job_id)
        record = self._read_record(path)
        if record is None:
            return {"status": "not_found", "job_id": job_id, "error": f"Job {job_id!r} not found"}
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            record["status"] = "running"
        return record

    def list_jobs(self, *, status: str | None = None, limit: int = 50) -> dict[str, Any]:
        """List persisted jobs sorted newest-first with optional status filtering."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        jobs: list[dict[str, Any]] = []
        running_count = 0
        if self.outputs_dir.is_dir():
            for path in self.outputs_dir.glob("*.json"):
                record = self._read_record(path)
                if record is None:
                    continue
                job_id = record.get("job_id")
                task = self._tasks.get(job_id) if isinstance(job_id, str) else None
                if task is not None and not task.done():
                    record["status"] = "running"
                if record.get("status") == "running":
                    running_count += 1
                if status is not None and record.get("status") != status:
                    continue
                jobs.append(record)

        jobs.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        total_count = len(jobs)
        return {
            "running_count": running_count,
            "total_count": total_count,
            "jobs": jobs[:limit],
        }

    async def cancel(self, job_id: str) -> dict[str, Any]:
        """Cancel an active background job by ID."""
        path = self._job_path(job_id)
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            record = self._read_record(path)
            if record is not None:
                if record.get("status") != "cancelled":
                    record["status"] = "cancelled"
                    record["completed_at"] = _utc_now_iso()
                    _atomic_write_json(path, record)
                return record
            return {"status": "cancelled", "job_id": job_id}

        record = self._read_record(path)
        if record is None:
            return {"status": "not_found", "job_id": job_id, "error": f"Job {job_id!r} not found"}
        return {
            "status": "already_finished",
            "job_id": job_id,
            "job_status": record.get("status"),
        }

    async def shutdown(self) -> None:
        """Cancel all in-flight jobs and wait for them to finish cleanly."""
        pending = [task for task in self._tasks.values() if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
