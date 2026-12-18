"""Background jobs for the dashboard (corpus check, ingestion, eval), stored in `ingest_jobs`.

Jobs run one at a time on a worker thread inside the API process, so every viewer sees the same
progress. On restart (e.g. a Render redeploy) unfinished jobs are marked `interrupted`; ingestion is
idempotent, so starting it again resumes where it stopped. Long backfills can also run from a shell
(`python -m app.ingestion.pipeline ...`, e.g. Render Shell or a one-off job).
"""
from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bson import ObjectId

from ..db import mongo
from ..services import Services

log = logging.getLogger(__name__)
UPLOADS = "uploads"


def now():
    return datetime.now(UTC)


def _public(job: dict | None) -> dict | None:
    if not job:
        return None
    job = dict(job)
    job["id"] = str(job.pop("_id"))
    job["recent_log"] = (job.get("log") or [])[-3:]
    return job


class JobRunner:
    def __init__(self, svc: Services):
        self.svc = svc
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
        self._active = 0
        self._lock = threading.Lock()

    @property
    def coll(self):
        return self.svc.db[mongo.INGEST_JOBS]

    @property
    def busy(self) -> bool:
        return self._active > 0

    # ---------- job records ----------
    def create(self, kind: str, params: dict) -> str:
        res = self.coll.insert_one({"kind": kind, "params": params, "status": "queued", "total": None, "done": 0,
                                    "failed": 0, "log": [], "error": None, "result": None, "created_at": now()})
        return str(res.inserted_id)

    def update(self, job_id: str, *, status: str | None = None, total: int | None = None, done_inc: int = 0,
               failed_inc: int = 0, log_line: str | None = None, error: str | None = None, result: Any = None) -> None:
        st: dict[str, Any] = {}
        if status:
            st["status"] = status
            if status == "running":
                st["started_at"] = now()
            if status in ("done", "failed", "interrupted"):
                st["finished_at"] = now()
        if total is not None:
            st["total"] = total
        if error is not None:
            st["error"] = error
        if result is not None:
            st["result"] = result
        upd: dict[str, Any] = {}
        if st:
            upd["$set"] = st
        if done_inc or failed_inc:
            upd["$inc"] = {"done": done_inc, "failed": failed_inc}
        if log_line:
            upd["$push"] = {"log": {"$each": [f"{now():%H:%M:%S} {log_line}"[:600]], "$slice": -500}}
        if upd:
            self.coll.update_one({"_id": ObjectId(job_id)}, upd)

    def get(self, job_id: str) -> dict | None:
        try:
            return _public(self.coll.find_one({"_id": ObjectId(job_id)}))
        except Exception:
            return None

    def list(self, limit: int = 20) -> list[dict]:
        return [_public(j) for j in self.coll.find({}, {"log": {"$slice": -3}}).sort("created_at", -1).limit(limit)]

    def mark_interrupted(self) -> int:
        return self.coll.update_many({"status": {"$in": ["queued", "running"]}},
                                     {"$set": {"status": "interrupted", "finished_at": now()}}).modified_count

    # ---------- execution ----------
    def submit(self, kind: str, params: dict, fn: Callable[[str], Any]) -> str:
        job_id = self.create(kind, params)
        with self._lock:
            self._active += 1
        self._pool.submit(self._run, job_id, fn)
        return job_id

    def _run(self, job_id: str, fn) -> None:
        try:
            self.update(job_id, status="running")
            result = fn(job_id)
            j = self.coll.find_one({"_id": ObjectId(job_id)}, {"done": 1, "failed": 1})
            failed_all = j and j.get("done", 0) == 0 and j.get("failed", 0) > 0
            self.update(job_id, status="failed" if failed_all else "done", result=_jsonable(result))
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self.update(job_id, status="failed", error=f"{type(exc).__name__}: {exc}"[:600])
        finally:
            with self._lock:
                self._active -= 1

    # ---------- uploads (kept in Mongo so they survive restarts of an ephemeral disk) ----------
    def save_upload(self, name: str, data: bytes, kind: str) -> str:
        res = self.svc.db[UPLOADS].insert_one({"name": name, "kind": kind, "bytes": len(data), "data": data, "created_at": now()})
        return str(res.inserted_id)

    def latest_upload(self, kind: str) -> dict | None:
        return self.svc.db[UPLOADS].find_one({"kind": kind}, {"data": 0}, sort=[("created_at", -1)])

    def upload_path(self, kind: str, fallback: str) -> str:
        doc = self.svc.db[UPLOADS].find_one({"kind": kind}, sort=[("created_at", -1)])
        if not doc:
            if fallback and Path(fallback).is_file():
                return fallback
            raise FileNotFoundError(f"no {kind} file uploaded yet: upload it on the dashboard first")
        ext = ".pdf" if doc["data"][:4] == b"%PDF" else ".xlsx"
        tmp = Path(tempfile.gettempdir()) / f"researchos_v2_{kind}{ext}"
        tmp.write_bytes(doc["data"])
        return str(tmp)


def _jsonable(x):
    import json
    try:
        return json.loads(json.dumps(x, default=str))
    except Exception:
        return None
