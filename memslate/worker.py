"""Crash-safe SQLite transactional background job queue with leases & exponential backoff."""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from memslate.engine import MemSlateEngine


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DurableJobQueue:
    """
    Persistent background worker queue backed by SQLite `jobs` table.
    - Recoverable leases (`locked_until`) automatically reclaim crashed in-flight jobs on boot or timeout.
    - Exponential backoff with jitter (`2 ** attempts`) moves poison jobs to `dead_letter` after `max_attempts`.
    """

    def __init__(self, engine: "MemSlateEngine") -> None:
        self.engine = engine
        self.store = engine.store
        self.config = engine.config
        self._handlers: dict[str, Callable[[str, dict[str, Any]], None]] = {}
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._claim_lock = threading.Lock()
        self.recover_stale_jobs(on_boot=True)

    def register_handler(self, job_type: str, handler: Callable[[str, dict[str, Any]], None]) -> None:
        self._handlers[job_type] = handler

    def recover_stale_jobs(self, on_boot: bool = False) -> int:
        """
        Reset abandoned `running` jobs whose lease expired (or all `running` jobs on fresh process boot),
        and unstick any documents wedged in `queued` / `extracting` without an active job.
        """
        now_ts = time.time()
        iso = _utc_iso()
        with self._claim_lock:
            if on_boot:
                cur = self.store.execute(
                    """
                    UPDATE jobs
                    SET status = CASE WHEN attempts >= max_attempts THEN 'dead_letter' ELSE 'pending' END,
                        locked_until = NULL,
                        updated_at = ?
                    WHERE status = 'running'
                    """,
                    (iso,),
                )
            else:
                cur = self.store.execute(
                    """
                    UPDATE jobs
                    SET status = CASE WHEN attempts >= max_attempts THEN 'dead_letter' ELSE 'pending' END,
                        locked_until = NULL,
                        updated_at = ?
                    WHERE status = 'running' AND locked_until IS NOT NULL AND locked_until <= ?
                    """,
                    (iso, now_ts),
                )
            recovered = cur.rowcount

            if on_boot:
                # Repair documents stuck in mid-flight state without a live pending job
                self.store.execute(
                    """
                    UPDATE documents
                    SET status = 'failed', updated_at = ?
                    WHERE status IN ('queued', 'extracting', 'chunking', 'embedding', 'indexing')
                      AND NOT EXISTS (
                          SELECT 1 FROM jobs
                          WHERE jobs.namespace = documents.namespace
                            AND jobs.target_id = documents.id
                            AND jobs.status IN ('pending', 'running')
                      )
                    """,
                    (iso,),
                )
            self.store.commit()
        return recovered

    def enqueue(
        self,
        namespace: str,
        job_type: str,
        payload: dict[str, Any],
        target_id: str | None = None,
        delay_seconds: float = 0.0,
        max_attempts: int | None = None,
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        now_ts = time.time()
        iso = _utc_iso()
        max_att = max_attempts if max_attempts is not None else self.config.job_max_attempts
        self.store.execute(
            """
            INSERT INTO jobs (
                id, namespace, job_type, target_id, payload_json, status,
                attempts, max_attempts, run_after, locked_until, last_error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, NULL, NULL, ?, ?)
            """,
            (
                job_id,
                namespace,
                job_type,
                target_id,
                json.dumps(payload),
                int(max_att),
                now_ts + max(0.0, delay_seconds),
                iso,
                iso,
            ),
        )
        self.store.commit()
        self._wake_event.set()
        return job_id

    def process_next(self) -> bool:
        """Claim and execute a single ready job synchronously. Returns True if a job was processed."""
        now_ts = time.time()
        self.recover_stale_jobs(on_boot=False)

        with self._claim_lock:
            row = self.store.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'pending' AND run_after <= ?
                ORDER BY run_after ASC, created_at ASC
                LIMIT 1
                """,
                (now_ts,),
            ).fetchone()
            if row is None:
                return False

            job_id = str(row["id"])
            attempts = int(row["attempts"]) + 1
            lease_until = now_ts + max(5, int(self.config.job_lease_seconds))
            iso = _utc_iso()
            self.store.execute(
                """
                UPDATE jobs
                SET status = 'running', attempts = ?, locked_until = ?, updated_at = ?
                WHERE id = ?
                """,
                (attempts, lease_until, iso, job_id),
            )
            self.store.commit()

        job_type = str(row["job_type"])
        namespace = str(row["namespace"])
        max_attempts = int(row["max_attempts"])
        payload = json.loads(row["payload_json"] or "{}")
        handler = self._handlers.get(job_type)

        try:
            if handler is None:
                raise RuntimeError(f"No handler registered for job_type '{job_type}'")
            handler(namespace, payload)
            done_iso = _utc_iso()
            self.store.execute(
                "UPDATE jobs SET status = 'done', locked_until = NULL, updated_at = ? WHERE id = ?",
                (done_iso, job_id),
            )
            self.store.commit()
        except Exception as exc:
            err_iso = _utc_iso()
            err_text = str(exc)[:500]
            if attempts >= max_attempts:
                self.store.execute(
                    """
                    UPDATE jobs
                    SET status = 'dead_letter', locked_until = NULL, last_error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (err_text, err_iso, job_id),
                )
                if row["target_id"] and job_type == "ingest_document":
                    self.store.execute(
                        "UPDATE documents SET status = 'failed', updated_at = ? WHERE namespace = ? AND id = ?",
                        (err_iso, namespace, str(row["target_id"])),
                    )
            else:
                backoff = min(60.0, (0.5 * (2 ** (attempts - 1))) + random.uniform(0.0, 0.15))
                self.store.execute(
                    """
                    UPDATE jobs
                    SET status = 'pending', run_after = ?, locked_until = NULL, last_error = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (time.time() + backoff, err_text, err_iso, job_id),
                )
            self.store.commit()
        return True

    def start(self, concurrency: int | None = None) -> None:
        if any(t.is_alive() for t in self._threads):
            return
        self._stop_event.clear()
        workers = max(1, int(concurrency or self.config.worker_concurrency))
        self._threads = []
        for idx in range(workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"memslate-worker-{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=timeout)
        self._threads.clear()

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait until no pending or running jobs remain (or execute inline if worker threads are stopped)."""
        deadline = time.time() + timeout
        workers_running = any(t.is_alive() for t in self._threads)
        while time.time() < deadline:
            if not workers_running:
                if not self.process_next():
                    active = self.store.execute(
                        "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('pending', 'running') AND run_after <= ?",
                        (time.time(),),
                    ).fetchone()["c"]
                    if int(active) == 0:
                        return True
            else:
                active = self.store.execute(
                    "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('pending', 'running')"
                ).fetchone()["c"]
                if int(active) == 0:
                    return True
                self._wake_event.set()
                time.sleep(0.03)
        return False

    def stats(self, namespace: str | None = None) -> dict[str, int]:
        if namespace:
            rows = self.store.execute(
                "SELECT status, COUNT(*) AS c FROM jobs WHERE namespace = ? GROUP BY status",
                (namespace,),
            ).fetchall()
        else:
            rows = self.store.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status").fetchall()
        counts = {"pending": 0, "running": 0, "done": 0, "dead_letter": 0}
        for r in rows:
            counts[str(r["status"])] = int(r["c"])
        return counts

    def _worker_loop(self) -> None:
        poll = max(0.05, float(self.config.worker_poll_interval))
        while not self._stop_event.is_set():
            did_work = self.process_next()
            if not did_work:
                self._wake_event.wait(timeout=poll)
                self._wake_event.clear()
