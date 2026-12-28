"""Category 3 asynchronous autonomous meeting worker queue & pluggable runner."""

from __future__ import annotations

import secrets
import shutil
import sqlite3
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ALLOWED_MEET_DOMAINS: tuple[str, ...] = (
    "meet.google.com",
    "zoom.us",
    "teams.microsoft.com",
    "teams.live.com",
)


@dataclass(frozen=True)
class MeetingJob:
    job_id: str
    task_type: str
    meet_url: str
    scheduled_time: str
    deliver_to: str
    status: str
    created_at: float
    summary: str = ""
    worker_pid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_meeting_url(url: str) -> str | None:
    parsed = urlparse((url or "").strip())
    if parsed.scheme != "https" or not parsed.hostname:
        return "Meeting URL must use https:// with a valid hostname."
    host = parsed.hostname.lower()
    if not any(host == d or host.endswith(f".{d}") for d in ALLOWED_MEET_DOMAINS):
        return f"Unsupported meeting host {host!r}; allowed: {', '.join(ALLOWED_MEET_DOMAINS)}"
    return None


class MeetingWorkerQueue:
    """Durable SQLite queue for autonomous meeting attendance and summarization."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meeting_jobs (
                    job_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    meet_url TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    deliver_to TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    worker_pid INTEGER
                )
                """
            )

    def schedule_job(
        self,
        *,
        meet_url: str,
        scheduled_time: str = "now",
        deliver_to: str = "phone",
        task_type: str = "attend_meet_and_summarize",
        worker_command: str | None = None,
    ) -> MeetingJob:
        err = validate_meeting_url(meet_url)
        if err:
            raise ValueError(err)

        job_id = f"meet_{secrets.token_hex(4)}"
        now = time.time()
        pid: int | None = None
        status = "scheduled"

        # Optional pluggable headless Playwright meeting worker CLI hook
        if worker_command:
            exe = worker_command.strip().split()[0]
            if shutil.which(exe):
                proc = subprocess.Popen(
                    [exe, "--url", meet_url, "--job-id", job_id, "--deliver-to", deliver_to],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                pid = proc.pid
                status = "running"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meeting_jobs (
                    job_id, task_type, meet_url, scheduled_time, deliver_to,
                    status, created_at, summary, worker_pid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?)
                """,
                (job_id, task_type, meet_url.strip(), scheduled_time.strip() or "now", deliver_to.strip() or "phone", status, now, pid),
            )

        return MeetingJob(
            job_id=job_id,
            task_type=task_type,
            meet_url=meet_url.strip(),
            scheduled_time=scheduled_time.strip() or "now",
            deliver_to=deliver_to.strip() or "phone",
            status=status,
            created_at=now,
            worker_pid=pid,
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM meeting_jobs WHERE job_id = ?", (job_id.strip(),)).fetchone()
        return dict(row) if row is not None else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meeting_jobs ORDER BY created_at DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def update_status(self, job_id: str, *, status: str, summary: str = "") -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE meeting_jobs SET status = ?, summary = ? WHERE job_id = ?",
                (status, summary, job_id.strip()),
            )
            return cur.rowcount > 0

    def cancel_job(self, job_id: str, *, reason: str = "Cancelled by user") -> bool:
        """Mark a pending or running meeting worker job as cancelled."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE meeting_jobs SET status = 'cancelled', summary = ? WHERE job_id = ? AND status IN ('scheduled', 'running')",
                (reason, job_id.strip()),
            )
            return cur.rowcount > 0

    def list_active_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List scheduled or currently running meeting worker jobs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meeting_jobs WHERE status IN ('scheduled', 'running') ORDER BY created_at DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, int]:
        """Return counts of meeting jobs grouped by status."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM meeting_jobs GROUP BY status"
            ).fetchall()
        counts = {str(r["status"]): int(r["cnt"]) for r in rows}
        counts["total"] = sum(counts.values())
        return counts

    def complete_job(self, job_id: str, *, summary: str) -> bool:
        """Mark a meeting job completed and persist its extracted summary notes."""
        return self.update_status(job_id, status="completed", summary=summary.strip())
