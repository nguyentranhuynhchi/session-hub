from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.schemas import ActiveSessionChip, JobOut, SessionCreate, SessionOut, SessionUpdate, UserUsageStat
from app.security import SecretBox, generate_worker_token


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def format_duration(seconds: float) -> str:
    secs = max(0, int(seconds))
    hours, rem = divmod(secs, 3600)
    minutes, secs_only = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs_only:02d}s"
    return f"{secs_only}s"


def infer_resource_type(
    provider: str,
    enable_gpu: bool,
    accelerator: str | None,
    session_gpu_tier: str | None,
) -> str:
    acc_raw = (accelerator or "").strip()
    acc = acc_raw.upper().replace("-", "").replace("_", "").replace(" ", "")

    if acc in ("CPU", "NONE") or (not enable_gpu and not acc.startswith("TPU")):
        return "Kaggle CPU" if provider == "kaggle" else "Colab CPU"

    if provider == "kaggle":
        if "TPU" in acc:
            return "Kaggle TPU v3-8"
        if "P100" in acc:
            return "Kaggle P100"
        if "RTXPRO6000" in acc or "RTX6000" in acc:
            return "Kaggle RTX Pro 6000"
        if "L4" in acc:
            return "Kaggle L4 x4"
        if "T4" in acc:
            return "Kaggle T4 x2"
        if session_gpu_tier and session_gpu_tier.strip():
            tier = session_gpu_tier.strip()
            return tier if tier.lower().startswith("kaggle") else f"Kaggle {tier}"
        return "Kaggle T4 x2"

    # Colab
    if acc.startswith("TPU:"):
        tpu = acc_raw.split(":", 1)[1].strip().upper()
        return f"Colab TPU {tpu}"
    if acc in ("V5E1", "V6E1"):
        return f"Colab TPU {acc}"
    for g in ("H100", "A100", "L4", "G4", "T4"):
        if g in acc:
            return f"Colab {g}"
    if session_gpu_tier and session_gpu_tier.strip():
        tier = session_gpu_tier.strip()
        return tier if tier.lower().startswith("colab") else f"Colab {tier}"
    return "Colab T4"


class HubDatabase:
    """Thread-safe SQLite store for accounts, encrypted credentials, jobs, logs, and user stats."""

    def __init__(self, settings: Settings, secret_box: SecretBox) -> None:
        self.settings = settings
        self.secret_box = secret_box
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.settings.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    provider TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'free',
                    gpu_tier TEXT NOT NULL DEFAULT '',
                    plan_tier TEXT,
                    quota_limit REAL NOT NULL DEFAULT 30.0,
                    quota_used REAL NOT NULL DEFAULT 0.0,
                    max_concurrent INTEGER NOT NULL DEFAULT 2,
                    competition_slug TEXT,
                    description TEXT NOT NULL DEFAULT '',
                    api_key_encrypted TEXT,
                    worker_token TEXT,
                    owner_tag TEXT,
                    vram_used_mb INTEGER,
                    vram_total_mb INTEGER,
                    gpu_util_pct INTEGER,
                    last_heartbeat_at TEXT,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    session_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    code TEXT NOT NULL,
                    command TEXT,
                    enable_gpu INTEGER NOT NULL DEFAULT 1,
                    enable_internet INTEGER NOT NULL DEFAULT 1,
                    accelerator TEXT,
                    resource_type TEXT NOT NULL DEFAULT 'GPU',
                    competition_slug TEXT,
                    dataset_sources_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'queued',
                    kernel_ref TEXT,
                    submitted_by TEXT NOT NULL DEFAULT 'anonymous',
                    exit_code INTEGER,
                    error_message TEXT,
                    logs TEXT NOT NULL DEFAULT '',
                    output_dir TEXT,
                    output_files_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (session_name) REFERENCES sessions(name) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_session_status
                ON jobs(session_name, status);

                CREATE INDEX IF NOT EXISTS idx_jobs_submitted_by
                ON jobs(submitted_by);
                """
            )
            # Lightweight migrations for existing hub.db
            job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "resource_type" not in job_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN resource_type TEXT NOT NULL DEFAULT 'GPU'")

            sess_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            for col_name, col_def in [
                ("account_code", "TEXT"),
                ("quota_synced_at", "TEXT"),
                ("quota_reset_at", "TEXT"),
                ("quota_error", "TEXT"),
                ("cu_rate_hourly", "REAL"),
                ("external_active_count", "INTEGER NOT NULL DEFAULT 0"),
                ("eligible_gpus_json", "TEXT NOT NULL DEFAULT '[]'"),
            ]:
                if col_name not in sess_cols:
                    conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_def}")

            # Backfill immutable account_code for any existing rows created before this migration
            missing = conn.execute(
                "SELECT id, provider FROM sessions WHERE account_code IS NULL OR account_code = '' ORDER BY id ASC"
            ).fetchall()
            for r in missing:
                code = self._next_account_code_locked(conn, str(r["provider"]))
                conn.execute("UPDATE sessions SET account_code = ? WHERE id = ?", (code, r["id"]))
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_account_code ON sessions(account_code)"
            )

    def _next_account_code_locked(self, conn: sqlite3.Connection, provider: str) -> str:
        prefix = f"{provider}-"
        rows = conn.execute(
            "SELECT account_code FROM sessions WHERE provider = ? AND account_code IS NOT NULL",
            (provider,),
        ).fetchall()
        max_n = 0
        for r in rows:
            code = str(r["account_code"] or "")
            if code.startswith(prefix):
                tail = code[len(prefix):]
                if tail.isdigit():
                    max_n = max(max_n, int(tail))
        return f"{prefix}{max_n + 1:02d}"

    def _find_session_row_locked(self, conn: sqlite3.Connection, identifier: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM sessions WHERE name = ? OR account_code = ? LIMIT 1",
            (identifier, identifier),
        ).fetchone()

    def _active_job_rows(self, conn: sqlite3.Connection, session_name: str) -> list[sqlite3.Row]:
        return conn.execute(
            "SELECT * FROM jobs WHERE session_name = ? AND status IN ('queued', 'running') ORDER BY created_at ASC",
            (session_name,),
        ).fetchall()

    def _compute_job_elapsed_seconds(self, row: sqlite3.Row) -> float:
        start_dt = parse_iso(row["started_at"]) or parse_iso(row["created_at"])
        if start_dt is None:
            return 0.0
        end_dt = parse_iso(row["finished_at"]) or datetime.now(timezone.utc)
        return max(0.0, (end_dt - start_dt).total_seconds())

    def _row_to_session_out(
        self, conn: sqlite3.Connection, row: sqlite3.Row, include_worker_token_preview: bool = False
    ) -> SessionOut:
        active_rows = self._active_job_rows(conn, row["name"])
        running_jobs = len(active_rows)
        active_chips = [
            ActiveSessionChip(
                job_id=str(jr["id"]),
                title=str(jr["title"]),
                filename=str(jr["filename"]),
                submitted_by=str(jr["submitted_by"] or "anonymous"),
                resource_type=str(jr["resource_type"] or ("GPU" if jr["enable_gpu"] else "CPU")),
                status=jr["status"],
                elapsed_text=format_duration(self._compute_job_elapsed_seconds(jr)),
            )
            for jr in active_rows
        ]

        hb_age_text: str | None = None
        if row["last_heartbeat_at"]:
            dt = parse_iso(row["last_heartbeat_at"])
            if dt is not None:
                delta = (datetime.now(timezone.utc) - dt).total_seconds()
                hb_age_text = f"hb {format_duration(delta)}"

        computed_status = row["status"]
        has_adc = bool(row["api_key_encrypted"])
        if row["provider"] == "kaggle" and row["status"] != "error":
            computed_status = "busy" if running_jobs >= int(row["max_concurrent"]) else "free"
        elif row["provider"] == "colab":
            if has_adc or bool(row["is_demo"]):
                if row["status"] != "error":
                    computed_status = "busy" if running_jobs >= int(row["max_concurrent"]) else "free"
            elif row["last_heartbeat_at"] is None:
                computed_status = "stale"
            else:
                dt = parse_iso(row["last_heartbeat_at"])
                if dt is not None:
                    age = (datetime.now(timezone.utc) - dt).total_seconds()
                    if age > self.settings.colab_stale_seconds:
                        computed_status = "stale"

        preview = None
        if include_worker_token_preview and row["worker_token"]:
            wt = str(row["worker_token"])
            preview = f"{wt[:7]}...{wt[-4:]}" if len(wt) > 12 else wt

        return SessionOut(
            id=int(row["id"]),
            account_code=str(row["account_code"] or f"{row['provider']}-{int(row['id']):02d}"),
            name=str(row["name"]),
            provider=row["provider"],
            identity=str(row["identity"]),
            status=computed_status,
            gpu_tier=str(row["gpu_tier"] or ""),
            plan_tier=row["plan_tier"],
            eligible_gpus=json.loads(row["eligible_gpus_json"] or "[]"),
            quota_limit=float(row["quota_limit"]),
            quota_used=float(row["quota_used"]),
            quota_synced_at=row["quota_synced_at"],
            quota_reset_at=row["quota_reset_at"],
            quota_error=row["quota_error"],
            cu_rate_hourly=row["cu_rate_hourly"],
            external_active_count=int(row["external_active_count"] or 0),
            max_concurrent=int(row["max_concurrent"]),
            running_jobs=running_jobs,
            active_sessions=active_chips,
            competition_slug=row["competition_slug"],
            description=str(row["description"] or ""),
            owner_tag=row["owner_tag"],
            vram_used_mb=row["vram_used_mb"],
            vram_total_mb=row["vram_total_mb"],
            gpu_util_pct=row["gpu_util_pct"],
            last_heartbeat_at=row["last_heartbeat_at"],
            heartbeat_age_text=hb_age_text,
            is_demo=bool(row["is_demo"]),
            has_credentials=bool(row["api_key_encrypted"]) or bool(row["worker_token"]),
            worker_token_preview=preview,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _row_to_job_out(self, row: sqlite3.Row) -> JobOut:
        queued_minutes = 0.0
        if row["status"] == "queued":
            dt = parse_iso(row["created_at"])
            if dt is not None:
                queued_minutes = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 60.0)
        elapsed_secs = self._compute_job_elapsed_seconds(row)
        queue_alert = row["status"] == "queued" and queued_minutes >= float(self.settings.queue_alert_minutes)
        output_files = json.loads(row["output_files_json"] or "[]")
        res_type = str(row["resource_type"] or ("GPU" if row["enable_gpu"] else "CPU"))
        return JobOut(
            id=str(row["id"]),
            session_name=str(row["session_name"]),
            provider=row["provider"],
            title=str(row["title"]),
            filename=str(row["filename"]),
            resource_type=res_type,
            status=row["status"],
            kernel_ref=row["kernel_ref"],
            submitted_by=str(row["submitted_by"] or "anonymous"),
            queued_minutes=round(queued_minutes, 1),
            elapsed_minutes=round(elapsed_secs / 60.0, 2),
            elapsed_text=format_duration(elapsed_secs),
            queue_alert=queue_alert,
            exit_code=row["exit_code"],
            error_message=row["error_message"],
            output_dir=row["output_dir"],
            output_files=output_files,
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            updated_at=str(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # Accounts (Sessions) CRUD
    # ------------------------------------------------------------------
    def create_session(self, payload: SessionCreate) -> tuple[SessionOut, str | None]:
        now = utc_now_iso()
        encrypted_key = self.secret_box.encrypt(payload.api_key) if payload.api_key else None
        worker_token = generate_worker_token() if (payload.provider == "colab" and not payload.api_key) else None
        has_direct_cred = bool(payload.api_key) or payload.provider == "kaggle" or payload.is_demo
        initial_status = "free" if has_direct_cred else "stale"
        last_hb = now if (payload.provider == "colab" and payload.is_demo) else None
        max_conc = payload.max_concurrent if payload.provider == "kaggle" else min(payload.max_concurrent, 2)

        with self._lock, self._connect() as conn:
            account_code = self._next_account_code_locked(conn, payload.provider)
            conn.execute(
                """
                INSERT INTO sessions (
                    account_code, name, provider, identity, status, gpu_tier, plan_tier,
                    quota_limit, quota_used, max_concurrent, competition_slug,
                    description, api_key_encrypted, worker_token, last_heartbeat_at,
                    is_demo, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_code,
                    payload.name,
                    payload.provider,
                    payload.identity,
                    initial_status,
                    payload.gpu_tier,
                    payload.plan_tier,
                    payload.quota_limit,
                    payload.quota_used,
                    max_conc,
                    payload.competition_slug,
                    payload.description,
                    encrypted_key,
                    worker_token,
                    last_hb,
                    int(payload.is_demo),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM sessions WHERE name = ?", (payload.name,)).fetchone()
            return self._row_to_session_out(conn, row, include_worker_token_preview=True), worker_token

    def list_sessions(
        self, provider: str | None = None, status: str | None = None
    ) -> list[SessionOut]:
        with self._lock, self._connect() as conn:
            query = "SELECT * FROM sessions"
            params: list[Any] = []
            if provider:
                query += " WHERE provider = ?"
                params.append(provider)
            query += " ORDER BY provider ASC, account_code ASC, name ASC"
            rows = conn.execute(query, params).fetchall()
            items = [self._row_to_session_out(conn, r, include_worker_token_preview=True) for r in rows]
            if status:
                items = [s for s in items if s.status == status]
            return items

    def get_session(self, name: str) -> SessionOut | None:
        with self._lock, self._connect() as conn:
            row = self._find_session_row_locked(conn, name)
            if not row:
                return None
            return self._row_to_session_out(conn, row, include_worker_token_preview=True)

    def get_session_secret_record(self, name: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = self._find_session_row_locked(conn, name)
            if not row:
                return None
            rec = dict(row)
            rec["api_key"] = (
                self.secret_box.decrypt(rec["api_key_encrypted"])
                if rec.get("api_key_encrypted")
                else ""
            )
            return rec

    def get_session_by_worker_token(self, worker_token: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE worker_token = ?", (worker_token,)
            ).fetchone()
            return dict(row) if row else None

    def update_session(self, name: str, payload: SessionUpdate) -> SessionOut | None:
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM sessions WHERE name = ?", (name,)).fetchone()
            if not existing:
                return None
            updates: dict[str, Any] = {"updated_at": utc_now_iso()}
            for field in (
                "gpu_tier",
                "plan_tier",
                "quota_limit",
                "quota_used",
                "max_concurrent",
                "competition_slug",
                "description",
                "status",
            ):
                val = getattr(payload, field)
                if val is not None:
                    updates[field] = val
            if payload.api_key is not None:
                updates["api_key_encrypted"] = self.secret_box.encrypt(payload.api_key)

            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            values = list(updates.values()) + [name]
            conn.execute(f"UPDATE sessions SET {set_clause} WHERE name = ?", values)
            row = conn.execute("SELECT * FROM sessions WHERE name = ?", (name,)).fetchone()
            return self._row_to_session_out(conn, row, include_worker_token_preview=True)

    def delete_session(self, name: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE name = ?", (name,))
            return cur.rowcount > 0

    def update_live_quota(
        self,
        name: str,
        *,
        quota_used: float | None = None,
        quota_limit: float | None = None,
        quota_reset_at: str | None = None,
        cu_rate_hourly: float | None = None,
        external_active_count: int | None = None,
        plan_tier: str | None = None,
        eligible_gpus: list[str] | None = None,
        max_concurrent: int | None = None,
        competition_slug: str | None = None,
        quota_error: str | None = None,
    ) -> SessionOut | None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = self._find_session_row_locked(conn, name)
            if not existing:
                return None
            actual_name = str(existing["name"])
            updates: dict[str, Any] = {
                "quota_synced_at": now,
                "quota_error": quota_error,
                "updated_at": now,
            }
            if quota_used is not None:
                updates["quota_used"] = round(float(quota_used), 2)
            if quota_limit is not None:
                updates["quota_limit"] = round(float(quota_limit), 2)
            if quota_reset_at is not None:
                updates["quota_reset_at"] = quota_reset_at
            if cu_rate_hourly is not None:
                updates["cu_rate_hourly"] = round(float(cu_rate_hourly), 3)
            if external_active_count is not None:
                updates["external_active_count"] = max(0, int(external_active_count))
            if plan_tier is not None:
                updates["plan_tier"] = plan_tier
            if eligible_gpus is not None:
                updates["eligible_gpus_json"] = json.dumps(eligible_gpus)
            if max_concurrent is not None:
                updates["max_concurrent"] = max(1, int(max_concurrent))
            if competition_slug is not None:
                updates["competition_slug"] = competition_slug

            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            conn.execute(
                f"UPDATE sessions SET {set_clause} WHERE name = ?",
                list(updates.values()) + [actual_name],
            )
            row = conn.execute("SELECT * FROM sessions WHERE name = ?", (actual_name,)).fetchone()
            return self._row_to_session_out(conn, row, include_worker_token_preview=True)

    def record_colab_heartbeat(
        self,
        session_name: str,
        status: str,
        gpu_tier: str | None = None,
        vram_used_mb: int | None = None,
        vram_total_mb: int | None = None,
        gpu_util_pct: int | None = None,
        cu_remaining: float | None = None,
        owner_tag: str | None = None,
    ) -> SessionOut | None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM sessions WHERE name = ?", (session_name,)).fetchone()
            if not existing:
                return None
            updates: dict[str, Any] = {
                "status": status,
                "last_heartbeat_at": now,
                "updated_at": now,
            }
            if gpu_tier:
                updates["gpu_tier"] = gpu_tier
            if vram_used_mb is not None:
                updates["vram_used_mb"] = vram_used_mb
            if vram_total_mb is not None:
                updates["vram_total_mb"] = vram_total_mb
            if gpu_util_pct is not None:
                updates["gpu_util_pct"] = gpu_util_pct
            if cu_remaining is not None:
                updates["quota_limit"] = cu_remaining
            if owner_tag is not None:
                updates["owner_tag"] = owner_tag

            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            conn.execute(
                f"UPDATE sessions SET {set_clause} WHERE name = ?",
                list(updates.values()) + [session_name],
            )
            # If Colab reports a concrete GPU via nvidia-smi, attach it to currently running Colab jobs
            if gpu_tier:
                conn.execute(
                    "UPDATE jobs SET resource_type = ? WHERE session_name = ? AND provider = 'colab' AND status IN ('queued', 'running') AND resource_type IN ('Colab GPU', 'GPU')",
                    (gpu_tier, session_name),
                )
            row = conn.execute("SELECT * FROM sessions WHERE name = ?", (session_name,)).fetchone()
            return self._row_to_session_out(conn, row, include_worker_token_preview=True)

    def pick_free_session(
        self, provider: str | None = None, enable_gpu: bool = True
    ) -> SessionOut | None:
        sessions = self.list_sessions(provider=provider, status="free")
        eligible: list[SessionOut] = []
        for s in sessions:
            if s.quota_error:
                continue
            if s.running_jobs >= s.max_concurrent:
                continue
            if (
                enable_gpu
                and s.provider == "kaggle"
                and s.quota_synced_at
                and s.quota_limit > 0
                and s.quota_used >= s.quota_limit
            ):
                continue
            eligible.append(s)
        if not eligible:
            return None

        def _tier_rank(s: SessionOut) -> int:
            pt = (s.plan_tier or "").lower()
            if s.provider == "colab" and "+" in pt:
                return 0  # Pro+
            if s.provider == "colab" and pt == "pro":
                return 1  # Pro
            if s.provider == "kaggle":
                return 2  # Kaggle
            return 3  # Colab Normal

        eligible.sort(key=lambda s: (_tier_rank(s), s.running_jobs, s.account_code))
        return eligible[0]

    # ------------------------------------------------------------------
    # Jobs (Training Sessions) CRUD
    # ------------------------------------------------------------------
    def create_job(
        self,
        session_name: str,
        provider: str,
        title: str,
        filename: str,
        code: str,
        command: str | None,
        enable_gpu: bool,
        enable_internet: bool,
        accelerator: str | None,
        competition_slug: str | None,
        dataset_sources: list[str],
        submitted_by: str,
    ) -> JobOut:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        out_dir = str((self.settings.outputs_dir / job_id).resolve())
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        caller = (submitted_by or "anonymous").strip() or "anonymous"

        with self._lock, self._connect() as conn:
            sess = conn.execute("SELECT gpu_tier FROM sessions WHERE name = ?", (session_name,)).fetchone()
            session_gpu_tier = sess["gpu_tier"] if sess else ""
            res_type = infer_resource_type(provider, enable_gpu, accelerator, session_gpu_tier)

            conn.execute(
                """
                INSERT INTO jobs (
                    id, session_name, provider, title, filename, code, command,
                    enable_gpu, enable_internet, accelerator, resource_type, competition_slug,
                    dataset_sources_json, status, submitted_by, output_dir,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)
                """,
                (
                    job_id,
                    session_name,
                    provider,
                    title,
                    filename,
                    code,
                    command,
                    int(enable_gpu),
                    int(enable_internet),
                    accelerator,
                    res_type,
                    competition_slug,
                    json.dumps(dataset_sources),
                    caller,
                    out_dir,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job_out(row)

    def get_job(self, job_id: str) -> JobOut | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job_out(row) if row else None

    def get_job_raw(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_jobs(
        self,
        session_name: str | None = None,
        status: str | None = None,
        submitted_by: str | None = None,
        limit: int = 50,
    ) -> list[JobOut]:
        with self._lock, self._connect() as conn:
            clauses: list[str] = []
            params: list[Any] = []
            if session_name:
                clauses.append("session_name = ?")
                params.append(session_name)
            if status:
                clauses.append("status = ?")
                params.append(status)
            if submitted_by:
                clauses.append("submitted_by = ?")
                params.append(submitted_by)
            where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(max(1, min(limit, 200)))
            rows = conn.execute(
                f"SELECT * FROM jobs{where} ORDER BY created_at DESC LIMIT ?", params
            ).fetchall()
            return [self._row_to_job_out(r) for r in rows]

    def list_active_jobs(self) -> list[JobOut]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_job_out(r) for r in rows]

    def claim_next_colab_job(self, session_name: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE session_name = ? AND provider = 'colab' AND status = 'queued'
                ORDER BY created_at ASC LIMIT 1
                """,
                (session_name,),
            ).fetchone()
            if not row:
                return None
            sess = conn.execute("SELECT gpu_tier FROM sessions WHERE name = ?", (session_name,)).fetchone()
            live_gpu = (sess["gpu_tier"] if sess else "") or row["resource_type"]
            conn.execute(
                "UPDATE jobs SET status = 'running', resource_type = ?, started_at = ?, updated_at = ? WHERE id = ?",
                (live_gpu, now, now, row["id"]),
            )
            conn.execute(
                "UPDATE sessions SET status = 'busy', updated_at = ? WHERE name = ?",
                (now, session_name),
            )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
            return dict(updated)

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        kernel_ref: str | None = None,
        resource_type: str | None = None,
        exit_code: int | None = None,
        error_message: str | None = None,
        output_files: list[str] | None = None,
        created_at: str | None = None,
    ) -> JobOut | None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not existing:
                return None
            updates: dict[str, Any] = {"updated_at": now}
            if status is not None:
                updates["status"] = status
                if status == "running" and not existing["started_at"]:
                    updates["started_at"] = now
                if status in ("complete", "error", "cancelled"):
                    updates["finished_at"] = now
            if kernel_ref is not None:
                updates["kernel_ref"] = kernel_ref
            if resource_type is not None:
                updates["resource_type"] = resource_type
            if exit_code is not None:
                updates["exit_code"] = exit_code
            if error_message is not None:
                updates["error_message"] = error_message
            if output_files is not None:
                updates["output_files_json"] = json.dumps(output_files)
            if created_at is not None:
                updates["created_at"] = created_at

            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            conn.execute(
                f"UPDATE jobs SET {set_clause} WHERE id = ?",
                list(updates.values()) + [job_id],
            )
            if status in ("complete", "error", "cancelled"):
                active = len(self._active_job_rows(conn, existing["session_name"]))
                if active == 0:
                    conn.execute(
                        "UPDATE sessions SET status = 'free', updated_at = ? WHERE name = ? AND status = 'busy'",
                        (now, existing["session_name"]),
                    )
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job_out(row)

    def append_job_logs(self, job_id: str, text: str, append: bool = True) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            if append:
                conn.execute(
                    "UPDATE jobs SET logs = logs || ?, updated_at = ? WHERE id = ?",
                    (text, now, job_id),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET logs = ?, updated_at = ? WHERE id = ?",
                    (text, now, job_id),
                )

    def get_job_logs(self, job_id: str) -> str | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT logs FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return str(row["logs"]) if row else None

    def release_session(self, session_name: str, job_id: str | None = None) -> int:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            if job_id:
                cur = conn.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ?, updated_at = ? WHERE id = ? AND session_name = ? AND status IN ('queued', 'running')",
                    (now, now, job_id, session_name),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ?, updated_at = ? WHERE session_name = ? AND status IN ('queued', 'running')",
                    (now, now, session_name),
                )
            active_left = len(self._active_job_rows(conn, session_name))
            if active_left == 0:
                conn.execute(
                    "UPDATE sessions SET status = 'free', updated_at = ? WHERE name = ? AND status = 'busy'",
                    (now, session_name),
                )
            return cur.rowcount

    def compute_user_stats(self) -> list[UserUsageStat]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()

        agg: dict[str, dict[str, Any]] = {}
        for r in rows:
            user = str(r["submitted_by"] or "anonymous").strip() or "anonymous"
            entry = agg.setdefault(
                user,
                {
                    "active": 0,
                    "total": 0,
                    "completed": 0,
                    "error": 0,
                    "seconds": 0.0,
                    "resources": set(),
                    "last_active_at": None,
                },
            )
            entry["total"] += 1
            st = r["status"]
            if st in ("queued", "running"):
                entry["active"] += 1
            elif st == "complete":
                entry["completed"] += 1
            elif st == "error":
                entry["error"] += 1
            entry["seconds"] += self._compute_job_elapsed_seconds(r)
            res_type = str(r["resource_type"] or ("GPU" if r["enable_gpu"] else "CPU"))
            entry["resources"].add(res_type)
            if entry["last_active_at"] is None:
                entry["last_active_at"] = str(r["updated_at"])

        sessions = self.list_sessions()
        pool_total_slots = sum(s.max_concurrent for s in sessions if s.status != "stale")

        stats: list[UserUsageStat] = []
        for user, v in agg.items():
            if pool_total_slots > 0:
                slot_pct = round(min(100.0, (v["active"] / pool_total_slots) * 100.0), 1)
            else:
                slot_pct = 0.0
            stats.append(
                UserUsageStat(
                    user=user,
                    active_sessions=v["active"],
                    total_sessions=v["total"],
                    completed_sessions=v["completed"],
                    error_sessions=v["error"],
                    total_minutes=round(v["seconds"] / 60.0, 2),
                    active_slot_pct=slot_pct,
                    pool_total_slots=pool_total_slots,
                    resources_used=sorted(v["resources"]),
                    last_active_at=v["last_active_at"],
                )
            )

        stats.sort(key=lambda u: (-u.active_sessions, -u.total_minutes, -u.total_sessions, u.user))
        return stats

    def compute_alerts(self) -> list[str]:
        alerts: list[str] = []
        for job in self.list_active_jobs():
            if job.provider == "kaggle" and job.queue_alert:
                alerts.append(
                    f"Kaggle queue >= {int(job.queued_minutes)}m on {job.session_name} "
                    f"({job.id} · {job.submitted_by})."
                )
        return alerts
