from __future__ import annotations

import asyncio
import hmac
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.bundler import resolve_job_script
from app.colab_bridge import build_colab_snippet, complete_colab_job
from app.colab_oauth import ColabOAuthManager
from app.colab_runner import ADC_LOGIN_COMMAND, ColabADCRunner, validate_adc_json
from app.config import Settings, load_settings
from app.db import HubDatabase, utc_now_iso
from app.kaggle_runner import KaggleRunner
from app.mcp_handler import MCPHandler
from app.poller import PoolPoller
from app.pool_pack import export_pool_pack, import_pool_pack
from app.schemas import (
    ColabHeartbeatRequest,
    ColabJobCompleteRequest,
    ColabLogUpload,
    GenericMessage,
    JobCreate,
    JobOut,
    PoolOverview,
    SessionCreate,
    SessionOut,
    SessionUpdate,
    UserUsageStat,
)
from app.security import SecretBox, extract_caller_user, verify_hub_token

STATIC_DIR = Path(__file__).parent / "static"
COLAB_AGENT_SCRIPT = Path(__file__).parent.parent / "colab_worker" / "colab_agent.py"


def create_app(custom_settings: Settings | None = None, enable_poller: bool = True) -> FastAPI:
    settings = custom_settings or load_settings()
    secret_box = SecretBox(settings)
    db = HubDatabase(settings, secret_box)
    kaggle_runner = KaggleRunner(settings, db)
    colab_runner = ColabADCRunner(settings, db)
    colab_oauth = ColabOAuthManager()
    poller = PoolPoller(settings, db, kaggle_runner, colab_runner)
    mcp_handler = MCPHandler(settings, db, kaggle_runner, colab_runner)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if enable_poller:
            await poller.start()
        try:
            yield
        finally:
            # Detached Colab VMs intentionally survive Session Hub restarts/offline periods
            # so they can be re-attached on startup (only stopped on completion or explicit Release).
            if enable_poller:
                await poller.stop()

    app = FastAPI(
        title="Session Hub",
        version="1.0.0",
        description="Lightweight multi-session Kaggle & Colab hub with Streamable HTTP MCP for Antigravity.",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def require_auth(request: Request) -> None:
        verify_hub_token(request, settings)

    def require_colab_worker(request: Request, session_name: str | None = None) -> dict[str, Any]:
        token = request.headers.get("x-worker-token", "").strip()
        if not token:
            auth = request.headers.get("authorization", "").strip()
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-Worker-Token header.",
            )
        # Allow master hub token or dedicated per-session worker token
        if hmac.compare_digest(token, settings.access_token):
            if session_name:
                rec = db.get_session_secret_record(session_name)
                if not rec or rec["provider"] != "colab":
                    raise HTTPException(status_code=404, detail="Colab session not found.")
                return rec
            return {"provider": "colab", "name": session_name or ""}

        rec = db.get_session_by_worker_token(token)
        if not rec or rec["provider"] != "colab":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Colab worker token.",
            )
        if session_name and rec["name"] != session_name:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Worker token does not match requested session_name.",
            )
        return rec

    # ------------------------------------------------------------------
    # Health & Built-in Optional Status UI
    # ------------------------------------------------------------------
    boot_id = uuid.uuid4().hex[:12]

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "service": "session-hub", "boot_id": boot_id, "time": utc_now_iso()}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # ------------------------------------------------------------------
    # Pool Overview & Sessions API
    # ------------------------------------------------------------------
    @app.get("/api/overview", response_model=PoolOverview, dependencies=[Depends(require_auth)])
    async def get_overview() -> PoolOverview:
        sessions = db.list_sessions()
        active_jobs = db.list_active_jobs()
        alerts = db.compute_alerts()
        users = db.compute_user_stats()
        total_slots = sum(s.max_concurrent for s in sessions if s.status != "stale")
        used_slots = sum(s.running_jobs for s in sessions if s.status != "stale")
        return PoolOverview(
            total=len(sessions),
            free=sum(1 for s in sessions if s.status == "free"),
            busy=sum(1 for s in sessions if s.status == "busy"),
            stale=sum(1 for s in sessions if s.status == "stale"),
            total_slots=total_slots,
            used_slots=used_slots,
            available_slots=max(0, total_slots - used_slots),
            active_users=sum(1 for u in users if u.active_sessions > 0),
            alerts=alerts,
            sessions=sessions,
            active_jobs=active_jobs,
            users=users,
            server_time=utc_now_iso(),
        )

    @app.get("/api/users/stats", response_model=list[UserUsageStat], dependencies=[Depends(require_auth)])
    async def get_user_stats() -> list[UserUsageStat]:
        return db.compute_user_stats()

    @app.get("/api/sessions", response_model=list[SessionOut], dependencies=[Depends(require_auth)])
    async def list_sessions(provider: str | None = None, status_filter: str | None = None) -> list[SessionOut]:
        return db.list_sessions(provider=provider, status=status_filter)

    @app.post(
        "/api/sessions",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_auth)],
    )
    async def create_session(payload: SessionCreate) -> dict[str, Any]:
        if payload.provider == "colab" and payload.api_key:
            ok_adc, reason = validate_adc_json(payload.api_key)
            if not ok_adc:
                raise HTTPException(status_code=400, detail=reason)
        try:
            session_out, worker_token = db.create_session(payload)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Session '{payload.name}' already exists.",
            ) from exc

        if not payload.is_demo:
            await poller.sync_account_quota(session_out.name)
            session_out = db.get_session(session_out.name) or session_out

        resp: dict[str, Any] = {"session": session_out.model_dump()}
        if worker_token:
            resp["worker_token"] = worker_token
            resp["colab_snippet"] = build_colab_snippet(settings, session_out.name, worker_token)
        return resp

    @app.get("/api/sessions/{name}", response_model=SessionOut, dependencies=[Depends(require_auth)])
    async def get_session(name: str) -> SessionOut:
        s = db.get_session(name)
        if not s:
            raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
        return s

    @app.patch("/api/sessions/{name}", response_model=SessionOut, dependencies=[Depends(require_auth)])
    async def update_session(name: str, payload: SessionUpdate) -> SessionOut:
        s = db.update_session(name, payload)
        if not s:
            raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
        return s

    @app.delete("/api/sessions/{name}", response_model=GenericMessage, dependencies=[Depends(require_auth)])
    async def delete_session(name: str) -> GenericMessage:
        if not db.delete_session(name):
            raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
        return GenericMessage(message=f"Deleted session '{name}'.")

    @app.get("/api/sessions/{name}/colab-snippet", dependencies=[Depends(require_auth)])
    async def get_colab_snippet(name: str) -> dict[str, str]:
        rec = db.get_session_secret_record(name)
        if not rec or rec["provider"] != "colab":
            raise HTTPException(status_code=404, detail=f"Colab session '{name}' not found.")
        return {
            "session_name": name,
            "worker_token": str(rec["worker_token"]),
            "snippet": build_colab_snippet(settings, name, str(rec["worker_token"])),
        }

    @app.post("/api/colab/oauth/start", dependencies=[Depends(require_auth)])
    async def colab_oauth_start() -> dict[str, str]:
        try:
            flow_id, auth_url = colab_oauth.start_flow()
            return {"flow_id": flow_id, "auth_url": auth_url}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed starting Google OAuth: {exc}") from exc

    @app.post(
        "/api/colab/oauth/finish",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_auth)],
    )
    async def colab_oauth_finish(payload: dict[str, Any]) -> dict[str, Any]:
        flow_id = str(payload.get("flow_id") or "").strip()
        code = str(payload.get("code") or "").strip()
        name = str(payload.get("name") or "").strip()
        identity_override = str(payload.get("identity") or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="Account name is required.")
        try:
            adc_json, detected_email = await asyncio.to_thread(colab_oauth.finish_flow, flow_id, code)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        identity = identity_override or detected_email or name
        try:
            session_out, _ = db.create_session(
                SessionCreate(
                    name=name,
                    provider="colab",
                    identity=identity,
                    api_key=adc_json,
                )
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Account '{name}' already exists.",
            ) from exc
        await poller.sync_account_quota(session_out.name)
        session_out = db.get_session(session_out.name) or session_out
        return {"ok": True, "session": session_out.model_dump(), "detected_email": detected_email}

    @app.post("/api/sessions/{name}/sync", dependencies=[Depends(require_auth)])
    async def sync_single_account(name: str) -> dict[str, Any]:
        if not db.get_session(name):
            raise HTTPException(status_code=404, detail=f"Account '{name}' not found.")
        ok, detail = await poller.sync_account_quota(name)
        updated = db.get_session(name)
        return {"ok": ok, "detail": detail, "session": updated.model_dump() if updated else None}

    @app.get("/api/sessions/{name}/colab-usage", dependencies=[Depends(require_auth)])
    async def get_colab_usage(name: str) -> dict[str, Any]:
        rec = db.get_session_secret_record(name)
        if not rec or rec["provider"] != "colab":
            raise HTTPException(status_code=404, detail=f"Colab account '{name}' not found.")
        ok, out = await asyncio.to_thread(colab_runner.check_usage, rec)
        return {"ok": ok, "session_name": name, "output": out}

    @app.post("/api/sessions/{name}/release", response_model=GenericMessage, dependencies=[Depends(require_auth)])
    async def release_session(name: str, job_id: str | None = None) -> GenericMessage:
        target_s = db.get_session(name)
        if not target_s:
            raise HTTPException(status_code=404, detail=f"Session '{name}' not found.")
        rec = db.get_session_secret_record(target_s.name)
        remote_notes: list[str] = []
        jobs_to_cancel = [
            j
            for j in db.list_jobs(session_name=target_s.name, limit=25)
            if j.status in ("queued", "running") and (not job_id or job_id == j.id)
        ]

        # Mark cancelled in DB FIRST to eliminate race conditions with worker threads
        cancelled = db.release_session(target_s.name, job_id=job_id)

        for j in jobs_to_cancel:
            if j.provider == "colab":
                _, note = await asyncio.to_thread(colab_runner.stop_job, j.id, rec)
                remote_notes.append(f"{j.id}: {note}")
            elif j.provider == "kaggle" and rec:
                _, note = await asyncio.to_thread(kaggle_runner.stop_job, rec, j.id)
                remote_notes.append(f"{j.id}: {note}")

        unassigned_orphans = 0
        if not job_id and rec and target_s.provider == "colab" and rec.get("api_key") and not rec.get("is_demo"):
            unassigned_orphans, orphan_notes = await asyncio.to_thread(colab_runner.unassign_all_remote, rec)
            remote_notes.extend(orphan_notes)

        if rec and not rec.get("is_demo"):
            try:
                if target_s.provider == "colab" and rec.get("api_key"):
                    await asyncio.to_thread(colab_runner.sync_live_quota, rec)
                elif target_s.provider == "kaggle" and rec.get("api_key"):
                    await asyncio.to_thread(kaggle_runner.sync_live_quota, rec)
            except Exception:
                pass

        return GenericMessage(
            message=(
                f"Released session '{target_s.name}' "
                f"(cancelled {cancelled} job(s), unassigned {unassigned_orphans} remote Colab VM(s))."
            ),
            data={
                "cancelled_jobs": cancelled,
                "unassigned_remote_vms": unassigned_orphans,
                "remote_notes": remote_notes,
            },
        )

    # ------------------------------------------------------------------
    # Jobs API
    # ------------------------------------------------------------------
    @app.get("/api/jobs", response_model=list[JobOut], dependencies=[Depends(require_auth)])
    async def list_jobs(
        session_name: str | None = None,
        status_filter: str | None = None,
        submitted_by: str | None = None,
        limit: int = 50,
    ) -> list[JobOut]:
        return db.list_jobs(
            session_name=session_name,
            status=status_filter,
            submitted_by=submitted_by,
            limit=limit,
        )

    @app.post("/api/jobs", status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_auth)])
    async def submit_job(payload: JobCreate, request: Request) -> dict[str, Any]:
        caller_user = payload.submitted_by or extract_caller_user(request)
        if payload.session_name:
            target = db.get_session(payload.session_name)
            if not target:
                raise HTTPException(status_code=404, detail=f"Session '{payload.session_name}' not found.")
            if target.running_jobs >= target.max_concurrent:
                raise HTTPException(
                    status_code=409,
                    detail=f"Account '{target.name}' ({target.account_code}) is full ({target.running_jobs}/{target.max_concurrent}).",
                )
            if (
                payload.enable_gpu
                and target.provider == "kaggle"
                and target.quota_synced_at
                and target.quota_limit > 0
                and target.quota_used >= target.quota_limit
            ):
                raise HTTPException(
                    status_code=409,
                    detail=f"Kaggle account '{target.name}' ({target.account_code}) GPU quota full.",
                )
        else:
            target = db.pick_free_session(provider=payload.provider, enable_gpu=payload.enable_gpu)
            if not target:
                raise HTTPException(status_code=409, detail="No free session available.")

        if target.provider == "colab" and target.status == "stale":
            raise HTTPException(
                status_code=409,
                detail=f"Colab session '{target.name}' is stale (offline). Start its Colab worker cell first.",
            )

        try:
            resolved_code, resolved_filename = resolve_job_script(
                code=payload.code,
                script_path=payload.script_path,
                filename=payload.filename,
                repo_path=payload.repo_path,
                repo_exclude=payload.repo_exclude,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = db.create_job(
            session_name=target.name,
            provider=target.provider,
            title=payload.title,
            filename=resolved_filename,
            code=resolved_code,
            command=payload.command,
            enable_gpu=payload.enable_gpu,
            enable_internet=payload.enable_internet,
            accelerator=payload.accelerator,
            competition_slug=payload.competition_slug,
            dataset_sources=payload.dataset_sources,
            submitted_by=caller_user,
        )

        if target.provider == "kaggle":
            rec = db.get_session_secret_record(target.name)
            assert rec is not None
            ok, msg, kernel_ref = await asyncio.to_thread(kaggle_runner.push_job, rec, job.id)
            updated = db.get_job(job.id)
            return {
                "ok": ok,
                "message": msg,
                "kernel_ref": kernel_ref,
                "job": (updated or job).model_dump(),
            }

        rec = db.get_session_secret_record(target.name)
        assert rec is not None
        if rec.get("api_key") or rec.get("is_demo"):
            ok, msg = await asyncio.to_thread(colab_runner.start_job, rec, job.id)
            updated = db.get_job(job.id)
            return {"ok": ok, "message": msg, "job": (updated or job).model_dump()}

        return {
            "ok": True,
            "message": f"Queued job {job.id} for Colab worker '{target.name}'.",
            "job": job.model_dump(),
        }

    @app.get("/api/jobs/{job_id}/logs", dependencies=[Depends(require_auth)])
    async def get_job_logs(job_id: str, refresh: bool = True) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if refresh and job.status in ("queued", "running"):
            rec = db.get_session_secret_record(job.session_name)
            if rec and not rec.get("is_demo"):
                if job.provider == "kaggle":
                    await asyncio.to_thread(kaggle_runner.refresh_job_status, rec, job_id)
                elif job.provider == "colab" and rec.get("api_key"):
                    await asyncio.to_thread(colab_runner.poll_job, rec, job_id)
                job = db.get_job(job_id) or job
        return {"job": job.model_dump(), "logs": db.get_job_logs(job_id) or ""}

    @app.post("/api/jobs/{job_id}/outputs", dependencies=[Depends(require_auth)])
    async def fetch_job_outputs(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        if job.provider == "kaggle":
            rec = db.get_session_secret_record(job.session_name)
            assert rec is not None
            ok, files, detail = await asyncio.to_thread(kaggle_runner.download_outputs, rec, job_id)
            return {"ok": ok, "files": files, "output_dir": job.output_dir, "detail": detail}
        out_dir = Path(job.output_dir or "")
        files = (
            sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
            if out_dir.exists()
            else []
        )
        return {"ok": True, "files": files, "output_dir": job.output_dir}

    @app.post("/api/poll-now", response_model=GenericMessage, dependencies=[Depends(require_auth)])
    async def poll_now() -> GenericMessage:
        res = await poller.poll_once(force_quota_sync=True)
        return GenericMessage(
            message=f"Polled {res['jobs_refreshed']} job(s), synced {res['quotas_synced']} account quota(s).",
            data=res,
        )

    # ------------------------------------------------------------------
    # Encrypted Pool Export / Import (.hubpack)
    # ------------------------------------------------------------------
    @app.post("/api/pool/export", dependencies=[Depends(require_auth)])
    async def api_export_pool(payload: dict[str, Any]) -> dict[str, Any]:
        password = str(payload.get("password") or "")
        try:
            return export_pool_pack(db, password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pool/import", dependencies=[Depends(require_auth)])
    async def api_import_pool(payload: dict[str, Any]) -> dict[str, Any]:
        password = str(payload.get("password") or "")
        pack = payload.get("pack")
        overwrite = bool(payload.get("overwrite", False))
        try:
            res = import_pool_pack(db, pack, password, overwrite=overwrite)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for name in res["imported"] + res["updated"]:
            await poller.sync_account_quota(name)
        return {"ok": True, **res}

    # ------------------------------------------------------------------
    # Demo Seed Endpoint (for instant local testing without real keys)
    # ------------------------------------------------------------------
    @app.post("/api/demo/seed", response_model=GenericMessage, dependencies=[Depends(require_auth)])
    async def seed_demo_data() -> GenericMessage:
        demo_sessions = [
            SessionCreate(
                name="colab-01",
                provider="colab",
                identity="demo-colab-01@example.com",
                gpu_tier="A100 40GB",
                plan_tier="Pro+",
                quota_limit=642.6,
                quota_used=0.0,
                max_concurrent=2,
                description="Demo Colab Pro+ session",
                is_demo=True,
            ),
            SessionCreate(
                name="colab-02",
                provider="colab",
                identity="demo-colab-02@example.com",
                gpu_tier="T4 16GB",
                plan_tier="Pro",
                quota_limit=148.4,
                quota_used=0.0,
                max_concurrent=1,
                description="Demo Colab Pro session",
                is_demo=True,
            ),
            SessionCreate(
                name="kaggle-01",
                provider="kaggle",
                identity="demo_kaggle_user_1",
                gpu_tier="T4 x2",
                plan_tier="comp-eligible",
                quota_limit=30.0,
                quota_used=1.3,
                max_concurrent=2,
                description="Demo Kaggle T4 session",
                is_demo=True,
            ),
            SessionCreate(
                name="kaggle-02",
                provider="kaggle",
                identity="demo_kaggle_user_2",
                gpu_tier="RtxPro6000",
                plan_tier="45h",
                quota_limit=45.0,
                quota_used=12.4,
                max_concurrent=2,
                description="Demo Kaggle RTX Pro 6000 session",
                is_demo=True,
            ),
        ]
        created: list[str] = []
        for s in demo_sessions:
            if not db.get_session(s.name):
                db.create_session(s)
                created.append(s.name)

        # Add one demo stale queued Kaggle job (>15m) so user can see the red queue banner immediately
        existing_jobs = db.list_jobs(session_name="kaggle-02", limit=5)
        if not any(j.queue_alert for j in existing_jobs):
            q_job = db.create_job(
                session_name="kaggle-02",
                provider="kaggle",
                title="demo-queued-run",
                filename="train.py",
                code="print('waiting in queue')",
                command=None,
                enable_gpu=True,
                enable_internet=True,
                accelerator=None,
                competition_slug=None,
                dataset_sources=[],
                submitted_by="demo",
            )
            old_ts = (datetime.now(timezone.utc) - timedelta(minutes=19)).isoformat()
            db.update_job(q_job.id, status="queued", kernel_ref="demo_kaggle_user_2/demo-queued-run", created_at=old_ts)

        return GenericMessage(
            message=f"Seeded {len(created)} demo session(s).",
            data={"created": created},
        )

    # ------------------------------------------------------------------
    # Colab Worker Endpoints (authenticated via per-session X-Worker-Token)
    # ------------------------------------------------------------------
    @app.get("/api/colab/agent-script")
    async def get_colab_agent_script(request: Request) -> PlainTextResponse:
        require_colab_worker(request)
        if not COLAB_AGENT_SCRIPT.exists():
            raise HTTPException(status_code=500, detail="colab_agent.py not found on server.")
        return PlainTextResponse(COLAB_AGENT_SCRIPT.read_text(encoding="utf-8"), media_type="text/x-python")

    @app.post("/api/colab/heartbeat")
    async def colab_heartbeat(payload: ColabHeartbeatRequest, request: Request) -> dict[str, Any]:
        require_colab_worker(request, session_name=payload.session_name)
        updated = db.record_colab_heartbeat(
            session_name=payload.session_name,
            status=payload.status,
            gpu_tier=payload.gpu_tier,
            vram_used_mb=payload.vram_used_mb,
            vram_total_mb=payload.vram_total_mb,
            gpu_util_pct=payload.gpu_util_pct,
            cu_remaining=payload.cu_remaining,
            owner_tag=payload.owner_tag,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Colab session not found.")
        return {"ok": True, "session": updated.model_dump()}

    @app.post("/api/colab/poll")
    async def colab_poll(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        session_name = str(payload.get("session_name", "")).strip()
        if not session_name:
            raise HTTPException(status_code=400, detail="session_name is required.")
        require_colab_worker(request, session_name=session_name)
        job = db.claim_next_colab_job(session_name)
        return {"job": job}

    @app.post("/api/colab/jobs/{job_id}/logs")
    async def colab_upload_logs(job_id: str, payload: ColabLogUpload, request: Request) -> dict[str, Any]:
        raw = db.get_job_raw(job_id)
        if not raw or raw["provider"] != "colab":
            raise HTTPException(status_code=404, detail="Colab job not found.")
        require_colab_worker(request, session_name=raw["session_name"])
        db.append_job_logs(job_id, payload.logs, append=payload.append)
        return {"ok": True}

    @app.post("/api/colab/jobs/{job_id}/complete")
    async def colab_complete(job_id: str, payload: ColabJobCompleteRequest, request: Request) -> dict[str, Any]:
        raw = db.get_job_raw(job_id)
        if not raw or raw["provider"] != "colab":
            raise HTTPException(status_code=404, detail="Colab job not found.")
        require_colab_worker(request, session_name=raw["session_name"])
        updated = complete_colab_job(
            db=db,
            job_id=job_id,
            status=payload.status,
            exit_code=payload.exit_code,
            error_message=payload.error_message,
            logs=payload.logs,
            outputs=payload.outputs,
        )
        return {"ok": True, "job": updated}

    # ------------------------------------------------------------------
    # Streamable HTTP MCP Endpoint (/mcp) for Antigravity
    # ------------------------------------------------------------------
    @app.post("/mcp", dependencies=[Depends(require_auth)])
    async def mcp_post(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
            )

        caller_user = extract_caller_user(request)
        if isinstance(body, list):
            responses: list[dict[str, Any]] = []
            session_id: str | None = None
            for item in body:
                res, sid = await mcp_handler.handle_jsonrpc(item, caller_user=caller_user)
                if sid:
                    session_id = sid
                if res is not None:
                    responses.append(res)
            headers = {"Mcp-Session-Id": session_id} if session_id else {}
            if not responses:
                return Response(status_code=status.HTTP_202_ACCEPTED, headers=headers)
            return JSONResponse(content=responses, headers=headers)

        res, session_id = await mcp_handler.handle_jsonrpc(body, caller_user=caller_user)
        headers = {"Mcp-Session-Id": session_id} if session_id else {}
        if res is None:
            return Response(status_code=status.HTTP_202_ACCEPTED, headers=headers)
        return JSONResponse(content=res, headers=headers)

    @app.delete("/mcp", dependencies=[Depends(require_auth)])
    async def mcp_delete(request: Request) -> Response:
        mcp_handler.close_mcp_session_id(request.headers.get("mcp-session-id"))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
