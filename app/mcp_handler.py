from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from app.bundler import resolve_job_script
from app.colab_bridge import build_colab_snippet
from app.colab_runner import ADC_LOGIN_COMMAND, ColabADCRunner
from app.config import Settings
from app.db import HubDatabase
from app.kaggle_runner import KaggleRunner
from app.schemas import JobCreate

MCP_PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "session-hub", "version": "1.1.0"}
MCP_INSTRUCTIONS = (
    "Session Hub manages multiple Kaggle and headless Google Colab accounts for remote GPU/CPU execution.\n"
    "Key operational rules:\n"
    "1. `session_name` accepts either the account's display name (e.g. 'AccLau', 'Dat') or its immutable `account_code` (e.g. 'colab-02', 'kaggle-03'). Omit `session_name` to auto-select the best available slot.\n"
    "2. Kaggle RTX Pro 6000 (96 GB, `accelerator='NvidiaRtxPro6000'` or `'RtxPro6000'`) requires a competition-eligible account (e.g. `generalist-gaming-agent`) AND `enable_internet=false`. Session Hub automatically sets `enable_internet=false` and verifies `machineShape` after push; pass datasets/weights via `dataset_sources` and bundle local code with `repo_path` + `script_path`.\n"
    "3. You can pass `script_path` (local `.py` file on disk) instead of pasting large inline `code`, and pass `repo_path` (local repo folder) to auto-zip & embed the current repo (~50-200 KB, skipping `.git`/weights/data) so it extracts into `SESSION_HUB_REPO_DIR` (`/_repo`, auto-added to `sys.path` and `cwd`) before your script runs — works on both offline Kaggle RTX Pro 6000 and Colab.\n"
    "4. Headless Colab runs launch detached inside the remote VM (`colab new` + `nohup` wrapper) so they SURVIVE laptop sleep, temporary network drops, and Session Hub restarts — on reconnect, `get_job_logs` and the poller automatically re-attach to the live VM and pull missed logs, then shut down the VM once the script finishes. Always save checkpoints/artifacts to external storage (Google Drive, GitHub, HuggingFace) inside your script because the VM is destroyed after completion. `download_job_outputs` fetches saved files from Kaggle kernels.\n"
    "5. Both stdout and stderr (including child `subprocess.run` commands) are captured live into the remote log file and streamed incrementally into `get_job_logs`.\n"
    "6. If Colab returns HTTP 503 for `A100` or `L4`, fall back to `L4`/`T4` or another free account.\n"
    "7. `cancel_or_release_session` truly stops remote compute: deletes the remote Kaggle kernel (`delete_kernel`) and unassigns remote Colab VMs (`/tun/m/unassign`, including orphan cloud VMs when `job_id` is omitted).\n"
    "8. Call `sync_accounts` whenever you need an immediate live refresh of quotas, active Colab VMs, or newly joined Kaggle competitions.\n"
    "9. Use `list_kaggle_datasets` to inspect existing private/public datasets on a Kaggle account, and `upload_kaggle_dataset` to create or update a Kaggle dataset from a local folder or file (ideal before pushing offline RTX Pro 6000 kernels)."
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "list_sessions",
        "description": (
            "List all registered Kaggle accounts and Colab sessions in Session Hub, including live "
            "status (free/busy/stale/error), GPU tier, quota/VRAM usage, active job counts, and any queue alerts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "enum": ["kaggle", "colab"],
                    "description": "Optional filter by provider.",
                },
                "status": {
                    "type": "string",
                    "enum": ["free", "busy", "stale", "error"],
                    "description": "Optional filter by live status.",
                },
            },
        },
    },
    {
        "name": "get_session_status",
        "description": "Get detailed live status, GPU/VRAM info, and recent jobs for a specific Kaggle or Colab session.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Name of the session (e.g. 'kaggle-01' or 'colab-01').",
                },
            },
            "required": ["session_name"],
        },
    },
    {
        "name": "run_on_session",
        "description": (
            "Submit a Python training/evaluation script to run headlessly on a specific Kaggle or Colab (ADC) account, "
            "or omit session_name to automatically select an available account. On Kaggle, pushes a private kernel via "
            "isolated API credentials. On Colab (ADC), provisions a fresh headless Colab VM (T4/L4/A100/H100/CPU) via "
            "google-colab-cli without a browser and streams logs back."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Inline Python script source code to execute. Optional if script_path is provided.",
                },
                "script_path": {
                    "type": "string",
                    "description": "Local filesystem path to a .py script to read directly from disk (avoids pasting large scripts into MCP JSON).",
                },
                "repo_path": {
                    "type": "string",
                    "description": "Optional local project/repo directory to zip & embed into the script (auto-excludes .git/weights/data, extracts to SESSION_HUB_REPO_DIR and sets cwd + sys.path). Ideal for offline Kaggle RTX Pro 6000 or testing uncommitted local code on Colab.",
                },
                "repo_exclude": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra glob patterns to exclude when bundling repo_path.",
                },
                "session_name": {
                    "type": "string",
                    "description": "Target session name. If omitted, picks the best available free session.",
                },
                "provider": {
                    "type": "string",
                    "enum": ["kaggle", "colab"],
                    "description": "When session_name is omitted, restrict auto-selection to this provider.",
                },
                "title": {
                    "type": "string",
                    "description": "Short run title (used as Kaggle kernel title prefix).",
                    "default": "training-run",
                },
                "filename": {
                    "type": "string",
                    "description": "Script filename (default 'train.py').",
                    "default": "train.py",
                },
                "command": {
                    "type": "string",
                    "description": "Optional custom shell command for Colab sessions (default: python <filename>).",
                },
                "enable_gpu": {
                    "type": "boolean",
                    "description": "Enable GPU accelerator on Kaggle (default true).",
                    "default": True,
                },
                "enable_internet": {
                    "type": "boolean",
                    "description": "Enable internet access in Kaggle kernel (default true).",
                    "default": True,
                },
                "accelerator": {
                    "type": "string",
                    "description": "Requested GPU/resource type for this session. Colab: 'T4', 'L4', 'G4', 'A100', 'H100', 'TPU:V5E1', 'CPU'. Kaggle: 'RtxPro6000' (96GB via joined competition), 'L4x4', 'T4x2', 'P100', 'TPU', 'CPU'.",
                },
                "competition_slug": {
                    "type": "string",
                    "description": "Optional Kaggle competition slug to attach to the kernel.",
                },
                "dataset_sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of Kaggle dataset slugs (owner/dataset).",
                },
            },
        },
    },
    {
        "name": "list_jobs",
        "description": "List recent and active jobs across Kaggle and Colab sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": ["queued", "running", "complete", "error", "cancelled"],
                },
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "get_job_logs",
        "description": "Refresh status (if Kaggle) and read live logs, exit code, and error details for a job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID (e.g. 'job_a1b2c3d4e5')."},
                "refresh": {
                    "type": "boolean",
                    "default": True,
                    "description": "Poll Kaggle API for latest status before returning logs.",
                },
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "download_job_outputs",
        "description": (
            "Download output artifacts from Kaggle (or list uploaded outputs from Colab) into Session Hub's output directory "
            "and return the file list plus previews of small text/JSON metric files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Job ID to download outputs for."},
            },
            "required": ["job_id"],
        },
    },
    {
        "name": "cancel_or_release_session",
        "description": (
            "Terminate active remote session(s) on Kaggle (deletes the remote kernel so GPU quota stops burning) "
            "or Colab (stops local CLI + unassigns remote Colab VMs via /tun/m/unassign, including orphan VMs when job_id is omitted) "
            "and release the account slot back to free."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Account display name or account_code (e.g. 'colab-02', 'kaggle-01')."},
                "job_id": {"type": "string", "description": "Optional specific job ID to cancel. Omit to stop all jobs and orphan cloud VMs on this account."},
            },
            "required": ["session_name"],
        },
    },
    {
        "name": "sync_accounts",
        "description": (
            "Immediately sync live quotas, eligible GPUs, active remote Colab VMs, and Kaggle competition eligibility "
            "for one account or the entire pool."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Optional account name or account_code. Omit to sync all accounts.",
                },
            },
        },
    },
    {
        "name": "list_kaggle_datasets",
        "description": (
            "List Kaggle datasets belonging to a registered Kaggle account (private & public by default) "
            "or search Kaggle datasets using that account's isolated credentials."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Kaggle account display name or account_code (e.g. 'kaggle-01' or 'Quan').",
                },
                "search": {
                    "type": "string",
                    "description": "Optional search filter term.",
                },
                "mine": {
                    "type": "boolean",
                    "default": True,
                    "description": "If true (default), list only datasets owned by this account (includes private).",
                },
                "page": {
                    "type": "integer",
                    "default": 1,
                    "description": "Page number (default 1).",
                },
            },
            "required": ["session_name"],
        },
    },
    {
        "name": "upload_kaggle_dataset",
        "description": (
            "Create or update a Kaggle dataset from a local file (e.g. .zip) or directory using a registered "
            "Kaggle account's isolated credentials. Stages files into a temp folder without modifying source_path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Kaggle account display name or account_code (e.g. 'kaggle-01' or 'Quan').",
                },
                "source_path": {
                    "type": "string",
                    "description": "Absolute path to a local file (e.g. .zip) or directory to upload.",
                },
                "slug": {
                    "type": "string",
                    "description": "Optional dataset slug (lowercase letters, digits, hyphens; min 6 chars). Defaults to slugified title or source filename.",
                },
                "title": {
                    "type": "string",
                    "description": "Optional dataset title (6-50 chars). Defaults to slug.",
                },
                "is_private": {
                    "type": "boolean",
                    "default": True,
                    "description": "Create as private dataset (default true).",
                },
                "dir_mode": {
                    "type": "string",
                    "enum": ["zip", "tar", "skip"],
                    "default": "zip",
                    "description": "How Kaggle CLI packages subdirectories ('zip' recommended for nested folders).",
                },
                "version_notes": {
                    "type": "string",
                    "default": "Updated via Session Hub",
                    "description": "Version message used when updating an existing dataset.",
                },
                "update_if_exists": {
                    "type": "boolean",
                    "default": True,
                    "description": "If true (default), automatically publish a new version when the slug already exists.",
                },
                "owner_username": {
                    "type": "string",
                    "description": "Optional explicit Kaggle handle override for dataset-metadata.json (auto-detected if omitted).",
                },
            },
            "required": ["session_name", "source_path"],
        },
    },
]


class MCPHandler:
    """Handles MCP JSON-RPC 2.0 requests over Streamable HTTP (/mcp)."""

    def __init__(
        self,
        settings: Settings,
        db: HubDatabase,
        kaggle_runner: KaggleRunner,
        colab_runner: ColabADCRunner,
    ) -> None:
        self.settings = settings
        self.db = db
        self.kaggle_runner = kaggle_runner
        self.colab_runner = colab_runner
        self._sessions: set[str] = set()

    def create_mcp_session_id(self) -> str:
        sid = uuid.uuid4().hex
        self._sessions.add(sid)
        return sid

    def close_mcp_session_id(self, sid: str | None) -> None:
        if sid:
            self._sessions.discard(sid)

    async def handle_jsonrpc(
        self, payload: dict[str, Any], caller_user: str = "anonymous"
    ) -> tuple[dict[str, Any] | None, str | None]:
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}

        # Notifications have no id and require no JSON-RPC response body
        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            return None, None

        if method == "initialize":
            sid = self.create_mcp_session_id()
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": SERVER_INFO,
                        "instructions": MCP_INSTRUCTIONS,
                    },
                },
                sid,
            )

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}, None

        if method == "tools/list":
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": TOOL_DEFINITIONS},
                },
                None,
            )

        if method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            try:
                result_obj = await self._call_tool(tool_name, arguments, caller_user=caller_user)
                return (
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(result_obj, ensure_ascii=False, indent=2),
                                }
                            ],
                            "isError": False,
                        },
                    },
                    None,
                )
            except Exception as exc:
                return (
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    },
                    None,
                )

        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            },
            None,
        )

    async def _call_tool(
        self, name: str, args: dict[str, Any], caller_user: str = "anonymous"
    ) -> dict[str, Any]:
        if name == "list_sessions":
            sessions = self.db.list_sessions(
                provider=args.get("provider"),
                status=args.get("status"),
            )
            alerts = self.db.compute_alerts()
            return {
                "count": len(sessions),
                "alerts": alerts,
                "sessions": [s.model_dump() for s in sessions],
            }

        if name == "get_session_status":
            sname = str(args["session_name"])
            session = self.db.get_session(sname)
            if not session:
                raise ValueError(f"Session '{sname}' not found.")
            jobs = self.db.list_jobs(session_name=sname, limit=10)
            return {
                "session": session.model_dump(),
                "recent_jobs": [j.model_dump() for j in jobs],
            }

        if name == "run_on_session":
            req = JobCreate(**args)
            if req.session_name:
                target = self.db.get_session(req.session_name)
                if not target:
                    raise ValueError(f"Session '{req.session_name}' not found.")
                if target.running_jobs >= target.max_concurrent:
                    raise ValueError(
                        f"Account '{target.name}' ({target.account_code}) is full "
                        f"({target.running_jobs}/{target.max_concurrent} active sessions). "
                        "Omit session_name to auto-pick another available account or wait for a slot."
                    )
                if (
                    req.enable_gpu
                    and target.provider == "kaggle"
                    and target.quota_synced_at
                    and target.quota_limit > 0
                    and target.quota_used >= target.quota_limit
                ):
                    raise ValueError(
                        f"Kaggle account '{target.name}' ({target.account_code}) has exhausted its weekly GPU quota "
                        f"({target.quota_used:.1f}/{target.quota_limit:.0f}h). Choose another account or run with enable_gpu=false."
                    )
            else:
                target = self.db.pick_free_session(provider=req.provider, enable_gpu=req.enable_gpu)
                if not target:
                    raise ValueError(
                        "No available session slot across the pool (all eligible accounts are full or out of GPU quota)."
                    )

            if target.provider == "colab" and target.status == "stale":
                raise ValueError(
                    f"Colab session '{target.name}' is currently STALE (offline). "
                    "Open the Colab notebook and run the worker cell first."
                )

            resolved_code, resolved_filename = resolve_job_script(
                code=req.code,
                script_path=req.script_path,
                filename=req.filename,
                repo_path=req.repo_path,
                repo_exclude=req.repo_exclude,
            )

            job = self.db.create_job(
                session_name=target.name,
                provider=target.provider,
                title=req.title,
                filename=resolved_filename,
                code=resolved_code,
                command=req.command,
                enable_gpu=req.enable_gpu,
                enable_internet=req.enable_internet,
                accelerator=req.accelerator,
                competition_slug=req.competition_slug,
                dataset_sources=req.dataset_sources,
                submitted_by=req.submitted_by or caller_user,
            )

            if target.provider == "kaggle":
                rec = self.db.get_session_secret_record(target.name)
                assert rec is not None
                ok, msg, kernel_ref = await asyncio.to_thread(
                    self.kaggle_runner.push_job, rec, job.id
                )
                updated = self.db.get_job(job.id)
                return {
                    "ok": ok,
                    "message": msg,
                    "kernel_ref": kernel_ref,
                    "job": updated.model_dump() if updated else job.model_dump(),
                }

            # Colab session: prefer headless ADC runner if ADC JSON is saved (or demo)
            rec = self.db.get_session_secret_record(target.name)
            assert rec is not None
            if rec.get("api_key") or rec.get("is_demo"):
                ok, msg = await asyncio.to_thread(self.colab_runner.start_job, rec, job.id)
                updated = self.db.get_job(job.id)
                return {
                    "ok": ok,
                    "message": msg,
                    "job": updated.model_dump() if updated else job.model_dump(),
                }

            # Legacy worker-token fallback
            return {
                "ok": True,
                "message": f"Queued job {job.id} for Colab worker '{target.name}'.",
                "job": job.model_dump(),
            }

        if name == "list_jobs":
            jobs = self.db.list_jobs(
                session_name=args.get("session_name"),
                status=args.get("status"),
                limit=int(args.get("limit", 20)),
            )
            return {"count": len(jobs), "jobs": [j.model_dump() for j in jobs]}

        if name == "get_job_logs":
            job_id = str(args["job_id"])
            job = self.db.get_job(job_id)
            if not job:
                raise ValueError(f"Job '{job_id}' not found.")
            if args.get("refresh", True) and job.status in ("queued", "running"):
                rec = self.db.get_session_secret_record(job.session_name)
                if rec and not rec.get("is_demo"):
                    if job.provider == "kaggle":
                        await asyncio.to_thread(self.kaggle_runner.refresh_job_status, rec, job_id)
                    elif job.provider == "colab" and rec.get("api_key"):
                        await asyncio.to_thread(self.colab_runner.poll_job, rec, job_id)
                    job = self.db.get_job(job_id) or job
            logs = self.db.get_job_logs(job_id) or ""
            return {"job": job.model_dump(), "logs": logs[-15000:]}

        if name == "download_job_outputs":
            job_id = str(args["job_id"])
            job = self.db.get_job(job_id)
            if not job:
                raise ValueError(f"Job '{job_id}' not found.")
            if job.provider == "kaggle":
                rec = self.db.get_session_secret_record(job.session_name)
                if not rec:
                    raise ValueError(f"Session '{job.session_name}' not found.")
                ok, files, detail = await asyncio.to_thread(
                    self.kaggle_runner.download_outputs, rec, job_id
                )
            else:
                out_dir = Path(job.output_dir or "")
                files = (
                    sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
                    if out_dir.exists()
                    else []
                )
                ok = True
                detail = str(out_dir)

            previews: dict[str, str] = {}
            out_path = Path(job.output_dir or "")
            for rel in files[:10]:
                fp = out_path / rel
                if fp.is_file() and fp.stat().st_size <= 50_000 and fp.suffix.lower() in (
                    ".json", ".txt", ".csv", ".md", ".log", ".yaml", ".yml"
                ):
                    try:
                        previews[rel] = fp.read_text(encoding="utf-8", errors="replace")[:4000]
                    except OSError:
                        pass
            return {
                "ok": ok,
                "job_id": job_id,
                "output_dir": job.output_dir,
                "detail": detail,
                "files": files,
                "previews": previews,
            }

        if name == "cancel_or_release_session":
            sname = str(args["session_name"])
            target_job_id = args.get("job_id")
            target_s = self.db.get_session(sname)
            if not target_s:
                raise ValueError(f"Session '{sname}' not found.")
            rec = self.db.get_session_secret_record(target_s.name)
            jobs_to_cancel = [
                j
                for j in self.db.list_jobs(session_name=target_s.name, limit=25)
                if j.status in ("queued", "running") and (not target_job_id or target_job_id == j.id)
            ]

            # Mark cancelled in DB FIRST so worker threads never race and overwrite status to 'error'
            cancelled = self.db.release_session(target_s.name, job_id=target_job_id)
            remote_notes: list[str] = []
            for j in jobs_to_cancel:
                if j.provider == "colab":
                    _, note = await asyncio.to_thread(self.colab_runner.stop_job, j.id, rec)
                    remote_notes.append(f"{j.id}: {note}")
                elif j.provider == "kaggle" and rec:
                    _, note = await asyncio.to_thread(self.kaggle_runner.stop_job, rec, j.id)
                    remote_notes.append(f"{j.id}: {note}")

            unassigned_orphans = 0
            if not target_job_id and rec and target_s.provider == "colab" and rec.get("api_key") and not rec.get("is_demo"):
                unassigned_orphans, orphan_notes = await asyncio.to_thread(
                    self.colab_runner.unassign_all_remote, rec
                )
                remote_notes.extend(orphan_notes)

            if rec and not rec.get("is_demo"):
                try:
                    if target_s.provider == "colab" and rec.get("api_key"):
                        await asyncio.to_thread(self.colab_runner.sync_live_quota, rec)
                    elif target_s.provider == "kaggle" and rec.get("api_key"):
                        await asyncio.to_thread(self.kaggle_runner.sync_live_quota, rec)
                except Exception:
                    pass

            return {
                "ok": True,
                "session_name": target_s.name,
                "account_code": target_s.account_code,
                "cancelled_jobs": cancelled,
                "unassigned_remote_vms": unassigned_orphans,
                "remote_notes": remote_notes,
                "session": self.db.get_session(target_s.name).model_dump(),  # type: ignore[union-attr]
            }

        if name == "sync_accounts":
            sname = args.get("session_name")
            targets = [self.db.get_session(str(sname))] if sname else self.db.list_sessions()
            results: list[dict[str, Any]] = []
            for s in targets:
                if not s:
                    raise ValueError(f"Session '{sname}' not found.")
                if s.is_demo:
                    results.append({"name": s.name, "account_code": s.account_code, "ok": True, "detail": "demo"})
                    continue
                rec = self.db.get_session_secret_record(s.name)
                if not rec:
                    continue
                if rec["provider"] == "kaggle":
                    ok, detail = await asyncio.to_thread(self.kaggle_runner.sync_live_quota, rec)
                elif rec["provider"] == "colab" and rec.get("api_key"):
                    ok, detail = await asyncio.to_thread(self.colab_runner.sync_live_quota, rec)
                else:
                    ok, detail = True, "skipped"
                results.append({"name": s.name, "account_code": s.account_code, "ok": ok, "detail": detail})
            return {
                "ok": True,
                "synced": len(results),
                "results": results,
                "sessions": [s.model_dump() for s in self.db.list_sessions()],
            }

        if name == "list_kaggle_datasets":
            sname = str(args["session_name"])
            target = self.db.get_session(sname)
            if not target:
                raise ValueError(f"Session '{sname}' not found.")
            if target.provider != "kaggle":
                raise ValueError(f"Session '{target.name}' is provider '{target.provider}', not 'kaggle'.")
            rec = self.db.get_session_secret_record(target.name)
            if not rec:
                raise ValueError(f"Secret record for '{target.name}' not found.")
            ok, datasets, detail = await asyncio.to_thread(
                self.kaggle_runner.list_datasets,
                rec,
                search=args.get("search"),
                mine=bool(args.get("mine", True)),
                page=int(args.get("page", 1)),
            )
            return {
                "ok": ok,
                "session_name": target.name,
                "account_code": target.account_code,
                "count": len(datasets),
                "datasets": datasets,
                "detail": detail,
            }

        if name == "upload_kaggle_dataset":
            sname = str(args["session_name"])
            target = self.db.get_session(sname)
            if not target:
                raise ValueError(f"Session '{sname}' not found.")
            if target.provider != "kaggle":
                raise ValueError(f"Session '{target.name}' is provider '{target.provider}', not 'kaggle'.")
            rec = self.db.get_session_secret_record(target.name)
            if not rec:
                raise ValueError(f"Secret record for '{target.name}' not found.")
            ok, dataset_ref, action, detail = await asyncio.to_thread(
                self.kaggle_runner.upload_dataset,
                rec,
                source_path=str(args["source_path"]),
                slug=args.get("slug"),
                title=args.get("title"),
                is_private=bool(args.get("is_private", True)),
                dir_mode=str(args.get("dir_mode", "zip")),
                version_notes=str(args.get("version_notes", "Updated via Session Hub")),
                update_if_exists=bool(args.get("update_if_exists", True)),
                owner_username=args.get("owner_username"),
            )
            return {
                "ok": ok,
                "session_name": target.name,
                "account_code": target.account_code,
                "dataset_ref": dataset_ref,
                "action": action,
                "is_private": bool(args.get("is_private", True)),
                "detail": detail,
            }

        raise ValueError(f"Unknown tool: {name}")
