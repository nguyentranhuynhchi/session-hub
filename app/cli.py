from __future__ import annotations

import argparse
import getpass
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from app.bundler import resolve_job_script
from app.colab_runner import ColabADCRunner
from app.config import Settings
from app.db import HubDatabase
from app.kaggle_runner import KaggleRunner
from app.pool_pack import export_pool_pack, import_pool_pack
from app.security import SecretBox

DEFAULT_HOME_DIR = Path.home() / ".session-hub"
ANTIGRAVITY_MCP_PATH = Path.home() / ".gemini" / "config" / "mcp_config.json"


def _get_data_dir() -> Path:
    env_dir = os.getenv("HUB_DATA_DIR", "").strip()
    base = Path(env_dir).expanduser().resolve() if env_dir else DEFAULT_HOME_DIR
    base.mkdir(parents=True, exist_ok=True)
    (base / "jobs").mkdir(parents=True, exist_ok=True)
    (base / "outputs").mkdir(parents=True, exist_ok=True)
    return base


def _config_path(data_dir: Path) -> Path:
    return data_dir / "config.json"


def load_cli_config(data_dir: Path) -> dict[str, Any]:
    path = _config_path(data_dir)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_cli_config(data_dir: Path, cfg: dict[str, Any]) -> None:
    path = _config_path(data_dir)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def ensure_local_identity(data_dir: Path, user_override: str | None = None) -> dict[str, Any]:
    cfg = load_cli_config(data_dir)
    changed = False

    if not cfg.get("access_token"):
        cfg["access_token"] = os.getenv("HUB_ACCESS_TOKEN", "").strip() or f"sh_{secrets.token_urlsafe(18)}"
        changed = True

    if user_override:
        cfg["user"] = user_override.strip()
        changed = True
    elif not cfg.get("user"):
        default_user = getpass.getuser() or "user"
        if sys.stdin.isatty():
            try:
                entered = input(f"Your name [{default_user}]: ").strip()
            except (EOFError, KeyboardInterrupt):
                entered = ""
            cfg["user"] = entered or default_user
        else:
            cfg["user"] = default_user
        changed = True

    if changed:
        save_cli_config(data_dir, cfg)
    return cfg


def build_local_settings(data_dir: Path, cfg: dict[str, Any], port: int = 8000) -> Settings:
    return Settings(
        access_token=str(cfg["access_token"]),
        encryption_key=os.getenv("HUB_ENCRYPTION_KEY", "").strip(),
        data_dir=data_dir,
        poll_interval_seconds=max(5, int(os.getenv("POLL_INTERVAL_SECONDS", "10"))),
        queue_alert_minutes=max(1, int(os.getenv("QUEUE_ALERT_MINUTES", "15"))),
        colab_stale_seconds=max(15, int(os.getenv("COLAB_STALE_SECONDS", "90"))),
        public_url=os.getenv("HUB_PUBLIC_URL", f"http://127.0.0.1:{port}").rstrip("/"),
    )


def register_antigravity_mcp(mcp_url: str, config_path: Path = ANTIGRAVITY_MCP_PATH) -> Path:
    """Safely merge `session-hub` into Antigravity's mcp_config.json without touching other MCP servers."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if config_path.exists():
        raw = config_path.read_text(encoding="utf-8").strip()
        if raw:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {}
    if not isinstance(data, dict):
        data = {}
    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers["session-hub"] = {"url": mcp_url}
    data["mcpServers"] = servers
    config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config_path


def _find_open_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 50):
        # First check if anything is already accepting connections on localhost:port (catches Docker/WSL on Windows)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _open_ui(url: str, app_mode: bool) -> None:
    if app_mode:
        browser_candidates = [
            shutil.which("msedge"),
            shutil.which("chrome"),
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ]
        for exe in browser_candidates:
            if exe and Path(exe).exists():
                try:
                    subprocess.Popen(
                        [exe, f"--app={url}"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except OSError:
                    continue
    webbrowser.open(url)


def _open_when_ready(health_url: str, ui_url: str, app_mode: bool) -> None:
    for _ in range(30):
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    _open_ui(ui_url, app_mode=app_mode)
                    return
        except Exception:
            time.sleep(0.3)


# ----------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------
def cmd_start(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir, user_override=args.user)
    host = args.host
    port = _find_open_port(host, args.port)
    user = str(cfg["user"])
    token = str(cfg["access_token"])

    os.environ["HUB_DATA_DIR"] = str(data_dir)
    os.environ["HUB_ACCESS_TOKEN"] = token

    import uvicorn
    from app.main import create_app

    base_url = f"http://127.0.0.1:{port}"
    mcp_url = f"{base_url}/mcp?token={urllib.parse.quote(token)}&user={urllib.parse.quote(user)}"

    if not args.no_mcp:
        mcp_file = register_antigravity_mcp(mcp_url)
        print(f"[session-hub] Antigravity MCP synced -> {mcp_file}")

    settings = build_local_settings(data_dir, cfg, port=port)
    app = create_app(custom_settings=settings, enable_poller=True)

    ui_url = f"{base_url}/#token={urllib.parse.quote(token)}&user={urllib.parse.quote(user)}"
    print(f"[session-hub] User: {user}")
    print(f"[session-hub] Console: {base_url}")
    print(f"[session-hub] Data dir: {data_dir}")
    print("[session-hub] Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Thread(
            target=_open_when_ready,
            args=(f"{base_url}/health", ui_url, args.app),
            daemon=True,
        ).start()

    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir)
    settings = build_local_settings(data_dir, cfg)
    db = HubDatabase(settings, SecretBox(settings))

    if args.sync:
        kr = KaggleRunner(settings, db)
        cr = ColabADCRunner(settings, db)
        for s in db.list_sessions():
            if s.is_demo:
                continue
            rec = db.get_session_secret_record(s.name)
            if not rec:
                continue
            if rec["provider"] == "kaggle":
                kr.sync_live_quota(rec)
            elif rec["provider"] == "colab" and rec.get("api_key"):
                cr.sync_live_quota(rec)

    sessions = db.list_sessions()
    if not sessions:
        print("No accounts registered yet. Run `session-hub` to add Kaggle or Colab accounts.")
        return 0

    header = f"{'ACCOUNT':<16} {'TYPE':<8} {'IDENTITY':<28} {'QUOTA / CU':<18} {'ACTIVE':<10} {'STATUS':<12}"
    print(header)
    print("-" * len(header))
    for s in sessions:
        if s.quota_error:
            quota_str = "AUTH ERROR"
        elif s.provider == "kaggle":
            quota_str = f"{s.quota_used:.1f}/{s.quota_limit:.0f}h GPU"
        else:
            quota_str = f"{s.quota_limit:.2f} CU" if s.quota_synced_at else "not synced"
        eff = max(s.running_jobs, s.external_active_count if s.provider == "colab" else 0)
        slots_str = f"{eff}/{s.max_concurrent}"
        print(f"{s.name:<16} {s.provider:<8} {s.identity[:27]:<28} {quota_str:<18} {slots_str:<10} {s.status:<12}")
        for chip in s.active_sessions:
            print(f"    -> [{chip.resource_type}] {chip.filename} ({chip.status}, {chip.elapsed_text})")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir, user_override=args.user)
    token = args.token or str(cfg["access_token"])
    user = str(cfg["user"])
    base = (args.url or f"http://127.0.0.1:{args.port}").rstrip("/")
    if not base.endswith("/mcp"):
        base = f"{base}/mcp"
    mcp_url = f"{base}?token={urllib.parse.quote(token)}&user={urllib.parse.quote(user)}"
    mcp_file = register_antigravity_mcp(mcp_url)
    print(f"[session-hub] Updated {mcp_file}")
    print(f"[session-hub] MCP URL: {mcp_url}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir)
    settings = build_local_settings(data_dir, cfg)
    db = HubDatabase(settings, SecretBox(settings))

    pwd = args.password or getpass.getpass("Set pack password: ")
    pack = export_pool_pack(db, pwd)
    out_path = Path(args.file).expanduser().resolve()
    out_path.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    print(f"[session-hub] Exported {pack['count']} encrypted account(s) -> {out_path}")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir)
    settings = build_local_settings(data_dir, cfg)
    db = HubDatabase(settings, SecretBox(settings))

    in_path = Path(args.file).expanduser().resolve()
    if not in_path.exists():
        print(f"Error: file not found: {in_path}", file=sys.stderr)
        return 1
    pack = json.loads(in_path.read_text(encoding="utf-8"))
    pwd = args.password or getpass.getpass("Enter pack password: ")
    res = import_pool_pack(db, pack, pwd, overwrite=args.overwrite)
    print(
        f"[session-hub] Imported: {len(res['imported'])}, "
        f"Updated: {len(res['updated'])}, Skipped: {len(res['skipped'])}"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    data_dir = _get_data_dir()
    cfg = ensure_local_identity(data_dir, user_override=args.user)
    settings = build_local_settings(data_dir, cfg)
    db = HubDatabase(settings, SecretBox(settings))

    script_path = Path(args.script).expanduser().resolve()
    if not script_path.exists():
        print(f"Error: script not found: {script_path}", file=sys.stderr)
        return 1

    try:
        code, filename = resolve_job_script(
            code="",
            script_path=str(script_path),
            filename=script_path.name,
            repo_path=args.repo,
            repo_exclude=args.repo_exclude,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    enable_gpu = (args.gpu or "").upper() != "CPU"
    if args.session:
        target = db.get_session(args.session)
        if not target:
            print(f"Error: account '{args.session}' not found.", file=sys.stderr)
            return 1
        if target.running_jobs >= target.max_concurrent:
            print(
                f"Error: account '{target.name}' ({target.account_code}) is full ({target.running_jobs}/{target.max_concurrent}).",
                file=sys.stderr,
            )
            return 1
    else:
        target = db.pick_free_session(provider=args.provider, enable_gpu=enable_gpu)
        if not target:
            print("Error: no available account found.", file=sys.stderr)
            return 1

    dataset_sources = [d.strip() for d in (args.dataset or []) if d and d.strip()]
    enable_internet = not bool(args.no_internet)
    job = db.create_job(
        session_name=target.name,
        provider=target.provider,
        title=args.title or script_path.stem,
        filename=filename,
        code=code,
        command=None,
        enable_gpu=enable_gpu,
        enable_internet=enable_internet,
        accelerator=args.gpu,
        competition_slug=args.competition,
        dataset_sources=dataset_sources,
        submitted_by=str(cfg["user"]),
    )
    rec = db.get_session_secret_record(target.name)
    assert rec is not None

    if target.provider == "kaggle":
        ok, msg, kernel_ref = KaggleRunner(settings, db).push_job(rec, job.id)
        print(f"[session-hub] job={job.id} account={target.name} ok={ok} ref={kernel_ref}")
        print(f"[session-hub] {msg}")
        return 0 if ok else 1

    runner = ColabADCRunner(settings, db)
    ok, msg = runner.start_job(rec, job.id)
    print(f"[session-hub] job={job.id} account={target.name} ok={ok}")
    print(f"[session-hub] {msg}")
    if ok and not rec.get("is_demo"):
        print("[session-hub] Streaming logs (Ctrl+C to detach — remote VM keeps running)...")
        seen = 0
        last_poll = 0.0
        try:
            while True:
                if time.time() - last_poll >= 5.0:
                    runner.poll_job(rec, job.id)
                    last_poll = time.time()
                cur = db.get_job(job.id)
                logs = db.get_job_logs(job.id) or ""
                if len(logs) > seen:
                    sys.stdout.write(logs[seen:])
                    sys.stdout.flush()
                    seen = len(logs)
                if cur and cur.status in ("complete", "error", "cancelled"):
                    return 0 if cur.status == "complete" else 1
                time.sleep(1.5)
        except KeyboardInterrupt:
            print("\n[session-hub] Detached (remote Colab VM continues running in background).")
            return 0
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="session-hub",
        description="Manage Kaggle & Google Colab (ADC) compute accounts + MCP server for Antigravity.",
    )
    sub = parser.add_subparsers(dest="command")

    p_start = sub.add_parser("start", help="Launch Session Hub UI + auto-register Antigravity MCP (default).")
    p_start.add_argument("--port", type=int, default=8765, help="Local port (default: 8765)")
    p_start.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_start.add_argument("--user", default=None, help="Set your display name for MCP")
    p_start.add_argument("--app", action="store_true", help="Open UI in standalone desktop app window (Chrome/Edge --app)")
    p_start.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    p_start.add_argument("--no-mcp", action="store_true", help="Skip updating ~/.gemini/config/mcp_config.json")
    p_start.set_defaults(func=cmd_start)

    p_status = sub.add_parser("status", help="Show Kaggle/Colab accounts, live quota/CU, and active sessions.")
    p_status.add_argument("--sync", action="store_true", help="Fetch fresh live quota/CU from Kaggle & Colab first")
    p_status.set_defaults(func=cmd_status)

    p_mcp = sub.add_parser("mcp", help="Write or update Antigravity ~/.gemini/config/mcp_config.json.")
    p_mcp.add_argument("--user", default=None, help="Your display name")
    p_mcp.add_argument("--url", default=None, help="Custom Hub base URL (e.g. https://ubuntu22.tailxxxx.ts.net)")
    p_mcp.add_argument("--port", type=int, default=8765, help="Local port when --url is omitted")
    p_mcp.add_argument("--token", default=None, help="Custom HUB_ACCESS_TOKEN")
    p_mcp.set_defaults(func=cmd_mcp)

    p_exp = sub.add_parser("export", help="Export all accounts into a password-encrypted .hubpack file.")
    p_exp.add_argument("file", nargs="?", default="team_pool.hubpack", help="Output .hubpack file path")
    p_exp.add_argument("--password", default=None, help="Encryption password (prompted if omitted)")
    p_exp.set_defaults(func=cmd_export)

    p_imp = sub.add_parser("import", help="Import accounts from an encrypted .hubpack file.")
    p_imp.add_argument("file", help="Input .hubpack file path")
    p_imp.add_argument("--password", default=None, help="Decryption password (prompted if omitted)")
    p_imp.add_argument("--overwrite", action="store_true", help="Overwrite existing accounts with the same name")
    p_imp.set_defaults(func=cmd_import)

    p_run = sub.add_parser("run", help="Run a local Python script on Kaggle or Colab directly from CMD.")
    p_run.add_argument("script", help="Path to local .py script")
    p_run.add_argument("--session", "-s", default=None, help="Target account name or account_code (auto-picks free account if omitted)")
    p_run.add_argument("--provider", "-p", choices=["kaggle", "colab"], default=None, help="Restrict auto-pick provider")
    p_run.add_argument("--gpu", default=None, help="Requested resource (e.g. NvidiaRtxPro6000, T4, L4, A100, H100, CPU)")
    p_run.add_argument("--title", default=None, help="Run title")
    p_run.add_argument("--competition", default=None, help="Optional Kaggle competition slug")
    p_run.add_argument("--dataset", "-d", action="append", default=[], help="Kaggle dataset slug (owner/dataset). Repeatable.")
    p_run.add_argument("--no-internet", action="store_true", help="Disable internet access on Kaggle kernel")
    p_run.add_argument("--repo", default=None, help="Local repo folder to zip & embed into the script (auto-extracts before running)")
    p_run.add_argument("--repo-exclude", action="append", default=[], help="Extra glob pattern to exclude from --repo bundle. Repeatable.")
    p_run.add_argument("--user", default=None, help="Override caller name")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    known_cmds = {"start", "status", "mcp", "export", "import", "run", "-h", "--help"}
    if not raw_args or raw_args[0] not in known_cmds:
        raw_args = ["start"] + raw_args

    parser = build_parser()
    args = parser.parse_args(raw_args)
    rc = args.func(args)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
