from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import HubDatabase

_TRYCF_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def resolve_public_url(settings: Settings) -> str:
    """Resolve the best HTTPS URL reachable by Google Colab.

    Priority:
    1. Explicit non-localhost HUB_PUBLIC_URL from .env (e.g., VPS / Tailscale Funnel URL).
    2. Live built-in Cloudflare quick tunnel via `TUNNEL_METRICS_URL` (`http://tunnel:2000/quicktunnel`).
    3. Fallback to latest `trycloudflare.com` URL in `./data/cloudflared.log`.
    4. Default `settings.public_url`.
    """
    configured = (settings.public_url or "").strip().rstrip("/")
    if configured and "localhost" not in configured and "127.0.0.1" not in configured:
        return configured

    metrics_url = os.getenv("TUNNEL_METRICS_URL", "").strip()
    if metrics_url:
        try:
            with urllib.request.urlopen(metrics_url, timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                hostname = str(data.get("hostname") or "").strip()
                if hostname:
                    return f"https://{hostname}"
        except Exception:
            pass

    log_path = settings.data_dir / "cloudflared.log"
    if log_path.exists():
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-32000:]
            matches = _TRYCF_RE.findall(tail)
            if matches:
                return matches[-1]
        except OSError:
            pass

    return configured or "http://localhost:8000"


def save_colab_outputs(output_dir: str, outputs: dict[str, str]) -> list[str]:
    """Safely persist small text output artifacts returned by a Colab worker."""
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for rel_name, content in outputs.items():
        clean_name = Path(rel_name).name
        if not clean_name or clean_name in (".", ".."):
            continue
        target = (base / clean_name).resolve()
        if base not in target.parents:
            continue
        target.write_text(content, encoding="utf-8")
        saved.append(clean_name)
    return sorted(set(saved))


def build_colab_snippet(settings: Settings, session_name: str, worker_token: str) -> str:
    """Return a ready-to-run Colab cell snippet that connects a Colab runtime to Session Hub."""
    hub_url = resolve_public_url(settings)
    return f'''# Paste and run this single cell in your Google Colab GPU notebook
import os, subprocess, sys, urllib.request

os.environ["SESSION_HUB_URL"] = "{hub_url}"
os.environ["SESSION_HUB_NAME"] = "{session_name}"
os.environ["SESSION_HUB_WORKER_TOKEN"] = "{worker_token}"

req = urllib.request.Request(
    f"{{os.environ['SESSION_HUB_URL']}}/api/colab/agent-script",
    headers={{"X-Worker-Token": os.environ["SESSION_HUB_WORKER_TOKEN"]}},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    open("colab_agent.py", "wb").write(resp.read())

subprocess.run([sys.executable, "colab_agent.py"], check=True)
'''


def complete_colab_job(
    db: HubDatabase,
    job_id: str,
    status: str,
    exit_code: int,
    error_message: str | None,
    logs: str | None,
    outputs: dict[str, str],
) -> dict[str, Any] | None:
    raw = db.get_job_raw(job_id)
    if not raw:
        return None
    if logs:
        db.append_job_logs(job_id, logs, append=True)
    saved_files = save_colab_outputs(raw["output_dir"], outputs) if outputs else []
    updated = db.update_job(
        job_id,
        status=status,
        exit_code=exit_code,
        error_message=error_message,
        output_files=saved_files if saved_files else None,
    )
    return updated.model_dump() if updated else None
