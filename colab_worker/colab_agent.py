#!/usr/bin/env python3
"""
Lightweight Google Colab Worker Agent for Session Hub.

Run inside a Colab notebook cell (with GPU enabled) to:
1. Send periodic heartbeats with live GPU name & VRAM from `nvidia-smi`.
2. Poll Session Hub for jobs dispatched to this Colab session from Antigravity.
3. Execute jobs locally in Colab, stream logs back, and upload small output files.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HUB_URL = os.environ["SESSION_HUB_URL"].rstrip("/")
SESSION_NAME = os.environ["SESSION_HUB_NAME"]
WORKER_TOKEN = os.environ["SESSION_HUB_WORKER_TOKEN"]
OWNER_TAG = os.environ.get("SESSION_HUB_OWNER", "")
HEARTBEAT_INTERVAL = int(os.environ.get("SESSION_HUB_HEARTBEAT_SEC", "20"))
POLL_INTERVAL = int(os.environ.get("SESSION_HUB_POLL_SEC", "5"))


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{HUB_URL}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Worker-Token": WORKER_TOKEN,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def query_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {}
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_tier": parts[0],
            "vram_used_mb": int(float(parts[1])),
            "vram_total_mb": int(float(parts[2])),
            "gpu_util_pct": int(float(parts[3])),
        }
    except Exception:
        return {}


class ColabWorker:
    def __init__(self) -> None:
        self.busy = False
        self._stop = threading.Event()

    def send_heartbeat(self) -> None:
        gpu = query_nvidia_smi()
        payload: dict[str, Any] = {
            "session_name": SESSION_NAME,
            "status": "busy" if self.busy else "free",
            "owner_tag": OWNER_TAG or None,
            **gpu,
        }
        try:
            api_post("/api/colab/heartbeat", payload)
        except Exception as exc:
            print(f"[session-hub] heartbeat warning: {exc}", flush=True)

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            self.send_heartbeat()
            self._stop.wait(HEARTBEAT_INTERVAL)

    def execute_job(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        filename = Path(job.get("filename") or "train.py").name
        work_dir = Path(f"/tmp/session_hub_jobs/{job_id}")
        work_dir.mkdir(parents=True, exist_ok=True)
        script_path = work_dir / filename
        script_path.write_text(job["code"], encoding="utf-8")

        command = job.get("command") or f"{sys.executable} {filename}"
        print(f"[session-hub] Running job {job_id}: {command}", flush=True)

        self.busy = True
        self.send_heartbeat()
        collected_logs: list[str] = []
        exit_code = 1
        err_msg: str | None = None

        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=str(work_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            chunk_buf: list[str] = []
            last_flush = time.time()
            for line in proc.stdout:
                print(line, end="", flush=True)
                collected_logs.append(line)
                chunk_buf.append(line)
                if len(chunk_buf) >= 15 or (time.time() - last_flush) >= 4.0:
                    try:
                        api_post(
                            f"/api/colab/jobs/{job_id}/logs",
                            {"logs": "".join(chunk_buf), "append": True},
                        )
                    except Exception:
                        pass
                    chunk_buf.clear()
                    last_flush = time.time()

            exit_code = proc.wait()
            if chunk_buf:
                try:
                    api_post(
                        f"/api/colab/jobs/{job_id}/logs",
                        {"logs": "".join(chunk_buf), "append": True},
                    )
                except Exception:
                    pass
            if exit_code != 0:
                err_msg = f"Process exited with code {exit_code}"
        except Exception as exc:
            err_msg = str(exc)
            collected_logs.append(f"\n[worker error] {exc}\n")

        # Collect small UTF-8 result files (< 200KB) from work_dir (e.g. metrics.json, summary.txt)
        outputs: dict[str, str] = {}
        for p in work_dir.iterdir():
            if p.is_file() and p.name != filename and p.stat().st_size <= 200_000:
                if p.suffix.lower() in (".json", ".txt", ".csv", ".md", ".log", ".yaml", ".yml"):
                    try:
                        outputs[p.name] = p.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        pass

        status = "complete" if exit_code == 0 else "error"
        try:
            api_post(
                f"/api/colab/jobs/{job_id}/complete",
                {
                    "status": status,
                    "exit_code": exit_code,
                    "error_message": err_msg,
                    "outputs": outputs,
                },
            )
        except Exception as exc:
            print(f"[session-hub] failed reporting completion: {exc}", flush=True)
        finally:
            self.busy = False
            self.send_heartbeat()
            print(f"[session-hub] Finished job {job_id} ({status})", flush=True)

    def run_forever(self) -> None:
        print(
            f"[session-hub] Connected Colab worker '{SESSION_NAME}' -> {HUB_URL}",
            flush=True,
        )
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()
        try:
            while True:
                try:
                    resp = api_post("/api/colab/poll", {"session_name": SESSION_NAME})
                    job = resp.get("job")
                    if job:
                        self.execute_job(job)
                except urllib.error.HTTPError as exc:
                    print(f"[session-hub] poll HTTP error {exc.code}: {exc.reason}", flush=True)
                except Exception as exc:
                    print(f"[session-hub] poll warning: {exc}", flush=True)
                time.sleep(POLL_INTERVAL)
        except KeyboardInterrupt:
            self._stop.set()
            print("[session-hub] Worker stopped.", flush=True)


if __name__ == "__main__":
    ColabWorker().run_forever()
