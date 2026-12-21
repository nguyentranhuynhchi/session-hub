from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import HubDatabase

VALID_COLAB_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_COLAB_TPUS = {"V5E1", "V6E1"}

ADC_LOGIN_COMMAND = (
    "gcloud auth application-default login "
    "--scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
    "https://www.googleapis.com/auth/userinfo.email,"
    "https://www.googleapis.com/auth/colaboratory"
)


def validate_adc_json(raw: str) -> tuple[bool, str]:
    """Validate that the pasted credential string is a valid Google ADC JSON payload."""
    text = (raw or "").strip()
    if not text:
        return False, "ADC JSON is required for headless Colab accounts."
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON format: {exc.msg}"
    if not isinstance(parsed, dict):
        return False, "ADC JSON must be a JSON object."
    has_refresh = bool(parsed.get("refresh_token")) or parsed.get("type") in (
        "authorized_user",
        "service_account",
    )
    if not has_refresh:
        return False, "ADC JSON missing 'type' (authorized_user) or 'refresh_token'."
    return True, "ok"


def parse_colab_accelerator(enable_gpu: bool, accelerator: str | None) -> tuple[str | None, str | None, str]:
    """Return (gpu_flag, tpu_flag, display_resource_type)."""
    acc = (accelerator or "").strip().upper()
    if acc in ("CPU", "NONE"):
        return None, None, "Colab CPU"
    if acc in VALID_COLAB_GPUS:
        return acc, None, f"Colab {acc}"
    if acc.startswith("TPU:"):
        tpu = acc.split(":", 1)[1].strip()
        if tpu in VALID_COLAB_TPUS:
            return None, tpu, f"Colab TPU {tpu}"
    if acc in VALID_COLAB_TPUS:
        return None, acc, f"Colab TPU {acc}"
    # Extract known GPU token from strings like "Tesla T4" or "T4 GPU"
    for g in VALID_COLAB_GPUS:
        if g in acc.split():
            return g, None, f"Colab {g}"
    if not enable_gpu:
        return None, None, "Colab CPU"
    return "T4", None, "Colab T4"


def _colab_cli_cmd() -> list[str]:
    if shutil.which("colab"):
        return ["colab"]
    return ["python", "-m", "colab_cli"]


def _build_colab_env(adc_json: str, cfg_dir: Path) -> tuple[dict[str, str], Path]:
    """Create an isolated ADC environment for a single Colab account."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    adc_path = cfg_dir / "application_default_credentials.json"
    adc_path.write_text(adc_json.strip(), encoding="utf-8")
    try:
        adc_path.chmod(0o600)
    except OSError:
        pass
    state_path = cfg_dir / "colab_sessions.json"

    env = os.environ.copy()
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc_path)
    env["CLOUDSDK_CONFIG"] = str(cfg_dir)
    env["XDG_CONFIG_HOME"] = str(cfg_dir)
    env["HOME"] = str(cfg_dir)
    return env, state_path


class ColabADCRunner:
    """Headless Google Colab runner powered by `google-colab-cli --auth adc` with per-account ADC isolation."""

    def __init__(self, settings: Settings, db: HubDatabase) -> None:
        self.settings = settings
        self.db = db
        self._procs_lock = threading.Lock()
        self._active_procs: dict[str, subprocess.Popen[str]] = {}
        self._launching_jobs: set[str] = set()
        self._poll_locks: dict[str, threading.Lock] = {}

    def _get_poll_lock(self, job_id: str) -> threading.Lock:
        with self._procs_lock:
            lock = self._poll_locks.get(job_id)
            if lock is None:
                lock = threading.Lock()
                self._poll_locks[job_id] = lock
            return lock

    def _remote_job_dir(self, job_id: str) -> str:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", job_id)
        return f"/content/.session_hub/{safe_id}"

    def start_job(self, session_rec: dict[str, Any], job_id: str) -> tuple[bool, str]:
        job = self.db.get_job_raw(job_id)
        if not job:
            return False, "Job not found"

        is_demo = bool(session_rec.get("is_demo"))
        gpu_flag, tpu_flag, resource_label = parse_colab_accelerator(
            bool(job["enable_gpu"]), job.get("accelerator")
        )
        self.db.update_job(job_id, resource_type=resource_label)

        if is_demo:
            self.db.update_job(job_id, status="running")
            self.db.append_job_logs(
                job_id,
                f"[DEMO COLAB ADC] Provisioned {resource_label} runtime for '{session_rec['name']}'.\n"
                f"[DEMO COLAB ADC] Running {job['filename']}...\n"
                f"[DEMO COLAB ADC] Done (exit 0).\n",
            )
            out_dir = Path(job["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "metrics.json").write_text(
                json.dumps({"provider": "colab-adc", "resource": resource_label, "demo": True}, indent=2),
                encoding="utf-8",
            )
            self.db.update_job(job_id, status="complete", exit_code=0, output_files=["metrics.json"])
            return True, f"Demo Colab ADC run completed ({resource_label})"

        adc_json = str(session_rec.get("api_key") or "").strip()
        ok_adc, reason = validate_adc_json(adc_json)
        if not ok_adc:
            self.db.update_job(job_id, status="error", error_message=reason, exit_code=1)
            self.db.append_job_logs(job_id, f"[ERROR] {reason}\n")
            return False, reason

        work_dir = self.settings.jobs_dir / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = Path(job["filename"]).name
        script_path = work_dir / safe_filename
        script_path.write_text(job["code"], encoding="utf-8")

        self.db.update_job(job_id, status="running")
        self.db.append_job_logs(
            job_id,
            f"[colab adc] Starting detached {resource_label} session '{job_id}' on account '{session_rec['name']}'...\n",
        )

        thread = threading.Thread(
            target=self._run_worker_thread,
            args=(session_rec, job_id, adc_json, script_path, gpu_flag, tpu_flag),
            daemon=True,
            name=f"colab-adc-{job_id}",
        )
        thread.start()
        return True, f"Started detached Colab ({resource_label}) job {job_id}"

    def _build_detached_launcher_script(self, job_id: str, safe_filename: str, code: str) -> str:
        remote_dir = self._remote_job_dir(job_id)
        code_b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
        runner_src = (
            "import os, subprocess, sys\n"
            f"rdir = {remote_dir!r}\n"
            f"script = os.path.join(rdir, {safe_filename!r})\n"
            "log_path = os.path.join(rdir, 'job.log')\n"
            "rc_path = os.path.join(rdir, 'job.rc')\n"
            "pid_path = os.path.join(rdir, 'job.pid')\n"
            "os.makedirs('/content', exist_ok=True)\n"
            "os.chdir('/content')\n"
            "env = os.environ.copy()\n"
            "env['PYTHONUNBUFFERED'] = '1'\n"
            "rc = 1\n"
            "try:\n"
            "    with open(log_path, 'ab', buffering=0) as lf:\n"
            "        p = subprocess.Popen([sys.executable, '-u', script], cwd='/content', stdout=lf, stderr=subprocess.STDOUT, env=env)\n"
            "        with open(pid_path, 'w') as pf:\n"
            "            pf.write(str(p.pid))\n"
            "        rc = p.wait()\n"
            "except Exception as exc:\n"
            "    with open(log_path, 'a', encoding='utf-8') as lf:\n"
            "        lf.write(f'\\n[session-hub launcher error] {exc}\\n')\n"
            "    rc = 1\n"
            "finally:\n"
            "    tmp = rc_path + '.tmp'\n"
            "    with open(tmp, 'w') as rf:\n"
            "        rf.write(str(rc))\n"
            "    os.replace(tmp, rc_path)\n"
        )
        runner_b64 = base64.b64encode(runner_src.encode("utf-8")).decode("ascii")
        return (
            "import base64, os, subprocess, sys\n"
            f"rdir = {remote_dir!r}\n"
            "os.makedirs(rdir, exist_ok=True)\n"
            f"script_path = os.path.join(rdir, {safe_filename!r})\n"
            "runner_path = os.path.join(rdir, '_runner.py')\n"
            "log_path = os.path.join(rdir, 'job.log')\n"
            "rc_path = os.path.join(rdir, 'job.rc')\n"
            "if os.path.exists(rc_path): os.remove(rc_path)\n"
            f"open(script_path, 'wb').write(base64.b64decode({code_b64!r}))\n"
            f"open(runner_path, 'wb').write(base64.b64decode({runner_b64!r}))\n"
            "open(log_path, 'ab').close()\n"
            "devnull = open(os.devnull, 'wb')\n"
            "p = subprocess.Popen([sys.executable, '-u', runner_path], cwd='/content', stdin=subprocess.DEVNULL, stdout=devnull, stderr=devnull, start_new_session=True)\n"
            "open(os.path.join(rdir, 'wrapper.pid'), 'w').write(str(p.pid))\n"
            "print(f'__SH_LAUNCHED__:{p.pid}', flush=True)\n"
        )

    def _build_poll_script(self, job_id: str, offset: int) -> str:
        remote_dir = self._remote_job_dir(job_id)
        return (
            "import base64, json, os\n"
            f"rdir = {remote_dir!r}\n"
            f"offset = {int(offset)}\n"
            "log_path = os.path.join(rdir, 'job.log')\n"
            "rc_path = os.path.join(rdir, 'job.rc')\n"
            "chunk = b''\n"
            "new_offset = offset\n"
            "if os.path.exists(log_path):\n"
            "    size = os.path.getsize(log_path)\n"
            "    if offset > size: offset = 0\n"
            "    with open(log_path, 'rb') as f:\n"
            "        f.seek(offset)\n"
            "        chunk = f.read(65536)\n"
            "        new_offset = f.tell()\n"
            "state = 'running'\n"
            "rc = None\n"
            "if os.path.exists(rc_path):\n"
            "    state = 'done'\n"
            "    try:\n"
            "        rc = int(open(rc_path).read().strip())\n"
            "    except Exception:\n"
            "        rc = 1\n"
            "else:\n"
            "    alive = False\n"
            "    for pf in ('job.pid', 'wrapper.pid'):\n"
            "        pp = os.path.join(rdir, pf)\n"
            "        if os.path.exists(pp):\n"
            "            try:\n"
            "                pid = int(open(pp).read().strip())\n"
            "                os.kill(pid, 0)\n"
            "                alive = True\n"
            "                break\n"
            "            except Exception:\n"
            "                pass\n"
            "    if not alive:\n"
            "        state = 'dead'\n"
            "        rc = 1\n"
            "payload = {'state': state, 'rc': rc, 'offset': new_offset, 'chunk_b64': base64.b64encode(chunk).decode('ascii')}\n"
            "print('__SH_POLL__:' + json.dumps(payload), flush=True)\n"
        )

    def _run_worker_thread(
        self,
        session_rec: dict[str, Any],
        job_id: str,
        adc_json: str,
        script_path: Path,
        gpu_flag: str | None,
        tpu_flag: str | None,
    ) -> None:
        """Provision a persistent Colab VM (`colab new`) and launch the script detached (`nohup`-style).

        Once launched, the remote process survives laptop sleep, network drops, and Session Hub restarts;
        `poll_job` periodically re-attaches via `colab exec` to stream logs and stops the VM upon completion.
        """
        job_dir = script_path.parent
        state_file = job_dir / "colab_sessions.json"
        launch_file = job_dir / "_launch.py"
        offset_file = job_dir / "log_offset.txt"
        offset_file.write_text("0", encoding="utf-8")

        with self._procs_lock:
            self._launching_jobs.add(job_id)

        try:
            with tempfile.TemporaryDirectory(prefix="colab_adc_") as tmp_cfg:
                env, _ = _build_colab_env(adc_json, Path(tmp_cfg))

                # 1. Provision persistent Colab VM (`colab new`)
                new_cmd = _colab_cli_cmd() + [
                    "--auth",
                    "adc",
                    "--config",
                    str(state_file),
                    "new",
                    "--session",
                    job_id,
                ]
                if gpu_flag:
                    new_cmd += ["--gpu", gpu_flag]
                elif tpu_flag:
                    new_cmd += ["--tpu", tpu_flag]

                new_proc = subprocess.Popen(
                    new_cmd,
                    env=env,
                    cwd=str(job_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                with self._procs_lock:
                    self._active_procs[job_id] = new_proc
                new_out, _ = new_proc.communicate()
                if new_out:
                    self.db.append_job_logs(job_id, new_out)
                if new_proc.returncode != 0:
                    current = self.db.get_job(job_id)
                    if not (current and current.status == "cancelled"):
                        self.db.update_job(
                            job_id,
                            status="error",
                            exit_code=new_proc.returncode or 1,
                            error_message=f"colab new exited with code {new_proc.returncode}",
                        )
                    return

                # Bail out cleanly if cancelled during provisioning
                current = self.db.get_job(job_id)
                if current and current.status == "cancelled":
                    self._cleanup_remote_vm(adc_json, state_file, job_id)
                    return

                # 2. Launch user script detached inside the VM via `colab exec -f _launch.py`
                code = script_path.read_text(encoding="utf-8")
                launch_file.write_text(
                    self._build_detached_launcher_script(job_id, script_path.name, code),
                    encoding="utf-8",
                )
                exec_cmd = _colab_cli_cmd() + [
                    "--auth",
                    "adc",
                    "--config",
                    str(state_file),
                    "exec",
                    "--session",
                    job_id,
                    "--timeout",
                    "60",
                    "-f",
                    str(launch_file),
                ]
                exec_proc = subprocess.Popen(
                    exec_cmd,
                    env=env,
                    cwd=str(job_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                with self._procs_lock:
                    self._active_procs[job_id] = exec_proc
                exec_out, _ = exec_proc.communicate()
                if exec_proc.returncode != 0 or "__SH_LAUNCHED__:" not in (exec_out or ""):
                    if exec_out:
                        self.db.append_job_logs(job_id, exec_out)
                    current = self.db.get_job(job_id)
                    if not (current and current.status == "cancelled"):
                        self.db.update_job(
                            job_id,
                            status="error",
                            exit_code=exec_proc.returncode or 1,
                            error_message="Failed launching detached script on Colab VM",
                        )
                        self._cleanup_remote_vm(adc_json, state_file, job_id)
                    return

                pid_m = re.search(r"__SH_LAUNCHED__:(\d+)", exec_out or "")
                pid_txt = pid_m.group(1) if pid_m else "?"
                self.db.append_job_logs(
                    job_id,
                    f"[colab adc] Detached process started on remote VM (pid={pid_txt}). "
                    "Survives network drops & Session Hub restarts; polling logs...\n",
                )
        except Exception as exc:
            err_msg = f"Failed starting detached Colab job: {exc}"
            self.db.append_job_logs(job_id, f"\n[ERROR] {err_msg}\n")
            current = self.db.get_job(job_id)
            if not (current and current.status == "cancelled"):
                self.db.update_job(job_id, status="error", exit_code=1, error_message=err_msg)
        finally:
            with self._procs_lock:
                self._active_procs.pop(job_id, None)
                self._launching_jobs.discard(job_id)
            try:
                self.sync_live_quota(session_rec)
            except Exception:
                pass

    def _cleanup_remote_vm(self, adc_json: str, state_file: Path, job_id: str) -> None:
        known_endpoint = self._extract_endpoint_from_state(state_file, job_id)
        if state_file.exists():
            try:
                with tempfile.TemporaryDirectory(prefix="colab_stop_") as tmp_cfg:
                    env, _ = _build_colab_env(adc_json, Path(tmp_cfg))
                    subprocess.run(
                        _colab_cli_cmd()
                        + ["--auth", "adc", "--config", str(state_file), "stop", "-s", job_id],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=25,
                        check=False,
                    )
            except Exception:
                pass
        if known_endpoint:
            try:
                token = self._refresh_adc_token(adc_json)
                live_eps = {
                    str(a.get("endpoint") or "")
                    for a in self._list_remote_assignments(token)
                    if a.get("endpoint")
                }
                if known_endpoint in live_eps:
                    self._unassign_remote_endpoint(token, known_endpoint)
            except Exception:
                pass

    def poll_job(self, session_rec: dict[str, Any], job_id: str) -> str:
        """Re-attach to a detached Colab VM, pull new log bytes, and shut down the VM when finished.

        Tolerates temporary network outages / laptop sleep without failing the job; only marks `error`
        if the remote script returned non-zero or Google Colab confirmed the VM assignment is gone.
        """
        job = self.db.get_job_raw(job_id)
        if not job:
            return "error"
        if bool(session_rec.get("is_demo")) or job["status"] not in ("queued", "running"):
            return str(job["status"])

        with self._procs_lock:
            if job_id in self._launching_jobs:
                return str(job["status"])

        lock = self._get_poll_lock(job_id)
        if not lock.acquire(blocking=False):
            return str(job["status"])

        try:
            job = self.db.get_job_raw(job_id)
            if not job or job["status"] not in ("queued", "running"):
                return str(job["status"]) if job else "error"

            adc_json = str(session_rec.get("api_key") or "").strip()
            if not adc_json:
                return str(job["status"])

            job_dir = self.settings.jobs_dir / job_id
            state_file = job_dir / "colab_sessions.json"
            if not state_file.exists():
                return str(job["status"])

            offset_file = job_dir / "log_offset.txt"
            try:
                offset = int(offset_file.read_text(encoding="utf-8").strip()) if offset_file.exists() else 0
            except Exception:
                offset = 0

            poll_file = job_dir / "_poll.py"
            poll_file.write_text(self._build_poll_script(job_id, offset), encoding="utf-8")

            with tempfile.TemporaryDirectory(prefix="colab_poll_") as tmp_cfg:
                env, _ = _build_colab_env(adc_json, Path(tmp_cfg))
                cmd = _colab_cli_cmd() + [
                    "--auth",
                    "adc",
                    "--config",
                    str(state_file),
                    "exec",
                    "--session",
                    job_id,
                    "--timeout",
                    "30",
                    "-f",
                    str(poll_file),
                ]
                try:
                    proc = subprocess.run(
                        cmd,
                        env=env,
                        cwd=str(job_dir),
                        capture_output=True,
                        text=True,
                        timeout=45,
                        check=False,
                    )
                except Exception:
                    # Transient timeout / offline laptop — keep job running and retry next cycle
                    return str(job["status"])

            combined = f"{proc.stdout}\n{proc.stderr}"
            marker_match = re.search(r"__SH_POLL__:(\{.*\})", combined)
            if not marker_match:
                # Check if the remote VM actually disappeared on Google Colab vs transient network outage
                known_ep = self._extract_endpoint_from_state(state_file, job_id)
                if known_ep:
                    try:
                        token = self._refresh_adc_token(adc_json)
                        live_eps = {
                            str(a.get("endpoint") or "")
                            for a in self._list_remote_assignments(token)
                            if a.get("endpoint")
                        }
                        if known_ep not in live_eps:
                            msg = (
                                f"Colab VM ({known_ep}) is no longer active on Google Colab "
                                "(reclaimed/timed out by Google)."
                            )
                            self.db.append_job_logs(job_id, f"\n[colab] {msg}\n")
                            current = self.db.get_job(job_id)
                            if not (current and current.status == "cancelled"):
                                self.db.update_job(job_id, status="error", exit_code=1, error_message=msg)
                            try:
                                self.sync_live_quota(session_rec)
                            except Exception:
                                pass
                            return "error"
                    except Exception:
                        # Network unreachable — stay running until connectivity returns
                        pass
                return str(job["status"])

            try:
                payload = json.loads(marker_match.group(1))
            except Exception:
                return str(job["status"])

            chunk_b64 = str(payload.get("chunk_b64") or "")
            if chunk_b64:
                try:
                    chunk_text = base64.b64decode(chunk_b64).decode("utf-8", errors="replace")
                    if chunk_text:
                        self.db.append_job_logs(job_id, chunk_text)
                except Exception:
                    pass

            new_offset = int(payload.get("offset") or offset)
            offset_file.write_text(str(new_offset), encoding="utf-8")

            remote_state = str(payload.get("state") or "running")
            if remote_state in ("done", "dead"):
                rc = int(payload.get("rc") if payload.get("rc") is not None else 1)
                current = self.db.get_job(job_id)
                if not (current and current.status == "cancelled"):
                    final_status = "complete" if (remote_state == "done" and rc == 0) else "error"
                    err_msg = None if final_status == "complete" else (
                        f"Colab script exited with code {rc}"
                        if remote_state == "done"
                        else "Remote process terminated unexpectedly without exit code"
                    )
                    self.db.append_job_logs(
                        job_id,
                        f"\n[colab] Remote job finished (status={final_status}, exit_code={rc}). Stopping VM...\n",
                    )
                    self.db.update_job(
                        job_id,
                        status=final_status,
                        exit_code=rc,
                        error_message=err_msg,
                    )
                self._cleanup_remote_vm(adc_json, state_file, job_id)
                self.db.append_job_logs(job_id, "[colab] Session terminated.\n")
                try:
                    self.sync_live_quota(session_rec)
                except Exception:
                    pass
                return "complete" if (remote_state == "done" and rc == 0) else "error"

            return "running"
        finally:
            lock.release()

    def _refresh_adc_token(self, adc_json: str) -> str:
        from google.auth.transport.requests import Request as GoogleAuthRequest
        from google.oauth2.credentials import Credentials

        creds = Credentials.from_authorized_user_info(json.loads(adc_json))
        creds.refresh(GoogleAuthRequest())
        return str(creds.token)

    def _list_remote_assignments(self, access_token: str) -> list[dict[str, Any]]:
        import urllib.request

        req = urllib.request.Request(
            "https://colab.research.google.com/tun/m/assignments?authuser=0",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
        if raw.startswith(")]}'"):
            raw = raw.split("\n", 1)[1]
        data = json.loads(raw)
        if isinstance(data, dict) and isinstance(data.get("assignments"), list):
            return [a for a in data["assignments"] if isinstance(a, dict)]
        return []

    def _unassign_remote_endpoint(self, access_token: str, endpoint: str) -> tuple[bool, str]:
        import urllib.parse
        import urllib.request

        safe_ep = urllib.parse.quote(endpoint, safe="")
        url = f"https://colab.research.google.com/tun/m/unassign/{safe_ep}?authuser=0"
        base_headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
        }
        try:
            get_req = urllib.request.Request(url, headers=base_headers, method="GET")
            with urllib.request.urlopen(get_req, timeout=15) as gresp:
                graw = gresp.read().decode("utf-8")
            if graw.startswith(")]}'"):
                graw = graw.split("\n", 1)[1]
            gdata = json.loads(graw) if graw.strip() else {}
            xsrf_token = str(gdata.get("token") or "")

            post_headers = dict(base_headers)
            if xsrf_token:
                post_headers["X-Goog-Colab-Token"] = xsrf_token
            post_req = urllib.request.Request(url, data=b"", headers=post_headers, method="POST")
            with urllib.request.urlopen(post_req, timeout=15) as presp:
                presp.read()
            return True, f"Unassigned Colab VM {endpoint}"
        except Exception as exc:
            return False, f"Failed unassigning Colab VM {endpoint}: {exc}"

    def _extract_endpoint_from_state(self, state_file: Path, job_id: str) -> str | None:
        if not state_file.exists():
            return None
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        sessions = data.get("sessions") if isinstance(data, dict) else None
        if isinstance(sessions, dict):
            entry = sessions.get(job_id)
            if isinstance(entry, dict) and entry.get("endpoint"):
                return str(entry["endpoint"])
            for v in sessions.values():
                if isinstance(v, dict) and v.get("endpoint"):
                    return str(v["endpoint"])
        return None

    def unassign_all_remote(self, session_rec: dict[str, Any]) -> tuple[int, list[str]]:
        """Force-unassign every live Colab VM on this Google account (including orphan/external runtimes)."""
        if bool(session_rec.get("is_demo")):
            return 0, []
        adc_json = str(session_rec.get("api_key") or "").strip()
        if not adc_json:
            return 0, []
        details: list[str] = []
        unassigned = 0
        try:
            token = self._refresh_adc_token(adc_json)
            assignments = self._list_remote_assignments(token)
            for a in assignments:
                ep = str(a.get("endpoint") or "").strip()
                if not ep:
                    continue
                ok, msg = self._unassign_remote_endpoint(token, ep)
                details.append(msg)
                if ok:
                    unassigned += 1
        except Exception as exc:
            details.append(f"Failed listing/unassigning remote Colab VMs: {exc}")
        return unassigned, details

    def stop_job(self, job_id: str, session_rec: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Cancel a Colab job cleanly: mark cancelled first, stop remote VM (CLI + direct unassign), then terminate local proc."""
        # Mark cancelled in DB BEFORE terminating subprocess so worker thread never overwrites status to 'error'
        self.db.update_job(job_id, status="cancelled")

        notes: list[str] = []
        stopped = False
        state_file = self.settings.jobs_dir / job_id / "colab_sessions.json"
        known_endpoint = self._extract_endpoint_from_state(state_file, job_id)

        with self._procs_lock:
            proc = self._active_procs.pop(job_id, None)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                stopped = True
                notes.append("terminated local colab_cli process")
            except OSError:
                pass

        if session_rec and not bool(session_rec.get("is_demo")):
            adc_json = str(session_rec.get("api_key") or "").strip()
            if adc_json:
                # 1. Try `colab stop -s <job_id>` if state file exists
                if state_file.exists():
                    try:
                        with tempfile.TemporaryDirectory(prefix="colab_stop_") as tmp_cfg:
                            env, _ = _build_colab_env(adc_json, Path(tmp_cfg))
                            sp = subprocess.run(
                                _colab_cli_cmd()
                                + ["--auth", "adc", "--config", str(state_file), "stop", "-s", job_id],
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=25,
                                check=False,
                            )
                            if sp.returncode == 0:
                                stopped = True
                                notes.append("colab stop succeeded")
                    except Exception:
                        pass

                # 2. Directly verify & unassign the known endpoint via Google Colab `/tun/m/unassign` API
                try:
                    token = self._refresh_adc_token(adc_json)
                    live_eps = {
                        str(a.get("endpoint") or "")
                        for a in self._list_remote_assignments(token)
                        if a.get("endpoint")
                    }
                    if known_endpoint and known_endpoint in live_eps:
                        ok, umsg = self._unassign_remote_endpoint(token, known_endpoint)
                        notes.append(umsg)
                        if ok:
                            stopped = True
                    elif not known_endpoint and len(live_eps) == 1:
                        # Safe fallback: if state file wasn't written yet and this account has exactly 1 VM
                        only_ep = next(iter(live_eps))
                        ok, umsg = self._unassign_remote_endpoint(token, only_ep)
                        notes.append(umsg)
                        if ok:
                            stopped = True
                except Exception as exc:
                    notes.append(f"remote unassign check warning: {exc}")

        detail = "; ".join(notes) if notes else "cancelled"
        self.db.append_job_logs(job_id, f"\n[colab cancel] {detail}\n")
        return stopped, detail

    def stop_all_active(self) -> int:
        """Best-effort cleanup of all running Colab jobs on server shutdown so no VMs are orphaned."""
        with self._procs_lock:
            active_ids = list(self._active_procs.keys())
        stopped_count = 0
        for job_id in active_ids:
            job = self.db.get_job(job_id)
            rec = self.db.get_session_secret_record(job.session_name) if job else None
            try:
                self.stop_job(job_id, rec)
                stopped_count += 1
            except Exception:
                pass
        return stopped_count

    def check_usage(self, session_rec: dict[str, Any]) -> tuple[bool, str]:
        adc_json = str(session_rec.get("api_key") or "").strip()
        ok_adc, reason = validate_adc_json(adc_json)
        if not ok_adc:
            return False, reason
        with tempfile.TemporaryDirectory(prefix="colab_usage_") as tmp_cfg:
            env, state_path = _build_colab_env(adc_json, Path(tmp_cfg))
            cmd = _colab_cli_cmd() + ["--auth", "adc", "--config", str(state_path), "usage"]
            try:
                proc = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, timeout=30, check=False
                )
            except Exception as exc:
                return False, str(exc)
            out = f"{proc.stdout}\n{proc.stderr}".strip()
            return proc.returncode == 0, out

    def sync_live_quota(self, session_rec: dict[str, Any]) -> tuple[bool, str]:
        """Fetch real Compute Units, hourly burn rate, active assignments, eligible GPUs, and plan tier from Google Colab."""
        name = str(session_rec["name"])
        if bool(session_rec.get("is_demo")):
            return True, "demo"

        adc_json = str(session_rec.get("api_key") or "").strip()
        ok_adc, reason = validate_adc_json(adc_json)
        if not ok_adc:
            self.db.update_live_quota(name, quota_error=reason)
            return False, reason

        # Fast direct call to Google Colab's `/tun/m/ccu-info` (returns eligibleGpus + CU balance + active assignments)
        try:
            import urllib.request
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request as GoogleAuthRequest

            creds = Credentials.from_authorized_user_info(json.loads(adc_json))
            creds.refresh(GoogleAuthRequest())
            headers = {
                "Authorization": f"Bearer {creds.token}",
                "Accept": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
            }
            req = urllib.request.Request(
                "https://colab.research.google.com/tun/m/ccu-info?authuser=0",
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
            if raw.startswith(")]}'"):
                raw = raw.split("\n", 1)[1]
            data = json.loads(raw)

            balance = float(data.get("currentBalance") or 0.0)
            rate = float(data.get("consumptionRateHourly") or 0.0)
            active_cnt = int(data.get("assignmentsCount") or 0)
            eligible_gpus = [str(g) for g in (data.get("eligibleGpus") or [])]

            # Query real-time `/tun/m/assignments` (zero cache lag; `/tun/m/ccu-info` caches assignmentsCount for ~4-5 min after shutdown)
            try:
                assign_req = urllib.request.Request(
                    "https://colab.research.google.com/tun/m/assignments?authuser=0",
                    headers=headers,
                )
                with urllib.request.urlopen(assign_req, timeout=15) as aresp:
                    araw = aresp.read().decode("utf-8")
                if araw.startswith(")]}'"):
                    araw = araw.split("\n", 1)[1]
                adata = json.loads(araw)
                if isinstance(adata, dict) and isinstance(adata.get("assignments"), list):
                    active_cnt = len(adata["assignments"])
                    if active_cnt == 0:
                        rate = 0.0
            except Exception:
                pass

            gpu_set = {g.upper() for g in eligible_gpus}
            if "H100" in gpu_set or (balance >= 400.0 and "A100" in gpu_set):
                tier = "Pro+"
                max_conc = 2
            elif balance > 0.0 or "A100" in gpu_set or "L4" in gpu_set or "G4" in gpu_set:
                tier = "Pro"
                max_conc = 1
            else:
                tier = "Normal"
                max_conc = 1

            self.db.update_live_quota(
                name,
                quota_limit=balance,
                cu_rate_hourly=rate,
                external_active_count=active_cnt,
                plan_tier=tier,
                eligible_gpus=eligible_gpus,
                max_concurrent=max_conc,
                quota_error=None,
            )
            return True, f"{balance:.2f} CU ({tier}, GPUs={','.join(eligible_gpus)})"
        except Exception:
            # Fallback to `colab --auth adc usage` CLI
            ok, out = self.check_usage(session_rec)
            if not ok:
                short_err = out[:140] if out else "Failed querying Colab usage"
                self.db.update_live_quota(name, quota_error=short_err)
                return False, short_err

            bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out, re.IGNORECASE)
            rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", out, re.IGNORECASE)
            act_m = re.search(r"Active assignments:\s*(\d+)", out, re.IGNORECASE)

            balance = float(bal_m.group(1)) if bal_m else 0.0
            rate = float(rate_m.group(1)) if rate_m else 0.0
            active_cnt = int(act_m.group(1)) if act_m else 0
            tier = "Pro+" if balance >= 400.0 else ("Pro" if balance > 0.0 else "Normal")

            self.db.update_live_quota(
                name,
                quota_limit=balance,
                cu_rate_hourly=rate,
                external_active_count=active_cnt,
                plan_tier=tier,
                quota_error=None,
            )
            return True, out

