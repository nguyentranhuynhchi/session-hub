from __future__ import annotations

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
            f"[colab adc] Starting headless {resource_label} session '{job_id}' on account '{session_rec['name']}'...\n",
        )

        thread = threading.Thread(
            target=self._run_worker_thread,
            args=(session_rec, job_id, adc_json, script_path, gpu_flag, tpu_flag),
            daemon=True,
            name=f"colab-adc-{job_id}",
        )
        thread.start()
        return True, f"Started headless Colab ({resource_label}) job {job_id}"

    def _run_worker_thread(
        self,
        session_rec: dict[str, Any],
        job_id: str,
        adc_json: str,
        script_path: Path,
        gpu_flag: str | None,
        tpu_flag: str | None,
    ) -> None:
        state_file = script_path.parent / "colab_sessions.json"
        with tempfile.TemporaryDirectory(prefix="colab_adc_") as tmp_cfg:
            env, _ = _build_colab_env(adc_json, Path(tmp_cfg))
            cmd = _colab_cli_cmd() + [
                "--auth",
                "adc",
                "--config",
                str(state_file),
                "run",
                "--session",
                job_id,
                "--timeout",
                "0",
            ]
            if gpu_flag:
                cmd += ["--gpu", gpu_flag]
            elif tpu_flag:
                cmd += ["--tpu", tpu_flag]
            cmd.append(str(script_path))

            exit_code = 1
            err_msg: str | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    cwd=str(script_path.parent),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                with self._procs_lock:
                    self._active_procs[job_id] = proc

                assert proc.stdout is not None
                buf: list[str] = []
                last_flush = time.time()
                for line in proc.stdout:
                    buf.append(line)
                    if len(buf) >= 10 or (time.time() - last_flush) >= 2.0:
                        self.db.append_job_logs(job_id, "".join(buf))
                        buf.clear()
                        last_flush = time.time()
                if buf:
                    self.db.append_job_logs(job_id, "".join(buf))
                exit_code = proc.wait()
                if exit_code != 0:
                    err_msg = f"colab run exited with code {exit_code}"
            except Exception as exc:
                err_msg = f"Failed executing colab CLI: {exc}"
                self.db.append_job_logs(job_id, f"\n[ERROR] {err_msg}\n")
            finally:
                with self._procs_lock:
                    self._active_procs.pop(job_id, None)

            current = self.db.get_job(job_id)
            if not (current and current.status == "cancelled"):
                self.db.update_job(
                    job_id,
                    status="complete" if exit_code == 0 else "error",
                    exit_code=exit_code,
                    error_message=err_msg,
                )
            # Immediately refresh live assignments & quota so the account status drops to 0/N without waiting
            try:
                self.sync_live_quota(session_rec)
            except Exception:
                pass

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

