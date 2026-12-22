from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from app.config import Settings
from app.db import HubDatabase


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return slug[:42] or "run"


def _build_kaggle_env(username: str, api_key: str, cfg_dir: Path) -> dict[str, str]:
    """Create an isolated environment for a single Kaggle account (never touches ~/.kaggle).

    Supports both:
    - Modern Kaggle API Access Tokens (`KGAT_...`) via `KAGGLE_API_TOKEN`
    - Legacy API Keys (`kaggle.json`) via `KAGGLE_USERNAME` + `KAGGLE_KEY` + `KAGGLE_CONFIG_DIR`
    """
    cfg_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("KAGGLE_API_TOKEN", None)
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)

    token = api_key.strip()
    if token.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = token
    else:
        kaggle_json = cfg_dir / "kaggle.json"
        kaggle_json.write_text(
            json.dumps({"username": username, "key": token}), encoding="utf-8"
        )
        try:
            kaggle_json.chmod(0o600)
        except OSError:
            pass
        env["KAGGLE_USERNAME"] = username
        env["KAGGLE_KEY"] = token
    return env


# Competitions that unlock special Kaggle GPUs when the account has accepted rules (userHasEntered=True)
GPU_GRANTING_COMPETITIONS: dict[str, list[str]] = {
    "generalist-gaming-agent": ["RtxPro6000", "L4 x4"],
}


def parse_kaggle_accelerator(
    enable_gpu: bool, accelerator: str | None
) -> tuple[str | None, str, bool, bool]:
    """Return (machine_shape, display_resource_type, effective_gpu, effective_tpu)."""
    raw = (accelerator or "").strip()
    norm = raw.upper().replace("-", "").replace("_", "").replace(" ", "")

    if norm in ("CPU", "NONE") or (not enable_gpu and "TPU" not in norm):
        return None, "Kaggle CPU", False, False
    if "TPU" in norm:
        return "Tpu1VmV38", "Kaggle TPU v3-8", False, True
    if "P100" in norm:
        return "NvidiaTeslaP100", "Kaggle P100", True, False
    if "RTXPRO6000" in norm or "RTX6000" in norm:
        return "NvidiaRtxPro6000", "Kaggle RTX Pro 6000", True, False
    if "L4" in norm:
        return "NvidiaL4x4", "Kaggle L4 x4", True, False
    if "T4" in norm or not norm or norm in ("GPU", "A100", "H100", "G4"):
        return "NvidiaTeslaT4", "Kaggle T4 x2", True, False
    return raw, f"Kaggle {raw}", True, False


def _display_label_from_machine_shape(shape: str | None, enable_gpu: bool) -> str:
    s = (shape or "").strip().lower()
    if s in ("", "none"):
        return "Kaggle T4 x2" if enable_gpu else "Kaggle CPU"
    if "rtxpro6000" in s or "rtx6000" in s:
        return "Kaggle RTX Pro 6000"
    if "l4" in s:
        return "Kaggle L4 x4"
    if "p100" in s:
        return "Kaggle P100"
    if "t4" in s:
        return "Kaggle T4 x2"
    if "tpu" in s:
        return "Kaggle TPU v3-8"
    return f"Kaggle {shape}"


def _kaggle_cli_cmd() -> list[str]:
    if shutil.which("kaggle"):
        return ["kaggle"]
    return ["python", "-m", "kaggle.cli"]


def parse_kaggle_status_output(output: str) -> str:
    low = output.lower()
    if "complete" in low:
        return "complete"
    if "running" in low:
        return "running"
    if "queued" in low:
        return "queued"
    if "cancel" in low:
        return "cancelled"
    if "error" in low or "fail" in low:
        return "error"
    return "running"


class KaggleRunner:
    """Executes real Kaggle kernel pushes, status checks, and output downloads via isolated per-account envs."""

    def __init__(self, settings: Settings, db: HubDatabase) -> None:
        self.settings = settings
        self.db = db

    def push_job(self, session_rec: dict[str, Any], job_id: str) -> tuple[bool, str, str | None]:
        job = self.db.get_job_raw(job_id)
        if not job:
            return False, "Job not found", None

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        is_demo = bool(session_rec.get("is_demo"))

        kernel_slug = f"{slugify(job['title'])}-{job_id[-6:]}"
        kernel_ref = f"{username}/{kernel_slug}"

        if is_demo:
            self.db.update_job(job_id, status="running", kernel_ref=kernel_ref)
            self.db.append_job_logs(
                job_id,
                f"[DEMO] Pushed {job['filename']} to Kaggle kernel '{kernel_ref}' "
                f"(GPU={bool(job['enable_gpu'])}, tier={session_rec['gpu_tier']}).\n"
                f"[DEMO] Epoch 1/3 - loss: 0.4821 - val_loss: 0.4105\n"
                f"[DEMO] Epoch 2/3 - loss: 0.2910 - val_loss: 0.2784\n"
                f"[DEMO] Epoch 3/3 - loss: 0.1842 - val_loss: 0.1950\n",
            )
            out_dir = Path(job["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "metrics.json").write_text(
                json.dumps({"kernel_ref": kernel_ref, "val_loss": 0.1950, "demo": True}, indent=2),
                encoding="utf-8",
            )
            self.db.update_job(
                job_id,
                status="complete",
                exit_code=0,
                output_files=["metrics.json"],
            )
            return True, f"Demo run completed on {kernel_ref}", kernel_ref

        if not api_key:
            msg = f"Session '{session_rec['name']}' has no Kaggle API key configured."
            self.db.update_job(job_id, status="error", error_message=msg, exit_code=1)
            return False, msg, None

        work_dir = self.settings.jobs_dir / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = Path(job["filename"]).name
        code_path = work_dir / safe_filename
        code_path.write_text(job["code"], encoding="utf-8")

        comp_slug = job["competition_slug"] or session_rec.get("competition_slug")
        dataset_sources = json.loads(job["dataset_sources_json"] or "[]")
        machine_shape, resource_label, eff_gpu, eff_tpu = parse_kaggle_accelerator(
            bool(job["enable_gpu"]), job.get("accelerator")
        )
        eff_internet = bool(job["enable_internet"])
        if machine_shape == "NvidiaRtxPro6000":
            if not comp_slug:
                comp_slug = "generalist-gaming-agent"
            if eff_internet:
                eff_internet = False
                self.db.append_job_logs(
                    job_id,
                    "[kaggle note] Auto-disabled internet because NvidiaRtxPro6000 on "
                    f"'{comp_slug}' requires enable_internet=false (attach code/data via dataset_sources).\n",
                )
        self.db.update_job(job_id, resource_type=resource_label)

        metadata: dict[str, Any] = {
            "id": kernel_ref,
            "title": f"{job['title']} {job_id[-6:]}",
            "code_file": safe_filename,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": eff_gpu,
            "enable_tpu": eff_tpu,
            "enable_internet": eff_internet,
            "dataset_sources": dataset_sources,
            "competition_sources": [comp_slug] if comp_slug else [],
            "kernel_sources": [],
            "model_sources": [],
        }
        if machine_shape:
            metadata["machine_shape"] = machine_shape

        (work_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        with tempfile.TemporaryDirectory(prefix="kaggle_cfg_") as tmp_cfg:
            env = _build_kaggle_env(username, api_key, Path(tmp_cfg))
            cmd = _kaggle_cli_cmd() + ["kernels", "push", "-p", str(work_dir)]
            try:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except Exception as exc:
                msg = f"Failed to run kaggle CLI: {exc}"
                self.db.update_job(job_id, status="error", error_message=msg, exit_code=1)
                self.db.append_job_logs(job_id, f"[ERROR] {msg}\n")
                return False, msg, kernel_ref

        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        self.db.append_job_logs(job_id, f"[kaggle push]\n{combined}\n")

        # Kaggle push prints the canonical URL with the true account handle (important for KGAT_ tokens)
        m_ref = re.search(r"kaggle\.com/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)", combined)
        if m_ref:
            kernel_ref = m_ref.group(1)
            username, kernel_slug = kernel_ref.split("/", 1)

        low_out = combined.lower()
        push_failed = (
            proc.returncode != 0
            or "kernel push error" in low_out
            or "400 - bad request" in low_out
            or "403 - forbidden" in low_out
            or "401 - unauthorized" in low_out
        )
        if push_failed:
            self.db.update_job(
                job_id,
                status="error",
                kernel_ref=kernel_ref,
                exit_code=proc.returncode or 1,
                error_message=combined or "kaggle kernels push failed",
            )
            return False, combined or "kaggle kernels push failed", kernel_ref

        # Verify actual assigned machineShape from Kaggle metadata so UI never shows a false GPU
        verified_label = resource_label
        try:
            from kagglesdk import KaggleClient
            from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

            sdk_kwargs: dict[str, Any] = (
                {"api_token": api_key}
                if api_key.startswith("KGAT_")
                else {"username": username, "password": api_key}
            )
            with KaggleClient(**sdk_kwargs) as kaggle:
                greq = ApiGetKernelRequest()
                greq.user_name = username
                greq.kernel_slug = kernel_slug
                gresp = kaggle.kernels.kernels_api_client.get_kernel(greq)
                actual_shape = getattr(gresp.metadata, "machine_shape", None)
                actual_gpu = bool(getattr(gresp.metadata, "enable_gpu", eff_gpu))
                verified_label = _display_label_from_machine_shape(actual_shape, actual_gpu)
                self.db.append_job_logs(
                    job_id,
                    f"[kaggle verified] machineShape={actual_shape} enableGpu={actual_gpu} "
                    f"enableInternet={getattr(gresp.metadata, 'enable_internet', eff_internet)}\n",
                )
        except Exception:
            pass

        self.db.update_job(
            job_id,
            status="queued",
            kernel_ref=kernel_ref,
            resource_type=verified_label,
        )
        return True, f"Pushed to Kaggle kernel {kernel_ref} ({verified_label})", kernel_ref

    def _effective_kernel_ref(self, job: dict[str, Any]) -> str:
        ref = str(job.get("kernel_ref") or "").strip()
        logs = str(job.get("logs") or "")
        m_ref = re.search(r"kaggle\.com/code/([A-Za-z0-9_-]+/[A-Za-z0-9_-]+)", logs)
        if m_ref and m_ref.group(1) != ref:
            ref = m_ref.group(1)
            try:
                self.db.update_job(str(job["id"]), kernel_ref=ref)
            except Exception:
                pass
        return ref

    def stop_job(self, session_rec: dict[str, Any], job_id: str) -> tuple[bool, str]:
        """Terminate a queued/running Kaggle kernel on the cloud via `delete_kernel` so it stops burning GPU quota."""
        job = self.db.get_job_raw(job_id)
        if not job:
            return False, "Job not found"
        if bool(session_rec.get("is_demo")):
            return True, "Cancelled demo Kaggle job"

        kernel_ref = self._effective_kernel_ref(job)
        if not kernel_ref or "/" not in kernel_ref:
            return True, "No remote Kaggle kernel_ref to terminate"

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        if not api_key:
            return False, f"Missing Kaggle API key to stop {kernel_ref}"

        owner, slug = kernel_ref.split("/", 1)
        try:
            from kagglesdk import KaggleClient
            from kagglesdk.kernels.types.kernels_api_service import ApiDeleteKernelRequest

            sdk_kwargs: dict[str, Any] = (
                {"api_token": api_key}
                if api_key.startswith("KGAT_")
                else {"username": username, "password": api_key}
            )
            with KaggleClient(**sdk_kwargs) as kaggle:
                dreq = ApiDeleteKernelRequest()
                dreq.user_name = owner
                dreq.kernel_slug = slug
                dresp = kaggle.kernels.kernels_api_client.delete_kernel(dreq)
                err_msg = getattr(dresp, "error_message", None)
                if err_msg:
                    msg = f"Kaggle delete_kernel warning for {kernel_ref}: {err_msg}"
                    self.db.append_job_logs(job_id, f"[kaggle cancel] {msg}\n")
                    return False, msg

            msg = f"Deleted Kaggle kernel {kernel_ref} to terminate remote execution"
            self.db.append_job_logs(job_id, f"[kaggle cancel] {msg}\n")
            return True, msg
        except Exception as exc:
            msg = (
                f"Could not remote-stop Kaggle kernel {kernel_ref}: {exc}. "
                f"Check https://www.kaggle.com/code/{kernel_ref}"
            )
            self.db.append_job_logs(job_id, f"[kaggle cancel warning] {msg}\n")
            return False, msg

    def refresh_job_status(self, session_rec: dict[str, Any], job_id: str) -> str:
        job = self.db.get_job_raw(job_id)
        if not job or not job.get("kernel_ref"):
            return "error"
        if bool(session_rec.get("is_demo")):
            return str(job["status"])

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        if not api_key:
            return str(job["status"])

        with tempfile.TemporaryDirectory(prefix="kaggle_cfg_") as tmp_cfg:
            env = _build_kaggle_env(username, api_key, Path(tmp_cfg))
            eff_ref = self._effective_kernel_ref(job)
            cmd = _kaggle_cli_cmd() + ["kernels", "status", eff_ref]
            try:
                proc = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, timeout=60, check=False
                )
            except Exception as exc:
                self.db.append_job_logs(job_id, f"[poll warning] {exc}\n")
                return str(job["status"])

        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            self.db.append_job_logs(job_id, f"[status warning] {combined}\n")
            return str(job["status"])

        new_status = parse_kaggle_status_output(combined)
        if new_status != job["status"]:
            self.db.append_job_logs(job_id, f"[kaggle status] {combined}\n")
            self.db.update_job(
                job_id,
                status=new_status,
                exit_code=0 if new_status == "complete" else (1 if new_status == "error" else None),
                error_message=combined if new_status == "error" else None,
            )
            if new_status in ("complete", "error"):
                self.download_outputs(session_rec, job_id)
        return new_status

    def download_outputs(self, session_rec: dict[str, Any], job_id: str) -> tuple[bool, list[str], str]:
        job = self.db.get_job_raw(job_id)
        if not job:
            return False, [], "Job not found"

        out_dir = Path(job["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        if bool(session_rec.get("is_demo")):
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
            self.db.update_job(job_id, output_files=files)
            return True, files, str(out_dir)

        if not job.get("kernel_ref"):
            return False, [], "Job has no kernel_ref"

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        if not api_key:
            return False, [], "Missing Kaggle API key"

        with tempfile.TemporaryDirectory(prefix="kaggle_cfg_") as tmp_cfg:
            env = _build_kaggle_env(username, api_key, Path(tmp_cfg))
            eff_ref = self._effective_kernel_ref(job)
            cmd = _kaggle_cli_cmd() + [
                "kernels",
                "output",
                eff_ref,
                "-p",
                str(out_dir),
            ]
            try:
                proc = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, timeout=180, check=False
                )
            except Exception as exc:
                return False, [], f"Failed downloading outputs: {exc}"

        files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
        self.db.update_job(job_id, output_files=files)

        # Ingest any .log file into job logs for easy reading via Antigravity MCP
        for rel in files:
            if rel.endswith(".log"):
                log_path = out_dir / rel
                try:
                    content = log_path.read_text(encoding="utf-8", errors="replace")[-20000:]
                    self.db.append_job_logs(job_id, f"\n--- {rel} ---\n{content}\n")
                except OSError:
                    pass

        if proc.returncode != 0:
            return False, files, f"{proc.stdout}\n{proc.stderr}".strip()
        return True, files, str(out_dir)

    def sync_live_quota(self, session_rec: dict[str, Any]) -> tuple[bool, str]:
        """Fetch real weekly GPU quota statistics from Kaggle's official `/api/v1/kernels/quota` API."""
        name = str(session_rec["name"])
        if bool(session_rec.get("is_demo")):
            return True, "demo"
        api_key = str(session_rec.get("api_key") or "").strip()
        username = str(session_rec.get("identity") or "").strip()
        if not api_key:
            self.db.update_live_quota(name, quota_error="Missing Kaggle API key")
            return False, "Missing Kaggle API key"

        try:
            from kagglesdk import KaggleClient
            from kagglesdk.competitions.types.competition_api_service import (
                ApiGetCompetitionRequest,
            )
            from kagglesdk.kernels.types.kernels_api_service import (
                ApiGetAcceleratorQuotaStatisticsRequest,
            )

            kwargs: dict[str, Any] = (
                {"api_token": api_key}
                if api_key.startswith("KGAT_")
                else {"username": username, "password": api_key}
            )
            detected_comp: str | None = session_rec.get("competition_slug") or None
            eligible_gpus: list[str] = []

            with KaggleClient(**kwargs) as kaggle:
                resp = kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(
                    ApiGetAcceleratorQuotaStatisticsRequest()
                )
                # Check real competition membership (`userHasEntered`) for GPU-granting competitions
                for slug, comp_gpus in GPU_GRANTING_COMPETITIONS.items():
                    try:
                        creq = ApiGetCompetitionRequest()
                        creq.competition_name = slug
                        cresp = kaggle.competitions.competition_api_client.get_competition(creq)
                        cdata = json.loads(repr(cresp))
                        if cdata.get("userHasEntered") is True:
                            for g in comp_gpus:
                                if g not in eligible_gpus:
                                    eligible_gpus.append(g)
                            if not detected_comp:
                                detected_comp = slug
                    except Exception:
                        pass

            if "T4 x2" not in eligible_gpus:
                eligible_gpus.append("T4 x2")

            used_h = 0.0
            total_h = 30.0
            if resp.gpu_quota is not None:
                if resp.gpu_quota.time_used is not None:
                    used_h = resp.gpu_quota.time_used.total_seconds() / 3600.0
                if resp.gpu_quota.total_time_allowed is not None:
                    total_h = resp.gpu_quota.total_time_allowed.total_seconds() / 3600.0

            reset_iso = resp.quota_refresh_time.isoformat() if resp.quota_refresh_time else None
            plan_badge = f"{int(round(total_h))}h"
            self.db.update_live_quota(
                name,
                quota_used=used_h,
                quota_limit=total_h,
                quota_reset_at=reset_iso,
                plan_tier=plan_badge,
                eligible_gpus=eligible_gpus,
                competition_slug=detected_comp,
                quota_error=None,
            )
            return True, f"{used_h:.2f}/{total_h:.0f}h (GPUs={','.join(eligible_gpus)})"
        except Exception as exc:
            msg = str(exc)
            short_err = "401 Unauthorized (key expired/invalid)" if "401" in msg else msg[:140]
            self.db.update_live_quota(name, quota_error=short_err)
            return False, short_err

    def _resolve_kaggle_owner(
        self, username: str, api_key: str, env: dict[str, str]
    ) -> str:
        """Resolve the real Kaggle handle for dataset-metadata.json (handles KGAT_ tokens)."""
        fallback = username.strip()
        if not api_key.startswith("KGAT_"):
            return fallback
        for subcmd in (["datasets", "list", "-m", "-v"], ["kernels", "list", "-m", "--csv"]):
            try:
                proc = subprocess.run(
                    _kaggle_cli_cmd() + subcmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    reader = csv.DictReader(io.StringIO(proc.stdout.strip()))
                    for row in reader:
                        ref = (row.get("ref") or "").strip()
                        if "/" in ref:
                            return ref.split("/", 1)[0]
            except Exception:
                pass
        return fallback

    def list_datasets(
        self,
        session_rec: dict[str, Any],
        search: str | None = None,
        mine: bool = True,
        page: int = 1,
    ) -> tuple[bool, list[dict[str, Any]], str]:
        """List Kaggle datasets for an account (defaults to `--mine`, including private datasets)."""
        if bool(session_rec.get("is_demo")):
            return True, [], "demo"

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        if not api_key:
            return False, [], f"Session '{session_rec['name']}' has no Kaggle API key configured."

        cmd = _kaggle_cli_cmd() + ["datasets", "list", "-v", "-p", str(max(1, int(page)))]
        if mine:
            cmd.append("-m")
        if search:
            cmd.extend(["-s", str(search).strip()])

        with tempfile.TemporaryDirectory(prefix="kaggle_cfg_") as tmp_cfg:
            env = _build_kaggle_env(username, api_key, Path(tmp_cfg))
            try:
                proc = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, timeout=60, check=False
                )
            except Exception as exc:
                return False, [], f"Failed running kaggle datasets list: {exc}"

        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            return False, [], combined or "kaggle datasets list failed"

        stdout_lines = [
            ln for ln in proc.stdout.splitlines()
            if ln.strip() and not ln.lstrip().startswith("Warning:")
        ]
        stdout_clean = "\n".join(stdout_lines).strip()
        if not stdout_clean or stdout_clean.lower().startswith("no datasets found"):
            return True, [], stdout_clean or "No datasets found"

        rows: list[dict[str, Any]] = []
        try:
            reader = csv.DictReader(io.StringIO(stdout_clean))
            for row in reader:
                if any(v for v in row.values()):
                    rows.append({k: (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k})
        except Exception:
            return True, [], stdout_clean
        return True, rows, f"Found {len(rows)} dataset(s)"

    def upload_dataset(
        self,
        session_rec: dict[str, Any],
        source_path: str,
        slug: str | None = None,
        title: str | None = None,
        is_private: bool = True,
        dir_mode: str = "zip",
        version_notes: str = "Updated via Session Hub",
        update_if_exists: bool = True,
        owner_username: str | None = None,
    ) -> tuple[bool, str | None, str, str]:
        """Create or update a Kaggle dataset from a local file or directory using isolated per-account creds."""
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            return False, None, "error", f"Source path does not exist: {src}"

        base_slug = slugify(slug or title or src.stem)
        if len(base_slug) < 6:
            base_slug = f"{base_slug}-dataset"[:50]
        clean_title = (title or base_slug).strip()
        if len(clean_title) < 6:
            clean_title = f"{clean_title} Dataset"
        clean_title = clean_title[:50]

        if bool(session_rec.get("is_demo")):
            ref = f"{session_rec['identity']}/{base_slug}"
            return True, ref, "created", f"[DEMO] Created Kaggle dataset {ref} from {src}"

        username = str(session_rec["identity"]).strip()
        api_key = str(session_rec.get("api_key") or "").strip()
        if not api_key:
            return False, None, "error", f"Session '{session_rec['name']}' has no Kaggle API key configured."

        if dir_mode not in ("zip", "tar", "skip"):
            dir_mode = "zip"

        with tempfile.TemporaryDirectory(prefix="kaggle_cfg_") as tmp_cfg, tempfile.TemporaryDirectory(
            prefix="kaggle_ds_stage_"
        ) as tmp_stage:
            env = _build_kaggle_env(username, api_key, Path(tmp_cfg))
            owner = (owner_username or "").strip() or self._resolve_kaggle_owner(username, api_key, env)
            dataset_ref = f"{owner}/{base_slug}"

            stage_dir = Path(tmp_stage)
            if src.is_file():
                shutil.copy2(src, stage_dir / src.name)
            else:
                for item in src.iterdir():
                    if item.name == "dataset-metadata.json":
                        continue
                    dst = stage_dir / item.name
                    if item.is_dir():
                        shutil.copytree(item, dst)
                    else:
                        shutil.copy2(item, dst)

            metadata = {
                "title": clean_title,
                "id": dataset_ref,
                "licenses": [{"name": "CC0-1.0"}],
            }
            (stage_dir / "dataset-metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

            create_cmd = _kaggle_cli_cmd() + [
                "datasets",
                "create",
                "-p",
                str(stage_dir),
                "-q",
                "-r",
                dir_mode,
            ]
            if not is_private:
                create_cmd.append("-u")

            try:
                proc = subprocess.run(
                    create_cmd, env=env, capture_output=True, text=True, timeout=600, check=False
                )
            except Exception as exc:
                return False, dataset_ref, "error", f"Failed running kaggle datasets create: {exc}"

            combined = f"{proc.stdout}\n{proc.stderr}".strip()
            low = combined.lower()
            already_exists = (
                "already in use" in low
                or "already exists" in low
                or "409" in low
                or "duplicate" in low
            )

            if proc.returncode == 0 and "error" not in low and not already_exists:
                return True, dataset_ref, "created", combined or f"Created {dataset_ref}"

            if update_if_exists and already_exists:
                ver_cmd = _kaggle_cli_cmd() + [
                    "datasets",
                    "version",
                    "-p",
                    str(stage_dir),
                    "-m",
                    version_notes or "Updated via Session Hub",
                    "-q",
                    "-r",
                    dir_mode,
                ]
                try:
                    vproc = subprocess.run(
                        ver_cmd, env=env, capture_output=True, text=True, timeout=600, check=False
                    )
                except Exception as exc:
                    return False, dataset_ref, "error", f"Failed running kaggle datasets version: {exc}"
                vcombined = f"{vproc.stdout}\n{vproc.stderr}".strip()
                if vproc.returncode == 0 and "400" not in vcombined and "403" not in vcombined and "401" not in vcombined:
                    return True, dataset_ref, "updated", vcombined or f"Updated {dataset_ref}"
                return False, dataset_ref, "error", vcombined or "kaggle datasets version failed"

            return False, dataset_ref, "error", combined or "kaggle datasets create failed"


