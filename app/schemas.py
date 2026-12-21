from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

ProviderType = Literal["kaggle", "colab"]
SessionStatus = Literal["free", "busy", "stale", "error"]
JobStatus = Literal["queued", "running", "complete", "error", "cancelled"]


class SessionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    provider: ProviderType
    identity: str = Field(..., min_length=1, max_length=128, description="Kaggle username or Colab email/label")
    api_key: str | None = Field(default=None, description="Kaggle API Token (KGAT_...) or Legacy Key (stored encrypted)")
    gpu_tier: str = Field(default="", max_length=64)
    plan_tier: str | None = Field(default=None, max_length=32)
    quota_limit: float = Field(default=30.0, ge=0.0)
    quota_used: float = Field(default=0.0, ge=0.0)
    max_concurrent: int = Field(default=2, ge=1, le=10)
    competition_slug: str | None = Field(default=None, max_length=128)
    description: str = Field(default="", max_length=256)
    is_demo: bool = Field(default=False)


class SessionUpdate(BaseModel):
    gpu_tier: str | None = None
    plan_tier: str | None = None
    quota_limit: float | None = Field(default=None, ge=0.0)
    quota_used: float | None = Field(default=None, ge=0.0)
    max_concurrent: int | None = Field(default=None, ge=1, le=10)
    competition_slug: str | None = None
    description: str | None = None
    api_key: str | None = None
    status: SessionStatus | None = None


class ActiveSessionChip(BaseModel):
    job_id: str
    title: str
    filename: str
    submitted_by: str
    resource_type: str
    status: JobStatus
    elapsed_text: str


class SessionOut(BaseModel):
    id: int
    account_code: str
    name: str
    provider: ProviderType
    identity: str
    status: SessionStatus
    gpu_tier: str
    plan_tier: str | None
    eligible_gpus: list[str] = Field(default_factory=list)
    quota_limit: float
    quota_used: float
    quota_synced_at: str | None = None
    quota_reset_at: str | None = None
    quota_error: str | None = None
    cu_rate_hourly: float | None = None
    external_active_count: int = 0
    max_concurrent: int
    running_jobs: int
    active_sessions: list[ActiveSessionChip] = Field(default_factory=list)
    competition_slug: str | None
    description: str
    owner_tag: str | None
    vram_used_mb: int | None
    vram_total_mb: int | None
    gpu_util_pct: int | None
    last_heartbeat_at: str | None
    heartbeat_age_text: str | None
    is_demo: bool
    has_credentials: bool
    worker_token_preview: str | None = None
    created_at: str
    updated_at: str


class JobCreate(BaseModel):
    session_name: str | None = Field(default=None, description="Specific account name or account_code, or omit to auto-pick an available account")
    provider: ProviderType | None = Field(default=None, description="Filter auto-pick by provider ('kaggle' or 'colab')")
    title: str = Field(default="training-run", min_length=1, max_length=100)
    filename: str = Field(default="train.py", min_length=1, max_length=128)
    code: str = Field(default="", description="Inline Python script source code to execute (optional if script_path is set)")
    script_path: str | None = Field(default=None, description="Local path to a Python script to read directly from disk")
    repo_path: str | None = Field(default=None, description="Optional local repo directory to zip+embed into the script (auto-extracts into ./_repo before running; ideal for offline Kaggle RTX Pro 6000)")
    repo_exclude: list[str] = Field(default_factory=list, description="Optional extra glob patterns to exclude when bundling repo_path")
    command: str | None = Field(default=None, description="Optional shell command for Colab worker")
    enable_gpu: bool = Field(default=True)
    enable_internet: bool = Field(default=True)
    accelerator: str | None = Field(default=None, description="Requested GPU/resource type (e.g., T4 x2, P100, NvidiaRtxPro6000, A100, L4, T4, CPU)")
    competition_slug: str | None = Field(default=None)
    dataset_sources: list[str] = Field(default_factory=list)
    submitted_by: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_code_or_script(self) -> "JobCreate":
        if not (self.code and self.code.strip()) and not (self.script_path and self.script_path.strip()):
            raise ValueError("Either 'code' or 'script_path' must be provided.")
        return self


class JobOut(BaseModel):
    id: str
    session_name: str
    provider: ProviderType
    title: str
    filename: str
    resource_type: str
    status: JobStatus
    kernel_ref: str | None
    submitted_by: str
    queued_minutes: float
    elapsed_minutes: float
    elapsed_text: str
    queue_alert: bool
    exit_code: int | None
    error_message: str | None
    output_dir: str | None
    output_files: list[str] = Field(default_factory=list)
    created_at: str
    started_at: str | None
    finished_at: str | None
    updated_at: str


class UserUsageStat(BaseModel):
    user: str
    active_sessions: int
    total_sessions: int
    completed_sessions: int
    error_sessions: int
    total_minutes: float
    active_slot_pct: float
    pool_total_slots: int
    resources_used: list[str] = Field(default_factory=list)
    last_active_at: str | None = None


class ColabHeartbeatRequest(BaseModel):
    session_name: str
    status: Literal["free", "busy"] = "free"
    gpu_tier: str | None = None
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    gpu_util_pct: int | None = None
    cu_remaining: float | None = None
    owner_tag: str | None = None
    seconds_left: int | None = None


class ColabLogUpload(BaseModel):
    logs: str
    append: bool = True


class ColabJobCompleteRequest(BaseModel):
    status: Literal["complete", "error"]
    exit_code: int = 0
    error_message: str | None = None
    logs: str | None = None
    outputs: dict[str, str] = Field(default_factory=dict)


class PoolOverview(BaseModel):
    total: int
    free: int
    busy: int
    stale: int
    total_slots: int
    used_slots: int
    available_slots: int
    active_users: int
    alerts: list[str]
    sessions: list[SessionOut]
    active_jobs: list[JobOut]
    users: list[UserUsageStat]
    server_time: str


class GenericMessage(BaseModel):
    ok: bool = True
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
