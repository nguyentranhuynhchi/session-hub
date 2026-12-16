from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    access_token: str
    encryption_key: str
    data_dir: Path
    poll_interval_seconds: int
    queue_alert_minutes: int
    colab_stale_seconds: int
    public_url: str

    @property
    def db_path(self) -> Path:
        return self.data_dir / "hub.db"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def fernet_key_path(self) -> Path:
        return self.data_dir / ".fernet.key"


def load_settings() -> Settings:
    data_dir = Path(os.getenv("HUB_DATA_DIR", "./data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "jobs").mkdir(parents=True, exist_ok=True)
    (data_dir / "outputs").mkdir(parents=True, exist_ok=True)

    return Settings(
        access_token=os.getenv("HUB_ACCESS_TOKEN", "dev-local-token").strip(),
        encryption_key=os.getenv("HUB_ENCRYPTION_KEY", "").strip(),
        data_dir=data_dir,
        poll_interval_seconds=max(5, int(os.getenv("POLL_INTERVAL_SECONDS", "10"))),
        queue_alert_minutes=max(1, int(os.getenv("QUEUE_ALERT_MINUTES", "15"))),
        colab_stale_seconds=max(15, int(os.getenv("COLAB_STALE_SECONDS", "90"))),
        public_url=os.getenv("HUB_PUBLIC_URL", "http://localhost:8000").rstrip("/"),
    )
