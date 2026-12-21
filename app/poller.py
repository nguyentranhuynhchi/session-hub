from __future__ import annotations

import asyncio
import logging
import time

from app.colab_runner import ColabADCRunner
from app.config import Settings
from app.db import HubDatabase
from app.kaggle_runner import KaggleRunner

logger = logging.getLogger("session_hub.poller")


class PoolPoller:
    """Periodic background loop refreshing active Kaggle jobs and live Kaggle/Colab account quotas."""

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
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_quota_sync: float = 0.0

    async def start(self) -> None:
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="session-hub-poller")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def sync_account_quota(self, session_name: str) -> tuple[bool, str]:
        rec = self.db.get_session_secret_record(session_name)
        if not rec or rec.get("is_demo"):
            return True, "skipped"
        if rec["provider"] == "kaggle":
            return await asyncio.to_thread(self.kaggle_runner.sync_live_quota, rec)
        if rec["provider"] == "colab" and rec.get("api_key"):
            return await asyncio.to_thread(self.colab_runner.sync_live_quota, rec)
        return True, "no-adc"

    async def sync_all_quotas(self) -> int:
        synced = 0
        for s in self.db.list_sessions():
            if s.is_demo:
                continue
            try:
                ok, _ = await self.sync_account_quota(s.name)
                if ok:
                    synced += 1
            except Exception as exc:
                logger.warning("Quota sync failed for %s: %s", s.name, exc)
        self._last_quota_sync = time.monotonic()
        return synced

    async def poll_once(self, force_quota_sync: bool = False) -> dict[str, int]:
        refreshed = 0
        active_jobs = self.db.list_active_jobs()
        for job in active_jobs:
            session_rec = self.db.get_session_secret_record(job.session_name)
            if not session_rec or session_rec.get("is_demo"):
                continue
            try:
                if job.provider == "kaggle":
                    await asyncio.to_thread(self.kaggle_runner.refresh_job_status, session_rec, job.id)
                    refreshed += 1
                elif job.provider == "colab" and session_rec.get("api_key"):
                    await asyncio.to_thread(self.colab_runner.poll_job, session_rec, job.id)
                    refreshed += 1
            except Exception as exc:
                logger.warning("Failed refreshing %s job %s: %s", job.provider, job.id, exc)

        quotas_synced = 0
        if force_quota_sync or (time.monotonic() - self._last_quota_sync) >= 30.0:
            quotas_synced = await self.sync_all_quotas()

        return {"jobs_refreshed": refreshed, "quotas_synced": quotas_synced}

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.poll_once(force_quota_sync=False)
            except Exception as exc:
                logger.exception("Poller iteration failed: %s", exc)
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=float(self.settings.poll_interval_seconds)
                )
            except asyncio.TimeoutError:
                continue
