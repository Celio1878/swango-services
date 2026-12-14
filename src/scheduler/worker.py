"""APScheduler AsyncIOScheduler manager replacing GCP Cloud Scheduler ($0.00/mo local)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlmodel import Session

from src.config import get_settings
from src.core.db import get_engine
from src.db.models import EtlScheduleConfigRow
from src.etl.pipeline import ProgressCallback, run_pipeline

logger = logging.getLogger("swango.scheduler")

ETL_JOB_ID = "swango_local_nightly_etl"


class LocalEtlScheduler:
    """In-process APScheduler replacing GCP Cloud Scheduler + Cloud Run Job."""

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler(timezone="UTC")
        self._started = False

    @property
    def running(self) -> bool:
        return self._started and self._scheduler.running

    def start(self) -> None:
        if not self._started:
            self._scheduler.start()
            self._started = True
        self.sync_from_db()

    def shutdown(self) -> None:
        if self._started:
            try:
                self._scheduler.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
            self._started = False

    def get_config(self) -> EtlScheduleConfigRow:
        cfg = get_settings()
        with Session(get_engine()) as session:
            row = session.get(EtlScheduleConfigRow, "default")
            if row is None:
                row = EtlScheduleConfigRow(
                    id="default",
                    enabled=cfg.etl_cron_enabled,
                    hour=cfg.etl_cron_hour,
                    minute=cfg.etl_cron_minute,
                    timezone=cfg.etl_timezone,
                )
                session.add(row)
                session.commit()
                session.refresh(row)
            return row

    def sync_from_db(self) -> None:
        if not self._started:
            return
        row = self.get_config()
        existing = self._scheduler.get_job(ETL_JOB_ID)
        if existing is not None:
            self._scheduler.remove_job(ETL_JOB_ID)
        if row.enabled:
            trigger = CronTrigger(
                day_of_week="mon-fri",
                hour=row.hour,
                minute=row.minute,
                timezone=row.timezone,
            )
            self._scheduler.add_job(
                self.run_once,
                trigger=trigger,
                id=ETL_JOB_ID,
                replace_existing=True,
                misfire_grace_time=300,
            )
            logger.info("Scheduled local SwanGo ETL Mon-Fri %02d:%02d (%s).", row.hour, row.minute, row.timezone)

    async def run_once(
        self,
        *,
        include_annual_filings: bool = False,
        sources: list[str] | None = None,
        run_dbt: bool = True,
        full_refresh: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        target_dt = date.today() - timedelta(days=1)
        status = "ok"
        try:
            summary = await run_pipeline(
                target_date=target_dt,
                include_annual_filings=include_annual_filings,
                skip_dbt=not run_dbt,
                skip_sync=not run_dbt,
                full_refresh=full_refresh,
                sources=sources,
                dbt_target="local",
                on_progress=on_progress,
            )
        except Exception as exc:  # noqa: BLE001
            status = f"error:{exc}"
            summary = {"error": str(exc)}
            logger.exception("Scheduled local ETL run failed.")

        with Session(get_engine()) as session:
            row = session.get(EtlScheduleConfigRow, "default") or EtlScheduleConfigRow(id="default")
            row.last_run_at = datetime.now(UTC).isoformat()
            row.last_status = status
            row.last_summary_json = json.dumps(summary, ensure_ascii=False)
            session.merge(row)
            session.commit()
        return summary

    def status_dict(self) -> dict[str, Any]:
        row = self.get_config()
        job = self._scheduler.get_job(ETL_JOB_ID) if self._started else None
        next_run = job.next_run_time.isoformat() if job and job.next_run_time else None
        return {
            "running": self.running,
            "enabled": row.enabled,
            "hour": row.hour,
            "minute": row.minute,
            "timezone": row.timezone,
            "next_run_at": next_run,
            "last_run_at": row.last_run_at,
            "last_status": row.last_status,
        }


local_etl_scheduler = LocalEtlScheduler()
