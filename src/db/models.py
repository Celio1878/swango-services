"""SQLModel tables for local SwanGo workspace state, DuckDB Gold hot cache, SHA-256 audit log, and AI cache."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlmodel import Field, SQLModel


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class LocalWorkspaceRow(SQLModel, table=True):
    """Single-user or multi-workspace local financial cockpit persisted in SQLite WAL."""

    __tablename__ = "local_workspaces"

    id: str = Field(default="default", primary_key=True)
    name: str = Field(default="Meu Workspace SwanGo")
    privacy_veil: bool = Field(default=False)
    state_json: str = Field(default="{}")
    updated_at: str = Field(default_factory=_utc_now_iso, index=True)


class AssetCacheRow(SQLModel, table=True):
    """Publish-gated Gold market cache synced locally from dbt-duckdb `mart_b3_hot_cache`."""

    __tablename__ = "b3_asset_cache"

    ticker: str = Field(primary_key=True)
    company_name: str = Field(default="")
    sector: str = Field(default="Outros", index=True)
    subsector: str = Field(default="")
    asset_class: str = Field(default="STOCK", index=True)
    cvm_code: str | None = Field(default=None)
    cnpj: str | None = Field(default=None)
    sec_cik: str | None = Field(default=None)
    close_price_brl: float = Field(default=0.0)
    price_change_1d_pct: float = Field(default=0.0)
    price_change_12m_pct: float = Field(default=0.0)
    price_history_12m_json: str = Field(default="[]")
    fundamentals_4q_json: str = Field(default="[]")
    multiples_json: str = Field(default="{}")
    risk_metrics_json: str = Field(default="{}")
    sector_percentiles_json: str = Field(default="{}")
    correlations_json: str = Field(default="[]")
    provenance_json: str = Field(default="{}")
    deterministic_score: int = Field(default=50)
    last_cvm_filing_version: str = Field(default="dbt-gold")
    updated_at: str = Field(default_factory=_utc_now_iso)


class MacroBenchmarkRow(SQLModel, table=True):
    """Latest Brazilian macro benchmarks synced from dbt-duckdb `mart_macro_benchmarks`."""

    __tablename__ = "macro_benchmarks"

    id: str = Field(default="BR_MACRO", primary_key=True)
    selic_annual_pct: float = Field(default=0.0)
    cdi_annual_pct: float = Field(default=0.0)
    ipca_12m_pct: float = Field(default=0.0)
    ptax_usd_brl: float = Field(default=0.0)
    tesouro_ipca_2035_real_pct: float = Field(default=0.0)
    ibov_12m_series_json: str = Field(default="[]")
    updated_at: str = Field(default_factory=_utc_now_iso)


class PipelineHealthRow(SQLModel, table=True):
    """Glass-Box dbt-duckdb quality test & source freshness telemetry."""

    __tablename__ = "data_pipeline_health"

    pipeline_id: str = Field(default="swango_local_dbt", primary_key=True)
    status: str = Field(default="uninitialized")
    tests_passed: int = Field(default=0)
    tests_failed: int = Field(default=0)
    freshness_json: str = Field(default="{}")
    assets_synced: int = Field(default=0)
    updated_at: str = Field(default_factory=_utc_now_iso)


class VerificationEventRow(SQLModel, table=True):
    """Append-only SHA-256 tamper-evident audit & snapshot counter-review chain."""

    __tablename__ = "verification_events"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    workspace_id: str = Field(default="default", index=True)
    actor_name: str = Field(default="local-owner")
    actor_role: str = Field(default="owner")
    action: str = Field(default="verified")
    comment: str = Field(default="")
    payload_sha256: str = Field(default="", index=True)
    previous_hash: str = Field(default="GENESIS")
    signature_hash: str = Field(default="", index=True)
    created_at: str = Field(default_factory=_utc_now_iso, index=True)


class ReportCacheRow(SQLModel, table=True):
    """Local cache of Critic-verified multi-pass analytical research dossiers."""

    __tablename__ = "report_cache"

    cache_key: str = Field(primary_key=True)
    ticker: str = Field(index=True)
    filing_version: str = Field(default="LIVE")
    language: str = Field(default="pt")
    model_used: str = Field(default="deterministic")
    critic_score: int = Field(default=100)
    report_json: str = Field(default="{}")
    updated_at: str = Field(default_factory=_utc_now_iso)


class MerchantPriorRow(SQLModel, table=True):
    """Self-learning local Naive Bayes merchant-to-category priors."""

    __tablename__ = "merchant_category_priors"

    id: str = Field(primary_key=True)  # "{token}::{category}"
    merchant_token: str = Field(index=True)
    category: str = Field(index=True)
    hits: int = Field(default=1)
    updated_at: str = Field(default_factory=_utc_now_iso)


class EtlScheduleConfigRow(SQLModel, table=True):
    """Local APScheduler configuration for automated B3/CVM/BCB/Crypto/SEC DuckDB refreshes."""

    __tablename__ = "etl_schedule_config"

    id: str = Field(default="default", primary_key=True)
    enabled: bool = Field(default=False)
    hour: int = Field(default=22)
    minute: int = Field(default=30)
    timezone: str = Field(default="America/Sao_Paulo")
    last_run_at: str = Field(default="")
    last_status: str = Field(default="never_run")
    last_summary_json: str = Field(default="{}")
