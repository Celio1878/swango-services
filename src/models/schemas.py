"""Strict Pydantic v2 schemas covering B3/Crypto/US markets, personal finance control, Can-I-Buy, DARF/Crypto taxes, risk/stress analytics, Decision Alpha, and verifiable sharing."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

AssetClass = Literal["STOCK", "FII", "ETF", "BDR", "CRYPTO", "US_STOCK"]
WorkspaceRole = Literal["owner", "editor", "viewer", "reviewer"]
PrivacyMode = Literal["full_brl", "percentage_masked", "scores_only"]
VerificationStatus = Literal["pending", "verified", "flagged", "rejected"]
VerificationAction = Literal["submitted", "commented", "verified", "flagged", "rejected"]
ReviewerVerdict = Literal["APPROVE", "CAUTION", "REJECT"]
BuyVerdict = Literal[
    "STRONG_BUY_FIT",
    "CAUTIOUS_FIT",
    "HOLD_BUDGET_CONSTRAINED",
    "AVOID_RISK_MISMATCH",
]


class PricePoint(BaseModel):
    date: str
    price: float


class QuarterlyFundamental(BaseModel):
    quarter: str
    revenue: float | None = None
    net_income: float | None = None
    ebitda: float | None = None
    distributions: float | None = None


class AssetMultiples(BaseModel):
    p_l: float | None = None
    p_vp: float | None = None
    ev_ebitda: float | None = None
    dy_12m_pct: float = 0.0
    roe_pct: float | None = None
    net_margin_pct: float | None = None
    net_debt_to_ebitda: float | None = None
    yoy_revenue_growth_pct: float | None = None
    vacancy_rate_pct: float | None = None
    monthly_dividend_per_share_brl: float | None = None


class AssetRiskMetrics(BaseModel):
    annualized_volatility_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_vs_cdi: float | None = None
    beta_vs_ibov: float | None = None
    var_95_daily_pct: float | None = None
    trading_days_obs: int = 0


class SectorPercentiles(BaseModel):
    income_percentile: float = 50.0
    quality_percentile: float = 50.0
    valuation_percentile: float = 50.0
    solvency_percentile: float = 50.0
    sector_peer_count: int = 1


class PeerCorrelation(BaseModel):
    peer_ticker: str
    correlation: float


class DataProvenance(BaseModel):
    data_source: str = "market_feed"
    last_filing_version: str = ""
    price_as_of_date: str | None = None
    fundamentals_as_of_date: str | None = None
    transform_engine: str = "deterministic"
    sla_status: Literal["FRESH", "STALE", "LIVE_FALLBACK", "USER_UPLOADED"] = "LIVE_FALLBACK"


class DataPipelineHealth(BaseModel):
    pipeline_id: str = "swango_nightly_dbt"
    status: Literal["healthy", "degraded", "uninitialized"] = "uninitialized"
    tests_passed: int = 0
    tests_failed: int = 0
    freshness: dict[str, str] = Field(default_factory=dict)
    updated_at: str = ""


class B3AssetSnapshot(BaseModel):
    ticker: str
    company_name: str
    sector: str
    subsector: str = ""
    asset_class: AssetClass
    cvm_code: str | None = None
    cnpj: str | None = None
    sec_cik: str | None = None
    close_price_brl: float
    price_change_1d_pct: float = 0.0
    price_change_12m_pct: float = 0.0
    price_history_12m: list[PricePoint] = Field(default_factory=list)
    fundamentals_4q: list[QuarterlyFundamental] = Field(default_factory=list)
    multiples: AssetMultiples
    risk_metrics: AssetRiskMetrics | None = None
    sector_percentiles: SectorPercentiles | None = None
    correlations: list[PeerCorrelation] = Field(default_factory=list)
    provenance: DataProvenance | None = None
    deterministic_score: int = Field(ge=0, le=100)
    last_cvm_filing_version: str = ""
    data_source: Literal[
        "dbt_gold_cache",
        "b3_cotahist",
        "cvm_open_data",
        "crypto_public_feed",
        "sec_edgar",
        "market_feed",
        "user_uploaded",
    ] = "market_feed"


class MacroBenchmarks(BaseModel):
    selic_annual_pct: float = 0.0
    cdi_annual_pct: float = 0.0
    ipca_12m_pct: float = 0.0
    ptax_usd_brl: float = 0.0
    tesouro_ipca_2035_real_pct: float = 0.0
    ibov_12m_change_pct: float = 0.0
    source: Literal["dbt_gold_cache", "bcb_sgs_live", "unavailable"] = "unavailable"
    updated_at: str = ""


class AssetCompareRequest(BaseModel):
    tickers: list[str] = Field(default_factory=list, max_length=6)
    assets: list[B3AssetSnapshot] = Field(default_factory=list)
    macro: MacroBenchmarks | None = None

    @field_validator("tickers")
    @classmethod
    def normalize_tickers(cls, value: list[str]) -> list[str]:
        cleaned = [t.strip().upper().removesuffix(".SA") for t in value if t.strip()]
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def require_tickers_or_assets(self) -> "AssetCompareRequest":
        if not self.tickers and not self.assets:
            raise ValueError("At least one ticker or asset snapshot is required.")
        return self


class NormalizedAssetSeries(BaseModel):
    ticker: str
    asset_class: AssetClass
    normalized_100: list[PricePoint]
    total_return_12m_pct: float
    annualized_volatility_pct: float
    max_drawdown_pct: float
    radar_scores: dict[str, int]


class AssetCompareResponse(BaseModel):
    assets: list[B3AssetSnapshot]
    series: list[NormalizedAssetSeries]
    macro: MacroBenchmarks
    best_quality_ticker: str
    best_income_ticker: str
    best_valuation_ticker: str


class FinancialAccountIn(BaseModel):
    name: str
    account_type: Literal["checking", "brokerage", "emergency_reserve", "credit_card"]
    institution: str = "Manual"
    balance_brl: float
    is_liquid_reserve: bool = False
    has_revolving_debt: bool = False


class CashflowSummary(BaseModel):
    monthly_income_brl: float
    monthly_essential_expenses_brl: float
    monthly_lifestyle_expenses_brl: float
    monthly_investable_surplus_brl: float
    liquid_emergency_reserve_brl: float
    emergency_fund_target_months: float = 6.0
    has_revolving_debt: bool = False
    available_checking_cash_brl: float = 0.0
    credit_card_limit_brl: float = 0.0
    credit_card_used_brl: float = 0.0
    monthly_existing_installments_brl: float = 0.0
    finance_health_status: Literal["GREEN", "YELLOW", "RED"] = "GREEN"


class PortfolioHolding(BaseModel):
    ticker: str
    asset_class: AssetClass
    sector: str = "Outros"
    quantity: float = Field(ge=0)
    avg_cost_brl: float = Field(ge=0)
    current_price_brl: float = Field(ge=0)


PurchaseType = Literal["consumer_good", "service_contract", "vehicle_property", "b3_asset", "crypto", "us_stock"]
PaymentMethodType = Literal["cash_pix", "credit_installments"]
FinanceTrafficLight = Literal["GREEN", "YELLOW", "RED"]


class CanIBuyRequest(BaseModel):
    ticker: str = ""
    purchase_type: PurchaseType = "b3_asset"
    item_name: str = ""
    payment_method: PaymentMethodType = "cash_pix"
    installments_count: int = Field(default=1, ge=1, le=24)
    cash_discount_pct: float = Field(default=0.0, ge=0.0, le=50.0)
    credit_interest_monthly_pct: float = Field(default=0.0, ge=0.0, le=20.0)
    proposed_amount_brl: float = Field(gt=0)
    cashflow: CashflowSummary
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    target_allocation_pct: dict[str, float] = Field(
        default_factory=lambda: {"STOCK": 40.0, "FII": 30.0, "ETF": 15.0, "BDR": 15.0}
    )
    risk_profile: Literal["conservative", "moderate", "aggressive"] = "moderate"
    asset: B3AssetSnapshot | None = None
    cdi_annual_pct: float | None = Field(default=None, ge=0.0)


class ChecklistItem(BaseModel):
    key: str
    label: str
    passed: bool
    impact_points: int
    detail: str


class PaymentMathSummary(BaseModel):
    cash_net_amount_brl: float
    installments_total_brl: float
    installments_npv_cdi_brl: float
    cdi_saved_brl: float
    recommended_payment: Literal["CASH_PIX", "CREDIT_INSTALLMENTS", "DO_NOT_BUY"]
    explanation: str


class CanIBuyResponse(BaseModel):
    ticker: str
    purchase_type: PurchaseType = "b3_asset"
    item_name: str = ""
    asset_class: AssetClass
    unit_price_brl: float
    estimated_shares: float
    proposed_amount_brl: float
    affordability_score: int = Field(ge=0, le=100)
    asset_quality_score: int = Field(ge=0, le=100)
    portfolio_fit_score: int = Field(ge=0, le=100)
    total_buy_score: int = Field(ge=0, le=100)
    verdict: BuyVerdict
    verdict_headline: str
    finance_traffic_light: FinanceTrafficLight = "GREEN"
    available_cash_after_brl: float = 0.0
    available_credit_after_brl: float = 0.0
    credit_utilization_after_pct: float = 0.0
    income_commitment_after_pct: float = 0.0
    monthly_installment_brl: float = 0.0
    payment_math: PaymentMathSummary | None = None
    analysis_only_notice: str = (
        "Plataforma 100% analítica e de engenharia de dados — sem integração externa para compra ou execução de ordens."
    )
    checklist: list[ChecklistItem]
    pre_trade_allocation_pct: dict[str, float]
    post_trade_allocation_pct: dict[str, float]
    projected_annual_dividend_brl: float
    projected_monthly_dividend_brl: float
    emergency_months_after_trade: float


class TradeRecordIn(BaseModel):
    ticker: str
    asset_class: AssetClass
    side: Literal["BUY", "SELL", "DIVIDEND", "JCP"]
    trade_mode: Literal["swing", "day_trade", "income"] = "swing"
    quantity: float = Field(ge=0)
    unit_price_brl: float = Field(ge=0)
    fees_brl: float = Field(default=0.0, ge=0)
    executed_on: date
    realized_pnl_brl: float | None = None
    source_type: Literal[
        "manual",
        "b3_xlsx",
        "b3_csv",
        "nota_pdf",
        "us_broker_csv",
        "crypto_csv",
        "open_finance",
        "ofx",
        "csv",
    ] = "manual"


class DarfCalculationRequest(BaseModel):
    competence_month: str = Field(pattern=r"^\d{4}-\d{2}$")
    trades: list[TradeRecordIn]
    prior_loss_swing_brl: float = Field(default=0.0, ge=0)
    prior_loss_day_trade_brl: float = Field(default=0.0, ge=0)
    prior_loss_fii_brl: float = Field(default=0.0, ge=0)


class DarfCalculationResponse(BaseModel):
    competence_month: str
    gross_stock_swing_sales_brl: float
    swing_stock_exempt_20k: bool
    swing_stock_pnl_brl: float
    day_trade_pnl_brl: float
    fii_pnl_brl: float
    etf_bdr_pnl_brl: float
    irrf_withheld_brl: float
    tax_due_swing_brl: float
    tax_due_day_trade_brl: float
    tax_due_fii_brl: float
    total_darf_due_brl: float
    darf_code: str = "6015"
    status: Literal["exempt", "pending", "loss_carryforward"]
    remaining_loss_swing_brl: float
    remaining_loss_day_trade_brl: float
    remaining_loss_fii_brl: float
    notes: list[str]


class PreTradeTaxRequest(BaseModel):
    ticker: str
    asset_class: AssetClass
    side: Literal["BUY", "SELL"] = "SELL"
    trade_mode: Literal["swing", "day_trade"] = "swing"
    quantity: float = Field(gt=0)
    proposed_price_brl: float = Field(gt=0)
    avg_cost_brl: float = Field(default=0.0, ge=0)
    fees_brl: float = Field(default=0.0, ge=0)
    competence_month: str = Field(pattern=r"^\d{4}-\d{2}$")
    existing_month_trades: list[TradeRecordIn] = Field(default_factory=list)
    prior_loss_swing_brl: float = Field(default=0.0, ge=0)
    prior_loss_day_trade_brl: float = Field(default=0.0, ge=0)
    prior_loss_fii_brl: float = Field(default=0.0, ge=0)
    is_offshore_exchange: bool = False


class PreTradeTaxResponse(BaseModel):
    ticker: str
    asset_class: AssetClass
    side: Literal["BUY", "SELL"]
    gross_trade_value_brl: float
    estimated_pnl_brl: float
    applicable_tax_rate_pct: float
    estimated_tax_brl: float
    exemption_rule: str
    remaining_exemption_headroom_brl: float
    breaches_exemption_limit: bool
    net_breakeven_exit_price_brl: float
    notes: list[str]


class PreTradeRiskRequest(BaseModel):
    proposed_asset: B3AssetSnapshot
    proposed_amount_brl: float = Field(gt=0)
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    catalog: list[B3AssetSnapshot] = Field(default_factory=list)
    cdi_annual_pct: float = Field(default=10.5, ge=0.0)


class CorrelationAlert(BaseModel):
    existing_ticker: str
    correlation: float
    existing_weight_pct: float
    severity: Literal["LOW", "MODERATE", "HIGH"]


class PreTradeRiskResponse(BaseModel):
    ticker: str
    pre_volatility_pct: float
    post_volatility_pct: float
    pre_beta_vs_ibov: float
    post_beta_vs_ibov: float
    pre_sharpe_vs_cdi: float
    post_sharpe_vs_cdi: float
    pre_sector_hhi: float
    post_sector_hhi: float
    post_sector_weight_pct: float
    post_ticker_weight_pct: float
    correlation_alerts: list[CorrelationAlert]
    correlation_matrix: dict[str, dict[str, float]]
    risk_verdict: Literal["DIVERSIFIES", "NEUTRAL", "CONCENTRATES"]
    summary: str


class StressTestRequest(BaseModel):
    ticker: str
    asset_class: AssetClass
    proposed_amount_brl: float = Field(gt=0)
    asset_volatility_pct: float = Field(default=28.0, ge=0.0)
    cashflow: CashflowSummary
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    cdi_annual_pct: float = Field(default=10.5, ge=0.0)
    dca_months: int = Field(default=6, ge=2, le=12)


class StressScenarioResult(BaseModel):
    key: str
    label: str
    asset_shock_pct: float
    portfolio_loss_brl: float
    trade_loss_brl: float
    post_shock_net_worth_brl: float
    emergency_reserve_intact: bool


class DcaComparison(BaseModel):
    lump_sum_amount_brl: float
    dca_months: int
    monthly_tranche_brl: float
    cdi_yield_earned_while_waiting_brl: float
    peak_cash_preserved_brl: float
    recommended_mode: Literal["LUMP_SUM", "DCA_TRANCHES"]
    rationale: str


class StressTestResponse(BaseModel):
    ticker: str
    recommended_max_position_brl: float
    proposed_exceeds_risk_cap: bool
    scenarios: list[StressScenarioResult]
    dca_comparison: DcaComparison


class DecisionOutcomeRecordIn(BaseModel):
    id: str
    title: str
    ticker: str
    action_taken: Literal["TAKEN", "WAITED", "SKIPPED"]
    reference_price_brl: float = Field(gt=0)
    reference_amount_brl: float = Field(ge=0)
    decided_at: str
    aligned_with_review: bool = True
    reviewer_consensus: ReviewerVerdict | None = None


class DecisionAlphaItem(BaseModel):
    id: str
    title: str
    ticker: str
    action_taken: Literal["TAKEN", "WAITED", "SKIPPED"]
    reference_price_brl: float
    current_price_brl: float
    price_change_pct: float
    effective_alpha_pct: float
    effective_alpha_brl: float
    decision_was_good: bool
    aligned_with_review: bool
    reviewer_consensus: ReviewerVerdict | None = None
    decided_at: str


class DecisionAlphaRequest(BaseModel):
    outcomes: list[DecisionOutcomeRecordIn]
    current_prices: dict[str, float]


class DecisionAlphaResponse(BaseModel):
    items: list[DecisionAlphaItem]
    total_tracked: int
    owner_hit_rate_pct: float
    reviewer_hit_rate_pct: float | None = None
    taken_avg_return_pct: float
    skipped_avoided_loss_brl: float
    cumulative_alpha_brl: float


class VerificationEventOut(BaseModel):
    id: str
    actor_email: str
    actor_role: WorkspaceRole
    action: VerificationAction
    comment: str
    previous_hash: str
    signature_hash: str
    created_at: datetime


class VerificationRequestCreate(BaseModel):
    workspace_id: str
    target_type: Literal["workspace_month", "portfolio", "buy_simulation", "tax_darf", "analysis_report"]
    target_id: str
    title: str
    assigned_reviewer_email: str
    payload: dict


class VerificationActionIn(BaseModel):
    actor_email: str
    actor_role: WorkspaceRole
    action: VerificationAction
    comment: str = ""
    previous_hash: str = "GENESIS"
    payload_sha256: str


class SnapshotCreateRequest(BaseModel):
    workspace_id: str
    structure_type: Literal["executive_summary", "comparison_matrix", "buy_decision_dossier", "cashflow_audit"]
    privacy_mode: PrivacyMode = "percentage_masked"
    expires_in_hours: int = Field(default=72, ge=1, le=720)
    allow_reviewer_feedback: bool = True
    payload: dict


class SnapshotReviewIn(BaseModel):
    reviewer_name: str = Field(min_length=2, max_length=120)
    reviewer_email: str = ""
    verdict: ReviewerVerdict
    comment: str = Field(default="", max_length=1000)
    previous_hash: str = "GENESIS"
    payload_sha256: str


class SwanGoPackageV1(BaseModel):
    schema_version: Literal["swango.v1", "swangle.v1"] = "swango.v1"
    exported_at: str
    workspace_name: str
    privacy_mode: PrivacyMode
    payload_sha256: str
    payload: dict


class AnalyzeStreamRequest(BaseModel):
    ticker: str
    asset: B3AssetSnapshot | None = None
    macro: MacroBenchmarks | None = None
    language: Literal["pt", "en"] = "pt"
    custom_instruction: str | None = None
    workspace_id: str | None = None
    force_refresh: bool = False
    model_override: str | None = None


class CashflowEntryIn(BaseModel):
    entry_type: Literal["income", "expense"]
    category: str = "Geral"
    description: str
    amount_brl: float = Field(gt=0)
    is_essential: bool = True
    competence_month: str = Field(default_factory=lambda: date.today().strftime("%Y-%m"))
    occurred_on: str = Field(default_factory=lambda: date.today().isoformat())
    source_type: str = "manual"


class CashflowAnomaly(BaseModel):
    description: str
    category: str
    amount_brl: float
    category_avg_brl: float
    reason: str


class MonthlyRunwayProjection(BaseModel):
    month_offset: int
    month_label: str
    committed_installments_brl: float
    projected_free_cash_brl: float
    available_credit_brl: float
    traffic_light: FinanceTrafficLight


class CategorySpendSummary(BaseModel):
    category: str
    total_brl: float
    share_pct: float
    is_essential: bool


class DataEngineeringPipelineRequest(BaseModel):
    entries: list[CashflowEntryIn]
    cashflow: CashflowSummary


class DataEngineeringPipelineResponse(BaseModel):
    bronze: dict
    silver: dict
    gold: dict
