"""Personal financial control, 'Can I Buy?' feasibility, DARF/Pre-Trade tax, Quantitative Risk, Stress-Test/DCA, Decision Alpha, and file importers."""

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from src.etl.bcb_macro_ingest import fetch_bcb_macro_benchmarks
from src.etl.market_feed import fetch_live_b3_quote
from src.models.rebalance_schemas import RebalanceRequest, RebalanceResponse
from src.models.schemas import (
    CanIBuyRequest,
    CanIBuyResponse,
    DarfCalculationRequest,
    DarfCalculationResponse,
    DataEngineeringPipelineRequest,
    DataEngineeringPipelineResponse,
    DecisionAlphaRequest,
    DecisionAlphaResponse,
    PreTradeRiskRequest,
    PreTradeRiskResponse,
    PreTradeTaxRequest,
    PreTradeTaxResponse,
    StressTestRequest,
    StressTestResponse,
)
from src.services.can_i_buy_engine import evaluate_can_i_buy
from src.services.darf_calculator import calculate_monthly_darf, simulate_pre_trade_tax
from src.services.decision_alpha import compute_decision_alpha
from src.services.importers import (
    extract_sinacor_pdf_trades,
    parse_b3_investor_movements_csv,
    parse_b3_investor_xlsx,
    parse_bank_ofx_or_csv,
    parse_us_brokerage_csv,
    run_data_engineering_pipeline,
)
from src.services.rebalance import compute_portfolio_rebalance
from src.services.risk_analytics import evaluate_pre_trade_risk
from src.services.stress_test import evaluate_stress_and_dca

router = APIRouter(prefix="/v1/finances", tags=["finances"])


@router.post("/can-i-buy", response_model=CanIBuyResponse)
async def can_i_buy(req: CanIBuyRequest):
    asset = req.asset
    if req.purchase_type in {"b3_asset", "crypto", "us_stock"} and asset is None and req.ticker.strip():
        asset = await fetch_live_b3_quote(req.ticker)
    if req.cdi_annual_pct is None:
        try:
            macro = await fetch_bcb_macro_benchmarks()
            if macro.cdi_annual_pct > 0:
                req = req.model_copy(update={"cdi_annual_pct": macro.cdi_annual_pct})
        except Exception:  # noqa: BLE001
            pass
    try:
        return evaluate_can_i_buy(req, asset_override=asset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/darf", response_model=DarfCalculationResponse)
async def compute_darf(req: DarfCalculationRequest):
    return calculate_monthly_darf(req)


@router.post("/pre-trade-risk", response_model=PreTradeRiskResponse)
async def pre_trade_risk(req: PreTradeRiskRequest):
    return evaluate_pre_trade_risk(req)


@router.post("/pre-trade-tax", response_model=PreTradeTaxResponse)
async def pre_trade_tax(req: PreTradeTaxRequest):
    return simulate_pre_trade_tax(req)


@router.post("/stress-test", response_model=StressTestResponse)
async def stress_test(req: StressTestRequest):
    return evaluate_stress_and_dca(req)


@router.post("/decision-alpha", response_model=DecisionAlphaResponse)
async def decision_alpha(req: DecisionAlphaRequest):
    return compute_decision_alpha(req)


@router.post("/import/b3")
async def import_b3_file(file: UploadFile = File(...)):
    raw = await file.read()
    filename = (file.filename or "").lower()
    if filename.endswith(".xlsx"):
        trades = parse_b3_investor_xlsx(raw)
    else:
        trades = parse_b3_investor_movements_csv(raw.decode("utf-8", errors="replace"))
    return {"count": len(trades), "trades": [t.model_dump(mode="json") for t in trades]}


@router.post("/import/us-broker")
async def import_us_broker_csv(
    file: UploadFile = File(...),
    ptax_usd_brl: float = Query(default=5.5, gt=0.0),
):
    raw = await file.read()
    trades = parse_us_brokerage_csv(raw.decode("utf-8", errors="replace"), ptax_usd_brl=ptax_usd_brl)
    return {"count": len(trades), "trades": [t.model_dump(mode="json") for t in trades]}


@router.post("/import/statement")
async def import_bank_statement(file: UploadFile = File(...)):
    raw = await file.read()
    entries = parse_bank_ofx_or_csv(raw.decode("utf-8", errors="replace"))
    return {"count": len(entries), "entries": entries}


@router.post("/import/nota-pdf")
async def import_sinacor_pdf(file: UploadFile = File(...)):
    raw = await file.read()
    trades = await extract_sinacor_pdf_trades(raw)
    return {"count": len(trades), "trades": [t.model_dump(mode="json") for t in trades]}


@router.post("/rebalance", response_model=RebalanceResponse)
async def rebalance_portfolio(req: RebalanceRequest) -> RebalanceResponse:
    return compute_portfolio_rebalance(req)


@router.post("/pipeline-audit", response_model=DataEngineeringPipelineResponse)
async def audit_data_engineering_pipeline(req: DataEngineeringPipelineRequest):
    return run_data_engineering_pipeline(req)
