"""Tests for Decision Alpha & Post-Mortem Outcome Analytics and US Brokerage CSV Importer."""

from src.models.schemas import DecisionAlphaRequest, DecisionOutcomeRecordIn
from src.services.decision_alpha import compute_decision_alpha
from src.services.importers import parse_us_brokerage_csv


def test_decision_alpha_scores_owner_and_reviewer_counterfactuals():
    req = DecisionAlphaRequest(
        outcomes=[
            DecisionOutcomeRecordIn(
                id="d1",
                title="Buy WEGE3",
                ticker="WEGE3",
                action_taken="TAKEN",
                reference_price_brl=50.0,
                reference_amount_brl=5000.0,
                decided_at="2026-09-01T12:00:00Z",
                aligned_with_review=True,
                reviewer_consensus="APPROVE",
            ),
            DecisionOutcomeRecordIn(
                id="d2",
                title="Skip volatile stock",
                ticker="MGLU3",
                action_taken="SKIPPED",
                reference_price_brl=10.0,
                reference_amount_brl=2000.0,
                decided_at="2026-09-10T12:00:00Z",
                aligned_with_review=True,
                reviewer_consensus="REJECT",
            ),
        ],
        current_prices={"WEGE3": 60.0, "MGLU3": 8.0},
    )
    res = compute_decision_alpha(req)
    assert res.total_tracked == 2
    assert res.owner_hit_rate_pct == 100.0
    assert res.reviewer_hit_rate_pct == 100.0
    assert res.taken_avg_return_pct == 20.0
    assert res.skipped_avoided_loss_brl == 400.0
    assert res.cumulative_alpha_brl == 1400.0


def test_parse_us_brokerage_csv_avenue_nomad_ibkr():
    csv_sample = "\n".join(
        [
            "Date,Symbol,Action,Quantity,Price,Commission,Currency",
            "2026-10-15,AAPL,BUY,5,220.00,1.00,USD",
            "2026-10-20,NVDA,SELL,2,140.00,0.50,USD",
            "2026-10-25,MSFT,DIVIDEND,10,0.75,0.00,USD",
        ]
    )
    trades = parse_us_brokerage_csv(csv_sample, ptax_usd_brl=5.5)
    assert len(trades) == 3
    assert trades[0].ticker == "AAPL"
    assert trades[0].asset_class == "US_STOCK"
    assert trades[0].source_type == "us_broker_csv"
    assert trades[0].unit_price_brl == 1210.0  # 220 * 5.5
    assert trades[1].side == "SELL"
    assert trades[2].side == "DIVIDEND"
