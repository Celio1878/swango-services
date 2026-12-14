"""Decision Alpha & Post-Mortem Outcome Analytics (Owner vs. Reviewer Hit Rate & Counterfactual Alpha)."""

from __future__ import annotations

from src.models.schemas import (
    DecisionAlphaItem,
    DecisionAlphaRequest,
    DecisionAlphaResponse,
)


def compute_decision_alpha(req: DecisionAlphaRequest) -> DecisionAlphaResponse:
    """Evaluate TAKEN, WAITED, and SKIPPED decisions against current live/dbt market prices."""
    price_map = {k.strip().upper(): v for k, v in req.current_prices.items() if v > 0}
    items: list[DecisionAlphaItem] = []

    owner_hits = 0
    reviewer_evaluated = 0
    reviewer_hits = 0
    taken_returns: list[float] = []
    skipped_avoided_loss_brl = 0.0
    cumulative_alpha_brl = 0.0

    for rec in req.outcomes:
        ticker = rec.ticker.strip().upper()
        cur_price = price_map.get(ticker, rec.reference_price_brl)
        pct_change = round(((cur_price - rec.reference_price_brl) / rec.reference_price_brl) * 100.0, 2)
        raw_brl_delta = round(rec.reference_amount_brl * (pct_change / 100.0), 2)

        if rec.action_taken == "TAKEN":
            effective_pct = pct_change
            effective_brl = raw_brl_delta
            good = pct_change >= 0.0
            taken_returns.append(pct_change)
        else:
            # Counterfactual alpha: skipping/waiting on a drop saved money (+alpha); skipping a rally was opportunity cost (-alpha)
            effective_pct = round(-pct_change, 2)
            effective_brl = round(-raw_brl_delta, 2)
            good = pct_change <= 0.0
            if pct_change < 0.0:
                skipped_avoided_loss_brl += abs(raw_brl_delta)

        if good:
            owner_hits += 1
        cumulative_alpha_brl += effective_brl

        if rec.reviewer_consensus is not None:
            reviewer_evaluated += 1
            reviewer_right = (
                (rec.reviewer_consensus == "APPROVE" and pct_change >= 0.0)
                or (rec.reviewer_consensus in {"CAUTION", "REJECT"} and pct_change <= 0.0)
            )
            if reviewer_right:
                reviewer_hits += 1

        items.append(
            DecisionAlphaItem(
                id=rec.id,
                title=rec.title,
                ticker=ticker,
                action_taken=rec.action_taken,
                reference_price_brl=round(rec.reference_price_brl, 4),
                current_price_brl=round(cur_price, 4),
                price_change_pct=pct_change,
                effective_alpha_pct=effective_pct,
                effective_alpha_brl=effective_brl,
                decision_was_good=good,
                aligned_with_review=rec.aligned_with_review,
                reviewer_consensus=rec.reviewer_consensus,
                decided_at=rec.decided_at,
            )
        )

    total = len(items)
    owner_hit_rate = round((owner_hits / total) * 100.0, 1) if total > 0 else 0.0
    reviewer_hit_rate = round((reviewer_hits / reviewer_evaluated) * 100.0, 1) if reviewer_evaluated > 0 else None
    taken_avg = round(sum(taken_returns) / len(taken_returns), 2) if taken_returns else 0.0

    return DecisionAlphaResponse(
        items=items,
        total_tracked=total,
        owner_hit_rate_pct=owner_hit_rate,
        reviewer_hit_rate_pct=reviewer_hit_rate,
        taken_avg_return_pct=taken_avg,
        skipped_avoided_loss_brl=round(skipped_avoided_loss_brl, 2),
        cumulative_alpha_brl=round(cumulative_alpha_brl, 2),
    )
