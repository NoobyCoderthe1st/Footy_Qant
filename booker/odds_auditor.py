import time
from dataclasses import dataclass

from booker.client import (
    extract_1x2_full_odds,
    extract_opposite_odds,
    extract_selection_with_odds,
    fetch_event_markets,
    resolve_event_id,
)
from engine.rules import evaluate_selection
from models.domain import EvaluationReport, Selection


@dataclass
class AuditedLeg:
    report: EvaluationReport
    order_payload: dict | None = None
    lookup_error: str | None = None


def run_hostile_audit(
    selections: list[Selection], delay: float = 0.5
) -> tuple[list[AuditedLeg], list[AuditedLeg]]:
    """
    Fetches live Football.com odds for each Selection, populates full MarketContext
    (including draw_odds and 2-way opposite_odds for exact Power/Shin de-vigging),
    and runs all match-level Veteran Rules.
    Returns (approved_legs, rejected_legs).
    """
    approved: list[AuditedLeg] = []
    rejected: list[AuditedLeg] = []

    for i, sel in enumerate(selections):
        home = sel.fixture.home.name
        away = sel.fixture.away.name

        try:
            event_id = resolve_event_id(home, away)
            markets = fetch_event_markets(event_id)

            try:
                order_payload, live_odds = extract_selection_with_odds(
                    event_id=event_id,
                    markets=markets,
                    market_name=sel.market,
                    outcome_desc=sel.outcome,
                    specifier=sel.specifier,
                )
            except (ValueError, RuntimeError):
                if sel.market != "1X2 - 2UP":
                    raise
                order_payload, live_odds = extract_selection_with_odds(
                    event_id=event_id,
                    markets=markets,
                    market_name="1X2",
                    outcome_desc=sel.outcome,
                    specifier=sel.specifier,
                )
                sel = sel.model_copy(update={"market": "1X2"})

            home_win, draw_odds, away_win = extract_1x2_full_odds(markets)
            opposite_odds = extract_opposite_odds(markets, order_payload)

            # Attach full live odds context for Rules 1/12 and exact Power/Shin de-vigging
            sel.market_ctx.current_odds = live_odds
            sel.market_ctx.home_win_odds = home_win
            sel.market_ctx.draw_odds = draw_odds
            sel.market_ctx.away_win_odds = away_win
            sel.market_ctx.opposite_odds = opposite_odds

            report = evaluate_selection(sel)
            leg = AuditedLeg(report=report, order_payload=order_payload)

            if report.is_approved:
                approved.append(leg)
            else:
                rejected.append(leg)

        except (ValueError, RuntimeError) as exc:
            # Failed to resolve event or market on Football.com
            report = evaluate_selection(sel)
            rejected.append(AuditedLeg(report=report, lookup_error=str(exc)))

        if delay and i < len(selections) - 1:
            time.sleep(delay)

    return approved, rejected