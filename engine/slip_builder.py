import json
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from uuid import uuid4

from booker.client import create_booking_code
from booker.odds_auditor import AuditedLeg
from data.storage import append_slip
from engine.rules import validate_slip_portfolio
from models.domain import Pick, RuleResult, Selection, Slip

def calculate_total_odds(selections: list[Selection]) -> Decimal:
    total = Decimal("1.00")
    for sel in selections:
        if sel.odds:
            total *= sel.odds
    return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def build_target_slip(
    approved_legs: list[AuditedLeg], target_odds: Decimal
) -> tuple[list[AuditedLeg], Decimal, list[RuleResult]]:
    """
    Greedily selects approved legs until target_odds is reached, prioritizing
    Double Chance / Over 1.5 anchors first so 1X2 - 2UP stays under the 20% cap.
    """
    # Put Double Chance & Over/Under before 1X2 - 2UP to naturally protect Rule 21
    ordered = sorted(
        approved_legs,
        key=lambda leg: (
            1 if leg.report.selection.market == "1X2 - 2UP" else 0,
            leg.report.selection.odds or Decimal("9.99"),
        ),
    )

    chosen: list[AuditedLeg] = []
    running_odds = Decimal("1.00")

    for leg in ordered:
        sel = leg.report.selection
        if not sel.odds:
            continue

        # Preview portfolio rules before adding a straight win
        trial_sels = [c.report.selection for c in chosen] + [sel]
        portfolio_checks = validate_slip_portfolio(trial_sels)
        if not all(r.passed for r in portfolio_checks):
            continue

        chosen.append(leg)
        running_odds *= sel.odds

        if running_odds >= target_odds:
            break

    final_sels = [c.report.selection for c in chosen]
    final_odds = calculate_total_odds(final_sels)
    final_checks = validate_slip_portfolio(final_sels)
    return chosen, final_odds, final_checks


def export_picks_json(legs: list[AuditedLeg], filepath: str | Path = "picks.json") -> Path:
    path = Path(filepath)
    payload = [leg.report.selection.to_booker_dict() for leg in legs]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def book_audited_legs(legs: list[AuditedLeg], save_history: bool = True) -> str:
    """Generates a live Football.com booking code and logs the slip to storage."""
    payloads = [leg.order_payload for leg in legs if leg.order_payload]
    if not payloads:
        raise ValueError("No valid Football.com order payloads to book.")

    code = create_booking_code(payloads)

    if save_history:
        picks = [
            Pick(
                home=leg.report.selection.fixture.home.name,
                away=leg.report.selection.fixture.away.name,
                market=leg.report.selection.market,
                outcome=leg.report.selection.outcome,
                specifier=leg.report.selection.specifier,
                est_odds=float(leg.report.selection.odds or 1.20),
                reasoning=leg.report.selection.rationale,
                league=leg.report.selection.fixture.league,
                kickoff=leg.report.selection.fixture.kickoff.isoformat(),
                rules_checked=[r.rule_id for r in leg.report.results if r.passed],
            )
            for leg in legs
        ]
        slip = Slip(
            id=f"slip_{uuid4().hex[:8]}",
            created_at=datetime.now(timezone.utc).isoformat(),
            picks=picks,
            booking_code=code,
        )
        append_slip(slip)

    return code