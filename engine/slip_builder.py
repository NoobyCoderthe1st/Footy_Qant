import json
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from booker.client import (
    create_booking_code,
    extract_1x2_full_odds,
    extract_opposite_odds,
    extract_selection_with_odds,
    fetch_event_markets,
    resolve_event_id,
)
from booker.odds_auditor import AuditedLeg
from data.storage import (
    append_slip,
    build_match_key,
    record_closing_line,
    record_pick_snapshot,
    update_slip_by_id,
)
from engine.quant_model import analyze_match_flow, evaluate_uncertainty_adjusted_blend
from engine.rules import validate_slip_portfolio
from models.domain import MarketContext, Pick, RuleResult, Selection, Slip
from utils.calibration import market_fair_prob_from_context
from utils.team_registry import canonical_pair_key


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


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _build_snapshot_payload(
    leg: AuditedLeg,
    snapshot_kind: str,
    slip_id: Optional[str] = None,
    snap_override: Optional[dict[str, Any]] = None,
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    sel = leg.report.selection
    fx = sel.fixture
    ko_iso = fx.kickoff.isoformat()
    leg_odds = sel.odds if sel.odds is not None else sel.market_ctx.current_odds
    flow = analyze_match_flow(fx)
    blend = evaluate_uncertainty_adjusted_blend(flow, sel, leg_odds=leg_odds)

    p_model = float(blend["p_model"])
    raw_fair = blend["p_mkt_fair"]
    p_mkt_fair = float(raw_fair) if isinstance(raw_fair, (int, float)) else None
    mkt_method = str(blend["mkt_method"])

    if snap_override:
        if p_mkt_fair is None and snap_override.get("market_fair_prob") is not None:
            p_mkt_fair = float(snap_override["market_fair_prob"])

    event_id = (
        str(leg.order_payload.get("eventId"))
        if isinstance(leg.order_payload, dict) and leg.order_payload.get("eventId")
        else None
    )

    context_blob: dict[str, Any] = {
        "context": fx.context.model_dump(),
        "home_rates": {
            "rank": fx.home.rank,
            "last_5": fx.home.last_5,
            "home_attack_rate": fx.home.home_attack_rate,
            "home_concede_rate": fx.home.home_concede_rate,
            "xg_last_5": fx.home.xg_last_5,
            "rest_days": fx.home.rest_days,
            "absences_count": len(fx.home.absences),
        },
        "away_rates": {
            "rank": fx.away.rank,
            "last_5": fx.away.last_5,
            "away_attack_rate": fx.away.away_attack_rate,
            "away_concede_rate": fx.away.away_concede_rate,
            "xg_last_5": fx.away.xg_last_5,
            "rest_days": fx.away.rest_days,
            "absences_count": len(fx.away.absences),
        },
        "league_size": fx.league_size,
        "lookup_error": leg.lookup_error,
        "approved": bool(leg.report.is_approved) if leg.lookup_error is None else False,
    }

    return {
        "slip_id": slip_id,
        "snapshot_at": (
            (now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc))
            if now_utc is not None
            else datetime.now(timezone.utc)
        ).isoformat(),
        "snapshot_kind": snapshot_kind.upper(),
        "fixture_id": fx.fixture_id,
        "event_id": event_id,
        "match_key": build_match_key(fx.home.name, fx.away.name, ko_iso),
        "kickoff": ko_iso,
        "league": fx.league,
        "home": fx.home.name,
        "away": fx.away.name,
        "market": sel.market,
        "outcome": sel.outcome,
        "specifier": sel.specifier,
        "odds": _to_float(leg_odds),
        "opposite_odds": _to_float(sel.market_ctx.opposite_odds),
        "home_win_odds": _to_float(sel.market_ctx.home_win_odds),
        "draw_odds": _to_float(sel.market_ctx.draw_odds),
        "away_win_odds": _to_float(sel.market_ctx.away_win_odds),
        "model_prob": round(p_model, 4),
        "market_fair_prob": round(p_mkt_fair, 4) if p_mkt_fair is not None else None,
        "mkt_method": mkt_method,
        "blended_prob": blend["blended_prob"],
        "blended_ev": blend["blended_ev"],
        "gap": blend["gap"],
        "disagreement_flag": bool(blend["alarm"]),
        "uncertainty_score": flow.uncertainty_score,
        "lineup_home": fx.home.lineup_status,
        "lineup_away": fx.away.lineup_status,
        "rotation_risk_home": fx.context.home.rotation_risk,
        "rotation_risk_away": fx.context.away.rotation_risk,
        "stakes_home": fx.context.home.stakes,
        "stakes_away": fx.context.away.stakes,
        "mutual_draw_benefit": bool(fx.context.mutual_draw_benefit),
        "lambda_home": flow.lambda_home,
        "lambda_away": flow.lambda_away,
        "script": flow.script,
        "rules_json": [r.rule_id for r in leg.report.results if r.passed],
        "context_json": context_blob,
    }


def record_audited_snapshots(
    approved: list[AuditedLeg],
    rejected: list[AuditedLeg],
    snapshot_kind: str = "SCREENED",
    closing_window_mins: int = 90,
    db_path: Optional[Path] = None,
    now_utc: Optional[datetime] = None,
) -> int:
    """
    Persists immutable pre-kickoff snapshots for every audited leg (including vetoed legs
    with live odds) to prevent selection bias in later calibration and backtesting.
    Also upserts closing_lines only when kickoff is within [-5m, +closing_window_mins].
    """
    ref_now = (
        (now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc))
        if now_utc is not None
        else datetime.now(timezone.utc)
    )
    count = 0
    for leg in list(approved) + list(rejected):
        snap = _build_snapshot_payload(leg, snapshot_kind=snapshot_kind, now_utc=ref_now)
        record_pick_snapshot(snap, db_path=db_path)
        count += 1

        if snap["odds"] is not None and snap["market_fair_prob"] is not None:
            ko = leg.report.selection.fixture.kickoff
            ko_utc = ko.astimezone(timezone.utc) if ko.tzinfo else ko.replace(tzinfo=timezone.utc)
            mins_to_ko = (ko_utc - ref_now).total_seconds() / 60.0
            if -5.0 <= mins_to_ko <= float(closing_window_mins):
                record_closing_line(
                    home=snap["home"],
                    away=snap["away"],
                    market=snap["market"],
                    outcome=snap["outcome"],
                    closing_odds=snap["odds"],
                    closing_fair_prob=snap["market_fair_prob"],
                    kickoff=snap["kickoff"],
                    specifier=snap["specifier"],
                    event_id=snap["event_id"],
                    mkt_method=snap["mkt_method"],
                    home_win_odds=snap["home_win_odds"],
                    draw_odds=snap["draw_odds"],
                    away_win_odds=snap["away_win_odds"],
                    opposite_odds=snap["opposite_odds"],
                    captured_at=snap["snapshot_at"],
                    source="football_com_live",
                    db_path=db_path,
                )
    return count


def book_audited_legs(
    legs: list[AuditedLeg],
    save_history: bool = True,
    calibration_snapshots: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Generates a live Football.com booking code and logs the slip + immutable BOOKED snapshots."""
    bookable_legs = [leg for leg in legs if leg.order_payload]
    if not bookable_legs:
        raise ValueError("No valid Football.com order payloads to book.")

    payloads = [leg.order_payload for leg in bookable_legs if leg.order_payload]
    code = create_booking_code(payloads)

    if save_history:
        slip_id = f"slip_{uuid4().hex[:8]}"
        created_at = datetime.now(timezone.utc).isoformat()
        picks: list[Pick] = []
        snapshots_to_write: list[dict[str, Any]] = []

        for leg in bookable_legs:
            sel = leg.report.selection
            fx = sel.fixture
            override = (
                calibration_snapshots.get(canonical_pair_key(fx.home.name, fx.away.name))
                if calibration_snapshots
                else None
            )
            snap = _build_snapshot_payload(
                leg, snapshot_kind="BOOKED", slip_id=slip_id, snap_override=override
            )
            snapshots_to_write.append(snap)

            opening_odds = (
                _to_float(sel.market_ctx.opening_odds)
                or (float(override["opening_odds"]) if override and override.get("opening_odds") else None)
                or snap["odds"]
            )
            picks.append(
                Pick(
                    home=fx.home.name,
                    away=fx.away.name,
                    market=sel.market,
                    outcome=sel.outcome,
                    specifier=sel.specifier,
                    est_odds=float(snap["odds"] or 1.20),
                    reasoning=sel.rationale,
                    league=fx.league,
                    kickoff=fx.kickoff.isoformat(),
                    rules_checked=[r.rule_id for r in leg.report.results if r.passed],
                    event_id=snap["event_id"],
                    model_prob=snap["model_prob"],
                    market_fair_prob=snap["market_fair_prob"],
                    opening_odds=opening_odds,
                    disagreement_flag=bool(snap["disagreement_flag"]),
                )
            )

        slip = Slip(
            id=slip_id,
            created_at=created_at,
            picks=picks,
            booking_code=code,
        )
        if db_path is not None:
            append_slip(slip, filepath=db_path)
        else:
            append_slip(slip)

        for snap in snapshots_to_write:
            record_pick_snapshot(snap, db_path=db_path)

    return code


def refresh_closing_lines_for_slips(
    slips: list[Slip],
    max_mins_after_ko: float = 2.0,
    delay: float = 0.4,
    db_path: Optional[Path] = None,
) -> tuple[int, list[str]]:
    """
    Captures live pre-kickoff odds & exact Power fair probs for unsettled pending picks
    in saved slips, saving to closing_lines, pick_snapshots (CLOSING), and Pick records.
    """
    now_utc = datetime.now(timezone.utc)
    updated_count = 0
    errors: list[str] = []

    for slip in slips:
        audit_by_pair = {
            canonical_pair_key(a.home, a.away): a for a in slip.audits
        }
        updated_picks = list(slip.picks)
        updated_audits = list(slip.audits)
        slip_dirty = False

        for idx, pick in enumerate(slip.picks):
            pair = canonical_pair_key(pick.home, pick.away)
            audit = audit_by_pair.get(pair)
            if audit is not None and audit.status != "PENDING":
                continue

            if pick.kickoff:
                try:
                    ko_dt = datetime.fromisoformat(pick.kickoff.replace("Z", "+00:00"))
                    ko_utc = ko_dt.astimezone(timezone.utc) if ko_dt.tzinfo else ko_dt.replace(tzinfo=timezone.utc)
                    if (now_utc - ko_utc).total_seconds() > max_mins_after_ko * 60.0:
                        continue
                except ValueError:
                    pass

            try:
                event_id = pick.event_id or resolve_event_id(pick.home, pick.away)
                markets = fetch_event_markets(event_id)
                try:
                    order_payload, live_odds = extract_selection_with_odds(
                        event_id=event_id,
                        markets=markets,
                        market_name=pick.market,
                        outcome_desc=pick.outcome,
                        specifier=pick.specifier,
                    )
                    mkt_used = pick.market
                except (ValueError, RuntimeError):
                    if pick.market != "1X2 - 2UP":
                        raise
                    order_payload, live_odds = extract_selection_with_odds(
                        event_id=event_id,
                        markets=markets,
                        market_name="1X2",
                        outcome_desc=pick.outcome,
                        specifier=pick.specifier,
                    )
                    mkt_used = "1X2"

                home_win, draw_odds, away_win = extract_1x2_full_odds(markets)
                opposite_odds = extract_opposite_odds(markets, order_payload)
                mctx = MarketContext(
                    current_odds=live_odds,
                    home_win_odds=home_win,
                    draw_odds=draw_odds,
                    away_win_odds=away_win,
                    opposite_odds=opposite_odds,
                )
                fair_prob, mkt_method = market_fair_prob_from_context(
                    mctx, mkt_used, pick.outcome, fallback_odds=live_odds
                )
                c_odds_f = float(live_odds) if live_odds is not None else None
                c_fair_f = round(fair_prob, 4) if fair_prob is not None else None
                cap_iso = datetime.now(timezone.utc).isoformat()

                saved = record_closing_line(
                    home=pick.home,
                    away=pick.away,
                    market=pick.market,
                    outcome=pick.outcome,
                    closing_odds=c_odds_f,
                    closing_fair_prob=c_fair_f,
                    kickoff=pick.kickoff,
                    specifier=pick.specifier,
                    event_id=event_id,
                    mkt_method=mkt_method,
                    home_win_odds=_to_float(home_win),
                    draw_odds=_to_float(draw_odds),
                    away_win_odds=_to_float(away_win),
                    opposite_odds=_to_float(opposite_odds),
                    captured_at=cap_iso,
                    source="football_com_live",
                    db_path=db_path,
                )
                if saved:
                    record_pick_snapshot(
                        {
                            "slip_id": slip.id,
                            "snapshot_at": cap_iso,
                            "snapshot_kind": "CLOSING",
                            "event_id": event_id,
                            "kickoff": pick.kickoff,
                            "league": pick.league,
                            "home": pick.home,
                            "away": pick.away,
                            "market": pick.market,
                            "outcome": pick.outcome,
                            "specifier": pick.specifier,
                            "odds": c_odds_f,
                            "opposite_odds": _to_float(opposite_odds),
                            "home_win_odds": _to_float(home_win),
                            "draw_odds": _to_float(draw_odds),
                            "away_win_odds": _to_float(away_win),
                            "model_prob": pick.model_prob,
                            "market_fair_prob": c_fair_f,
                            "mkt_method": mkt_method,
                        },
                        db_path=db_path,
                    )
                    updated_picks[idx] = pick.model_copy(
                        update={
                            "event_id": event_id,
                            "closing_odds": c_odds_f,
                            "closing_fair_prob": c_fair_f,
                        }
                    )
                    for a_idx, a in enumerate(updated_audits):
                        if canonical_pair_key(a.home, a.away) == pair and a.status == "PENDING":
                            updated_audits[a_idx] = a.model_copy(
                                update={
                                    "closing_odds": c_odds_f,
                                    "closing_fair_prob": c_fair_f,
                                }
                            )
                    slip_dirty = True
                    updated_count += 1
            except Exception as exc:
                errors.append(f"{pick.home} vs {pick.away}: {exc}")

            if delay:
                time.sleep(delay)

        if slip_dirty:
            new_slip = slip.model_copy(
                update={"picks": updated_picks, "audits": updated_audits}
            )
            if db_path is not None:
                update_slip_by_id(slip.id, new_slip, filepath=db_path)
            else:
                update_slip_by_id(slip.id, new_slip)

    return updated_count, errors