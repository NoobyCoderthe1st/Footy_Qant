import json
import os
import pandas as pd
import streamlit as st
import re
import sqlite3

from data.forebet_client import parse_forebet_h2h
from data.storage import load_tactical_checks
from engine.quant_model import build_analyst_brief
from data.forebet_client import parse_forebet_rich_html
from engine.quant_model import evaluate_rich_forebet_signals
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal, Optional, cast
from engine.rollover_screener import (
    build_combined_rollover_slate,
    build_rollover_slate,
    select_best_rollover_slip,
)
from booker.client import create_booking_code, fetch_booking_code, fetch_match_quotes
from engine.slip_auditor import (
    AuditedLeg as SlipAuditedLeg,
    run_gemini_slip_audit,
    trim_slip_to_target_odds,
)
from dotenv import load_dotenv
from engine.pipeline import enrich_fixture, is_duplicate_fixture
from engine.weekend_scanner import scan_weekend_slate
from data.fotmob_xg_client import FotMobXGClient
from engine.match_analyzer import analyze_any_match, parse_match_query
from engine.mega_slip_builder import build_mega_slip
from engine.backtester import graded_rows_to_csv, run_walk_forward_backtest
from booker.odds_auditor import AuditedLeg, run_hostile_audit
from booker.sportradar_client import SportradarGismoClient, resolve_event_id
from data.availability_client import FotMobAvailabilityClient
from data.context_client import MatchContextClient, format_context_badge
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.fotmob_lineup_client import FotMobLineupClient
from data.storage import (
    export_db_snapshot_json,
    get_storage_stats,
    list_pick_snapshots,
    load_slips,
    record_closing_line,
    record_settlement,
    update_slip_by_id,
)
from engine.ai_scout import AIScout
from engine.quant_model import (
    analyze_match_flow,
    build_5x_verdict_slip,
    evaluate_uncertainty_adjusted_blend,
    propose_frontier_selection,
)
from engine.slip_builder import (
    book_audited_legs,
    export_picks_json,
    record_audited_snapshots,
    refresh_closing_lines_for_slips,
)
from models.domain import (
    AbsenceStatus,
    Fixture,
    LegAudit,
    PlayerAbsence,
    PlayerPosition,
    Selection,
    TeamMetrics,
)
from utils.team_registry import canonical_pair_key, team_similarity
from engine.post_mortem import (
    compute_post_mortem_stats,
    score_slip,
    settle_pending_snapshots,
)
from data.forebet_client import parse_forebet_match_html
from engine.quant_model import classify_low_block_profile, evaluate_tactical_matchup

@st.cache_data(ttl=300, max_entries=500, show_spinner=False)
def _cached_fetch_match_quotes(home: str, away: str) -> list[Any]:
    """Caches live Football.com quotes for 5 minutes to avoid re-fetching on repeat clicks."""
    return fetch_match_quotes(home, away)

@st.cache_data(ttl=900, show_spinner=False)
def _load_daily_fixture_labels(date_str: str) -> list[str]:
    """Fetches and deduplicates fixture labels for live typeahead search."""
    labels: list[str] = []
    seen_pairs: list[tuple[str, str]] = []

    # 1. football-data.org (preferred naming)
    try:
        fetcher = FootballDataFetcher()
        for raw in fetcher.fetch_raw_fixtures(date_str):
            h = (raw.get("homeTeam") or {}).get("shortName") or (raw.get("homeTeam") or {}).get("name") or ""
            a = (raw.get("awayTeam") or {}).get("shortName") or (raw.get("awayTeam") or {}).get("name") or ""
            comp = (raw.get("competition") or {}).get("name") or "Major League"
            if h and a and not is_duplicate_fixture(h, a, seen_pairs):
                seen_pairs.append((h, a))
                labels.append(f"{h} vs {a} — {comp}")
    except Exception:
        pass

    # 2. ESPN Soccer API
    try:
        for fx in ESPNFixtureClient().fetch_daily_fixtures(date_str, max_fixtures=120):
            if not is_duplicate_fixture(fx.home.name, fx.away.name, seen_pairs):
                seen_pairs.append((fx.home.name, fx.away.name))
                labels.append(f"{fx.home.name} vs {fx.away.name} — {fx.league}")
    except Exception:
        pass

    return sorted(labels)



load_dotenv(override=False)

st.set_page_config(page_title="Footy Quant & Booker", layout="wide")
st.title("Footy Quant Engine — 24-Rule Auditor & Booker")

for key, default in {
    "approved_legs": [],
    "rejected_legs": [],
    "last_booking_code": None,
    "availability_logs": {},
    "calibration_snapshots": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _format_availability_badge(f: Fixture) -> str:
    h_out = [f"{p.name} ({p.status[:3]})" for p in f.home.absences]
    a_out = [f"{p.name} ({p.status[:3]})" for p in f.away.absences]
    if h_out or a_out:
        return f"H: {', '.join(h_out) or '—'} | A: {', '.join(a_out) or '—'}"
    if (
        f.home.missing_key_spine
        or f.away.missing_key_spine
        or f.home.attacking_injuries
        or f.away.attacking_injuries
    ):
        return (
            f"Flags (H att:{f.home.attacking_injuries}/spine:{int(f.home.missing_key_spine)}, "
            f"A att:{f.away.attacking_injuries}/spine:{int(f.away.missing_key_spine)})"
        )
    return "None detected"


def _build_manual_selection(
    item: dict,
    idx: int,
    now_utc: datetime,
    fetcher: Optional[FootballDataFetcher],
    raw_v4_matches: list[dict],
    sr_client: Optional[SportradarGismoClient],
    date_str: str,
    avail_client: Optional[FotMobAvailabilityClient] = None,
    scout: Optional[AIScout] = None,
    avail_logs: Optional[dict[str, dict[str, str]]] = None,
    espn_fixtures_pool: Optional[list[Fixture]] = None,
    context_client: Optional[MatchContextClient] = None,
) -> Optional[Selection]:
    """Enriches via football-data.org, Sportradar Gismo, or ESPN pool; returns None if unlisted."""
    _ = (idx, now_utc)
    home_name = item["home"]
    away_name = item["away"]
    fixture: Optional[Fixture] = None

    # 1. Try football-data.org (12 major leagues)
    if fetcher is not None and raw_v4_matches:
        for raw in raw_v4_matches:
            h_obj = raw.get("homeTeam", {})
            a_obj = raw.get("awayTeam", {})
            h_cands = [n for n in (h_obj.get("shortName"), h_obj.get("name")) if n]
            a_cands = [n for n in (a_obj.get("shortName"), a_obj.get("name")) if n]
            if not h_cands or not a_cands:
                continue
            h_sim = max(team_similarity(home_name, c) for c in h_cands)
            a_sim = max(team_similarity(away_name, c) for c in a_cands)
            if h_sim >= 0.55 and a_sim >= 0.55 and (h_sim + a_sim) / 2 >= 0.65:
                fixture = fetcher.build_fixture(raw, date_str)
                break

    # 2. Fallback to Football.com Sportradar Gismo (secondary leagues)
    if fixture is None and sr_client is not None:
        event_id = item.get("eventId") or resolve_event_id(home_name, away_name)
        if event_id:
            try:
                tier_override = int(item["league_tier"]) if "league_tier" in item else None
                fixture = sr_client.build_fixture_from_event_id(
                    event_id, date_str, league_tier_override=tier_override
                )
            except Exception:
                fixture = None

    # 2b. Fallback to ESPN fixture pool (Conference League, J.League, UWCL, etc.)
    if fixture is None and espn_fixtures_pool:
        best_fx: Optional[Fixture] = None
        best_score = 0.0
        for cand_fx in espn_fixtures_pool:
            h_sim = team_similarity(home_name, cand_fx.home.name)
            a_sim = team_similarity(away_name, cand_fx.away.name)
            if h_sim < 0.55 or a_sim < 0.55:
                continue
            avg_sim = (h_sim + a_sim) / 2.0
            if avg_sim > best_score:
                best_score = avg_sim
                best_fx = cand_fx
        if best_fx is not None and best_score >= 0.65:
            fixture = best_fx

    # 3. Halt cleanly instead of fabricating rank=1 / W-W-W-W-W stats
    if fixture is None:
        return None

    # 4. Deterministic availability + match context + optional AIScout synthesis
    fm_status = "Skipped"
    if avail_client is not None:
        try:
            fixture = avail_client.enrich_fixture_availability(fixture, date_str)
            fm_status = avail_client.last_status
        except Exception as exc:
            fm_status = f"Error: {exc}"

    ctx_err = ""
    if context_client is not None:
        try:
            fixture = context_client.enrich_fixture_context(
                fixture, date_str, fetch_recent_rosters=True
            )
            ctx_err = context_client.last_error or ""
        except Exception as exc:
            ctx_err = str(exc)

    ai_status = "Disabled"
    if scout is not None and not fixture.fixture_id.startswith("manual_"):
        try:
            fixture, ai_summary = scout.enrich_fixture(fixture)
            ai_status = ai_summary
        except Exception as exc:
            ai_status = f"Error: {exc}"

    if avail_logs is not None:
        avail_logs[fixture.fixture_id] = {
            "match": f"{fixture.home.name} vs {fixture.away.name}",
            "fotmob": fm_status,
            "ai_scout": ai_status,
            "context_err": ctx_err,
        }

    return Selection.model_validate(
        {
            "fixture": fixture,
            "market": item["market"],
            "outcome": item["outcome"],
            "specifier": item.get("specifier"),
        }
    )


def _render_audit_results(
    approved: list[AuditedLeg],
    rejected: list[AuditedLeg],
    target_odds: Decimal,
    key_prefix: str,
    guard_alarms: bool = True,
) -> None:
    if not approved and not rejected:
        return

    if st.session_state.get("last_booking_code"):
        st.success(f"Active Football.com Booking Code: **{st.session_state['last_booking_code']}**")

    if approved:
        pos_opts: list[PlayerPosition] = ["MID", "FWD", "DEF", "GK"]
        status_opts: list[AbsenceStatus] = ["SUSPENDED", "OUT", "DOUBTFUL"]

        with st.expander("Manual Lineup / Suspension Override (AiScore / FotMob Check)"):
            for leg in approved:
                sel = leg.report.selection
                fx = sel.fixture
                fid = fx.fixture_id

                existing_summary = []
                for p in fx.home.absences:
                    existing_summary.append(f"Home: {p.name} ({p.position}, {p.status})")
                for p in fx.away.absences:
                    existing_summary.append(f"Away: {p.name} ({p.position}, {p.status})")
                if existing_summary:
                    st.caption("Auto-detected: " + " | ".join(existing_summary))

                c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
                c1.markdown(f"**{fx.home.name} vs {fx.away.name}**")
                side_choice = c2.selectbox(
                    "Side", ["None", "Home", "Away"], key=f"ov_side_{key_prefix}_{fid}"
                )
                pos_choice = c3.selectbox(
                    "Pos", pos_opts, key=f"ov_pos_{key_prefix}_{fid}"
                )
                abs_status = c4.selectbox(
                    "Status", status_opts, key=f"ov_st_{key_prefix}_{fid}"
                )
                impact_pct = c5.slider(
                    "Goal/Spine %", 5, 40, 25, step=5, key=f"ov_imp_{key_prefix}_{fid}"
                )
                player_name = st.text_input(
                    "Missing Player Name (e.g. Yoshio Koizumi)",
                    value="",
                    key=f"ov_name_{key_prefix}_{fid}",
                )

                if side_choice != "None" and player_name.strip():
                    manual_abs = PlayerAbsence(
                        name=player_name.strip(),
                        position=pos_choice,
                        status=abs_status,
                        minutes_share=0.85,
                        goal_involvement_share=(
                            impact_pct / 100.0 if pos_choice in ("FWD", "MID") else 0.0
                        ),
                        replacement_quality=0.50,
                    )
                    target_team = fx.home if side_choice == "Home" else fx.away
                    if not any(
                        p.name.lower() == manual_abs.name.lower() for p in target_team.absences
                    ):
                        target_team.absences.append(manual_abs)
                        if pos_choice in ("GK", "DEF"):
                            target_team.missing_key_spine = True
                        elif impact_pct >= 10:
                            target_team.attacking_injuries = max(target_team.attacking_injuries, 1)

    verdict = build_5x_verdict_slip(
        approved,
        target_odds=target_odds,
        block_disagreement_alarms=guard_alarms,
    )
    chosen = verdict.selected_legs

    if verdict.possible_today:
        st.success(f"**{verdict.headline}** — {verdict.reason}")
    else:
        st.error(f"**{verdict.headline}** — {verdict.reason}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Approved Legs", len(approved))
    col2.metric("Vetoed / Skipped", len(rejected))
    col3.metric("Selected for Slip", len(chosen))
    col4.metric(
        "Slip Total Odds",
        f"{verdict.total_odds}x" if chosen else "—",
        delta=f"{verdict.expected_value:+.1%} EV" if chosen else None,
    )

    cal_snaps: dict[tuple[str, str], dict[str, Any]] = dict(
        st.session_state.get("calibration_snapshots", {})
    )

    def _compute_leg_calibration(
        leg: AuditedLeg,
    ) -> tuple[Any, float, Optional[float], str, dict[str, Any]]:
        sel = leg.report.selection
        f = sel.fixture
        flow = verdict.analyses.get(f.fixture_id) or analyze_match_flow(f)
        blend = evaluate_uncertainty_adjusted_blend(flow, sel)
        p_model = float(blend["p_model"])
        raw_mkt_fair = blend["p_mkt_fair"]
        p_mkt_fair: Optional[float] = (
            float(raw_mkt_fair) if isinstance(raw_mkt_fair, (int, float)) else None
        )
        mkt_method = str(blend["mkt_method"])
        odds_f = float(sel.odds) if sel.odds and float(sel.odds) > 1.0 else None
        opening_val = (
            float(sel.market_ctx.opening_odds)
            if sel.market_ctx.opening_odds and float(sel.market_ctx.opening_odds) > 1.0
            else odds_f
        )
        cal_snaps[canonical_pair_key(f.home.name, f.away.name)] = {
            "model_prob": round(p_model, 4),
            "market_fair_prob": (
                round(max(0.0, min(1.0, p_mkt_fair)), 4)
                if p_mkt_fair is not None
                else None
            ),
            "opening_odds": opening_val,
            "disagreement_flag": bool(blend["alarm"]),
        }
        return flow, p_model, p_mkt_fair, mkt_method, blend

    st.subheader("Proof-of-Work Table (Dixon-Coles Flow & +EV Audit)")
    if chosen:
        rows = []
        alarms: list[str] = []
        used_approx_margin = False
        for leg in chosen:
            sel = leg.report.selection
            f = sel.fixture
            is_manual = f.fixture_id.startswith("manual_")
            flow, p_model, p_mkt_fair, mkt_method, dis = _compute_leg_calibration(leg)
            odds_f = float(sel.odds) if sel.odds and float(sel.odds) > 1.0 else None
            leg_ev = (p_model * odds_f - 1.0) if odds_f else 0.0

            if mkt_method == "approx_margin":
                used_approx_margin = True

            if dis["alarm"]:
                alarms.append(f"{f.home.name} vs {f.away.name}: {dis['alarm_label']}")

            mkt_label = (
                f"{p_mkt_fair:.0%}" + ("*" if mkt_method == "approx_margin" else "")
                if p_mkt_fair is not None
                else "—"
            )
            rows.append(
                {
                    "Match": f"{f.home.name} vs {f.away.name}",
                    "League": f.league,
                    "Availability": _format_availability_badge(f),
                    "Ranks": "Manual" if is_manual else f"{f.home.rank} vs {f.away.rank}",
                    "Lineup": f"{f.home.lineup_status}/{f.away.lineup_status}",
                    "Context": format_context_badge(f.context),
                    "Uncert": f"{flow.uncertainty_score:.0%}",
                    "Match Flow": f"{flow.script} ({flow.lambda_home}–{flow.lambda_away} Est. xG)",
                    "Top Scorelines": flow.top_scorelines or "—",
                    "Market": sel.market,
                    "Pick": sel.outcome,
                    "Model Prob": f"{p_model:.0%}",
                    "Mkt Fair": mkt_label,
                    "Gap": f"{dis['gap']:+.1%}" if dis["gap"] is not None else "—",
                    "Live Odds": str(sel.odds or "—"),
                    "Edge (EV)": f"{leg_ev:+.1%}",
                    "Blend EV": f"{dis['blended_ev']:+.1%}" if dis["blended_ev"] is not None else "—",
                    "Alarm": dis["alarm_label"] or "OK",
                    "Scout / Rationale": flow.script_rationale,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if used_approx_margin:
            st.caption(
                "* `Mkt Fair` marked with `*` uses an approximate 5.5% margin discount because only one side's odds were passed in `MarketContext`."
            )
        if alarms:
            st.warning(
                "Market Disagreement Alarm — inspect lineups, rotation, or motivation before booking: "
                + " | ".join(alarms)
            )

    if approved:
        with st.expander("Availability & AI Scout Diagnostics (Full Unclipped Logs)", expanded=True):
            avail_logs = st.session_state.get("availability_logs", {})
            for leg in approved:
                fx = leg.report.selection.fixture
                flow = verdict.analyses.get(fx.fixture_id) or analyze_match_flow(fx)
                log_entry = avail_logs.get(fx.fixture_id, {})
                ctx_err = log_entry.get("context_err") or ""
                ctx_suffix = f" (err: `{ctx_err}`)" if ctx_err else ""
                st.markdown(
                    f"**{fx.home.name} vs {fx.away.name}** — "
                    f"Feed: `{log_entry.get('fotmob', 'N/A')}` | "
                    f"AI Scout: `{log_entry.get('ai_scout', 'N/A')}`  \n"
                    f"Context (`conf={fx.context.context_confidence:.0%}`): `{format_context_badge(fx.context)}`{ctx_suffix}  \n"
                    f"Uncert (`{flow.uncertainty_score:.0%}`): `{', '.join(flow.uncertainty_reasons) or 'low'}`  \n"
                    f"Model Rationale: *{flow.script_rationale}*"
                )

    chosen_ids = {leg.report.selection.fixture.fixture_id for leg in chosen}
    extra_approved = [
        leg for leg in approved if leg.report.selection.fixture.fixture_id not in chosen_ids
    ]
    if extra_approved:
        with st.expander(
            f"Additional 24-Rule Approved Legs ({len(extra_approved)} Excluded by +EV / League Filter)"
        ):
            extra_rows = []
            extra_used_approx = False
            for leg in extra_approved:
                sel = leg.report.selection
                f = sel.fixture
                flow, p_model, p_mkt_fair, mkt_method, dis = _compute_leg_calibration(leg)
                odds_f = float(sel.odds) if sel.odds and float(sel.odds) > 1.0 else None
                leg_ev = (p_model * odds_f - 1.0) if odds_f else 0.0
                if mkt_method == "approx_margin":
                    extra_used_approx = True
                mkt_label = (
                    f"{p_mkt_fair:.0%}" + ("*" if mkt_method == "approx_margin" else "")
                    if p_mkt_fair is not None
                    else "—"
                )
                extra_rows.append(
                    {
                        "Match": f"{f.home.name} vs {f.away.name}",
                        "League": f.league,
                        "Availability": _format_availability_badge(f),
                        "Context": format_context_badge(f.context),
                        "Market": sel.market,
                        "Pick": sel.outcome,
                        "Model Prob": f"{p_model:.0%}",
                        "Mkt Fair": mkt_label,
                        "Gap": f"{dis['gap']:+.1%}" if dis["gap"] is not None else "—",
                        "Live Odds": str(sel.odds or "—"),
                        "Edge (EV)": f"{leg_ev:+.1%}",
                        "Blend EV": (
                            f"{dis['blended_ev']:+.1%}" if dis["blended_ev"] is not None else "—"
                        ),
                        "Alarm": dis["alarm_label"] or "OK",
                        "Uncert": f"{flow.uncertainty_score:.0%}",
                        "Hold Reason": verdict.excluded_reasons.get(f.fixture_id, "—"),
                        "Scout / Rationale": flow.script_rationale,
                    }
                )
            st.dataframe(pd.DataFrame(extra_rows), use_container_width=True, hide_index=True)
            if extra_used_approx:
                st.caption(
                    "* `Mkt Fair` marked with `*` uses an approximate 5.5% margin discount because only one side's odds were passed in `MarketContext`."
                )

    st.session_state["calibration_snapshots"] = cal_snaps

    bookable_legs = chosen if chosen else approved
    if bookable_legs:
        if not chosen:
            st.warning(
                f"Zero legs cleared the active slip filters ({len(approved)} rule-approved leg(s) remain held back). "
                "Verify alarms, rotation risk, and EV before booking."
            )
        elif not verdict.possible_today:
            st.warning(
                f"Sub-5.0x Slate Override: Selected legs compound to {verdict.total_odds}x "
                "(below the 4.50x target floor), but Football.com booking code generation is unlocked."
            )

        include_all_approved = False
        if chosen and extra_approved:
            include_all_approved = st.checkbox(
                f"Include all {len(approved)} 24-Rule approved legs in booking code (instead of {len(chosen)} +EV legs)",
                value=False,
                key=f"{key_prefix}_include_all",
            )
        legs_to_book = approved if include_all_approved else bookable_legs

        c_book, c_json = st.columns(2)
        if c_book.button(
            f"Generate Football.com Booking Code ({len(legs_to_book)} Leg{'s' if len(legs_to_book) != 1 else ''})",
            type="primary",
            key=f"{key_prefix}_book_btn",
        ):
            try:
                export_picks_json(legs_to_book, "picks.json")
                code = book_audited_legs(
                    legs_to_book,
                    save_history=True,
                    calibration_snapshots=st.session_state.get("calibration_snapshots"),
                )
                st.session_state["last_booking_code"] = code
            except Exception as exc:
                st.error(f"Booking error: {exc}")

        if st.session_state["last_booking_code"]:
            st.success(f"Live Booking Code: **{st.session_state['last_booking_code']}**")

        with c_json.expander("Preview picks.json"):
            st.code(
                json.dumps(
                    [leg.report.selection.to_booker_dict() for leg in legs_to_book], indent=2
                ),
                language="json",
            )
    else:
        st.warning("No approved legs cleared the 24-Rule audit to generate a booking code.")

    with st.expander(f"Hostile Veto Log ({len(rejected)} Rejected Legs)"):
        if rejected:
            veto_rows = []
            for leg in rejected:
                sel = leg.report.selection
                reasons = (
                    leg.lookup_error
                    if leg.lookup_error
                    else "; ".join(f"{r.rule_id}: {r.reason}" for r in leg.report.failed_rules)
                )
                veto_rows.append(
                    {
                        "Match": f"{sel.fixture.home.name} vs {sel.fixture.away.name}",
                        "Pick": f"{sel.market} ({sel.outcome})",
                        "Live Odds": str(sel.odds or "—"),
                        "Veto Reasons": reasons,
                    }
                )
            st.dataframe(pd.DataFrame(veto_rows), use_container_width=True, hide_index=True)


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("Slip Settings")
    target_odds_val = st.number_input(
        "Target Total Odds", min_value=1.5, max_value=500.0, value=5.0, step=0.5
    )
    target_odds = Decimal(str(target_odds_val))
    delay_sec = st.slider("Football.com Request Delay (s)", 0.2, 2.0, 0.5, 0.1)

    guard_alarms = st.checkbox(
        "Guard: Exclude ≥10% Market Disagreement Alarms",
        value=True,
        help="Prevents winner's-curse outliers (like unconfirmed large model-vs-market gaps) from entering the slip.",
    )

    st.divider()
    st.subheader("API Key Status")
    fd_ready = bool(os.getenv("FOOTBALL_DATA_KEY") or os.getenv("FOOTBALL_DATA_API_TOKEN"))
    gemini_ready = bool(os.getenv("GEMINI_API_KEY"))
    st.write(f"football-data.org: {'Connected' if fd_ready else 'Missing key'}")
    st.write(f"Gemini AI Scout: {'Connected' if gemini_ready else 'Missing key'}")


(
    tab_auto,
    tab_json,
    tab_history,
    tab_pm,
    tab_bt,
    tab_analyze,
    tab_mega,
    tab_auditor,
    tab_rollover,
) = st.tabs(
    [
        "Auto-Scout Pipeline",
        "Paste JSON & Live Audit",
        "Slip History",
        "Post-Mortem Scorer",
        "Walk-Forward Backtest",
        "Match Analyzer",
        "Weekend Mega-Slip",
        "Slip Auditor & Trimmer",
        "Rollover Builder",
    ]
)

# --- TAB 1: FULL AUTO-SCOUT PIPELINE ---
with tab_auto:
    st.caption(
        "Pulls live 2026 fixtures, standings, and H2H from football-data.org (12 major competitions), "
        "Sportradar Gismo, and ESPN Soccer API, enriches ESPN/FotMob lineups & match context, "
        "runs Dixon-Coles Match Flow + 24 Veteran Rules, and audits live Football.com odds."
    )
    c1, c2, c3 = st.columns(3)
    selected_date = c1.date_input("Match Date", value=date.today())
    max_fixtures = c2.slider("Max Fixtures to Inspect", 5, 30, 20)
    use_ai_scout = c3.checkbox("Enable Gemini AI Scout (Injuries/Fatigue)", value=gemini_ready)

    if st.button("Run Full Pipeline", type="primary", key="auto_run_btn"):
        st.session_state["last_booking_code"] = None
        st.session_state["approved_legs"] = []
        st.session_state["rejected_legs"] = []
        st.session_state["availability_logs"] = {}
        st.session_state["calibration_snapshots"] = {}
        date_str = selected_date.isoformat()
        try:
            fetcher = FootballDataFetcher()
            avail_client = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
            xg_client = FotMobXGClient()
            context_client = MatchContextClient()
            scout = AIScout() if use_ai_scout else None
            now_utc = datetime.now(timezone.utc)
            fixtures: list[Fixture] = []
            v4_count = 0
            sr_count = 0
            espn_count = 0
            sr_warning: Optional[str] = None
            espn_warning: Optional[str] = None

            v4_warning: Optional[str] = None
            v4_none_count = 0
            with st.spinner(f"Scanning major leagues (football-data.org) for {date_str}..."):
                try:
                    raw_matches = fetcher.fetch_raw_fixtures(date_str)
                    upcoming_v4 = [
                        r
                        for r in raw_matches
                        if r.get("status") in ("SCHEDULED", "TIMED")
                        and datetime.fromisoformat(r["utcDate"].replace("Z", "+00:00")) > now_utc
                    ][:max_fixtures]
                    for raw in upcoming_v4:
                        try:
                            fx = fetcher.build_fixture(raw, date_str)
                            if fx is not None:
                                fixtures.append(fx)
                            else:
                                v4_none_count += 1
                        except Exception as fx_exc:
                            if not v4_warning:
                                v4_warning = f"v4 build_fixture: {fx_exc}"
                    v4_count = len(fixtures)
                    if not v4_warning and v4_none_count:
                        v4_warning = (
                            f"{v4_none_count}/{len(upcoming_v4)} fixture(s) returned None from build_fixture."
                        )
                except Exception as exc:
                    v4_count = len(fixtures)
                    v4_warning = f"football-data.org: {exc}"

            existing_pairs = {
                canonical_pair_key(f.home.name, f.away.name) for f in fixtures
            }

            sr_enabled = os.getenv("ENABLE_SPORTRADAR_DISCOVERY", "").lower() == "true"
            if sr_enabled and len(fixtures) < max_fixtures:
                remaining = max_fixtures - len(fixtures)
                with st.spinner(f"Scanning secondary leagues (Sportradar Gismo) for {date_str}..."):
                    try:
                        sr_auto = SportradarGismoClient()
                        sr_fixtures = sr_auto.fetch_daily_fixtures(date_str, max_fixtures=remaining)
                        sr_warning = sr_auto.last_discovery_error
                        for fx in sr_fixtures:
                            pair = canonical_pair_key(fx.home.name, fx.away.name)
                            if pair not in existing_pairs:
                                fixtures.append(fx)
                                existing_pairs.add(pair)
                        sr_count = len(fixtures) - v4_count
                    except Exception as exc:
                        sr_warning = str(exc)

            if len(fixtures) < max_fixtures:
                remaining = max_fixtures - len(fixtures)
                before_espn = len(fixtures)
                with st.spinner(f"Scanning global leagues (ESPN Soccer API) for {date_str}..."):
                    try:
                        espn_auto = ESPNFixtureClient()
                        espn_fixtures = espn_auto.fetch_daily_fixtures(
                            date_str, max_fixtures=remaining
                        )
                        espn_warning = espn_auto.last_discovery_error
                        for fx in espn_fixtures:
                            pair = canonical_pair_key(fx.home.name, fx.away.name)
                            if pair not in existing_pairs:
                                fixtures.append(fx)
                                existing_pairs.add(pair)
                        espn_count = len(fixtures) - before_espn
                    except Exception as exc:
                        espn_warning = str(exc)

            sr_label = str(sr_count) if sr_enabled else "off"
            st.caption(
                f"Feed Scan ({date_str}): football-data.org = {v4_count} | "
                f"Sportradar = {sr_label} | ESPN = {espn_count} fixture(s)"
            )
            if v4_warning:
                st.warning(f"football-data.org diagnostic: {v4_warning}")

            if sr_warning and fixtures:
                st.caption(f"Sportradar diagnostic: {sr_warning}")

            if (sr_warning or espn_warning) and not fixtures:
                st.warning(
                    "Discovery diagnostic: "
                    + " | ".join(w for w in (sr_warning, espn_warning) if w)
                )

            if not fixtures:
                st.info(
                    f"No upcoming pre-match fixtures found across any feed for {date_str}. "
                    "Try another date or paste specific matches in Tab 2."
                )
            else:
                candidates: list[Selection] = []
                avail_logs: dict[str, dict[str, str]] = {}
                progress = st.progress(
                    0.0,
                    text=f"Enriching availability, context & screening {len(fixtures)} fixtures...",
                )
                for idx, fixture in enumerate(fixtures):
                    enr = enrich_fixture(
                        fixture,
                        date_str,
                        avail_client=avail_client,
                        xg_client=xg_client,
                        context_client=context_client,
                        fetch_recent_rosters=False,
                    )
                    fixture = enr.fixture
                    fm_status = enr.fotmob_status
                    ctx_err = enr.context_error

                    sel = propose_frontier_selection(fixture)
                    ai_status = "Skipped (non-candidate)"
                    if sel is not None:
                        try:
                            fixture = context_client.enrich_fixture_context(
                                fixture, date_str, fetch_recent_rosters=True
                            )
                            ctx_err = context_client.last_error or ""
                        except Exception as exc:
                            ctx_err = str(exc)

                        if scout is not None:
                            try:
                                fixture, ai_summary = scout.enrich_fixture(fixture)
                                ai_status = ai_summary
                            except Exception as exc:
                                ai_status = f"Error: {exc}"
                        else:
                            ai_status = "Disabled"

                        sel = propose_frontier_selection(fixture)
                        if sel is not None:
                            candidates.append(sel)

                    avail_logs[fixture.fixture_id] = {
                        "match": f"{fixture.home.name} vs {fixture.away.name}",
                        "fotmob": fm_status,
                        "ai_scout": ai_status,
                        "context_err": ctx_err,
                    }
                    progress.progress(
                        (idx + 1) / len(fixtures),
                        text=f"Screened {idx + 1}/{len(fixtures)}: {fixture.home.name} vs {fixture.away.name}",
                    )
                progress.empty()
                st.session_state["availability_logs"] = avail_logs

                if not candidates:
                    st.error(
                        f"**NOT POSSIBLE TODAY — Zero High-Probability Game Scripts** — "
                        f"Analyzed {len(fixtures)} fixture(s) for {date_str}, and every match classified "
                        "as CAGE_GRIND, VOLATILE_TRAP, or below the 72% Dixon-Coles threshold."
                    )
                else:
                    with st.spinner(
                        f"Auditing {len(candidates)} candidates against live Football.com odds..."
                    ):
                        approved, rejected = run_hostile_audit(candidates, delay=delay_sec)
                        st.session_state["approved_legs"] = approved
                        st.session_state["rejected_legs"] = rejected
                        try:
                            record_audited_snapshots(
                                approved, rejected, snapshot_kind="SCREENED"
                            )
                        except Exception as snap_exc:
                            st.caption(f"Snapshot log warning: {snap_exc}")

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

    _render_audit_results(
        st.session_state["approved_legs"],
        st.session_state["rejected_legs"],
        target_odds,
        key_prefix="auto",
        guard_alarms=guard_alarms,
    )

# --- TAB 2: PASTE JSON & LIVE HOSTILE AUDIT ---
with tab_json:
    st.caption(
        "Paste any picks.json array to pull live Football.com odds, enrich stats from football-data.org, "
        "Sportradar Gismo, or ESPN Soccer API, check availability & match context, enforce Rules 12/13/21, and generate a booking code."
    )
    raw_json = st.text_area(
        "Paste picks.json array", height=240, placeholder='[{"home": "Atalanta", ...}]'
    )
    use_ai_scout_json = st.checkbox(
        "Enable Gemini AI Scout (Injuries/Fatigue)", value=gemini_ready, key="json_ai_scout"
    )

    if st.button("Run Live Odds Audit on JSON", type="primary", key="json_run_btn"):
        st.session_state["last_booking_code"] = None
        st.session_state["availability_logs"] = {}
        st.session_state["calibration_snapshots"] = {}
        try:
            items = json.loads(raw_json)
            if not isinstance(items, list) or not items:
                raise ValueError("Input must be a non-empty JSON array.")

            now_utc = datetime.now(timezone.utc)
            today_str = date.today().isoformat()
            fetcher: Optional[FootballDataFetcher] = None
            raw_v4_matches: list[dict] = []
            try:
                fetcher = FootballDataFetcher()
                raw_v4_matches = fetcher.fetch_raw_fixtures(today_str)
            except Exception:
                fetcher = None

            sr_client: Optional[SportradarGismoClient] = None
            try:
                sr_client = SportradarGismoClient()
            except Exception:
                sr_client = None

            espn_pool: list[Fixture] = []
            try:
                espn_pool = ESPNFixtureClient().fetch_daily_fixtures(today_str, max_fixtures=30)
            except Exception:
                espn_pool = []

            avail_client_json = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
            context_client_json = MatchContextClient()
            scout_json = AIScout() if use_ai_scout_json else None
            json_avail_logs: dict[str, dict[str, str]] = {}

            selections: list[Selection] = []
            missing_items: list[dict] = []
            for i, item in enumerate(items):
                sel = _build_manual_selection(
                    item,
                    i,
                    now_utc,
                    fetcher,
                    raw_v4_matches,
                    sr_client,
                    today_str,
                    avail_client=avail_client_json,
                    scout=scout_json,
                    avail_logs=json_avail_logs,
                    espn_fixtures_pool=espn_pool,
                    context_client=context_client_json,
                )
                if sel is None:
                    missing_items.append(item)
                else:
                    selections.append(sel)

            st.session_state["availability_logs"] = json_avail_logs
            if missing_items:
                st.warning(
                    "DATA_MISSING — Halted (not audited, no fake stats invented): "
                    + ", ".join(f"{m['home']} vs {m['away']}" for m in missing_items)
                )

            if selections:
                with st.spinner(f"Pulling live Football.com odds for {len(selections)} legs..."):
                    approved, rejected = run_hostile_audit(selections, delay=delay_sec)
                    st.session_state["approved_legs"] = approved
                    st.session_state["rejected_legs"] = rejected
                    try:
                        record_audited_snapshots(
                            approved, rejected, snapshot_kind="SCREENED"
                        )
                    except Exception as snap_exc:
                        st.caption(f"Snapshot log warning: {snap_exc}")
            else:
                st.session_state["approved_legs"] = []
                st.session_state["rejected_legs"] = []
        except Exception as exc:
            st.error(f"JSON Audit error: {exc}")

    _render_audit_results(
        st.session_state["approved_legs"],
        st.session_state["rejected_legs"],
        target_odds,
        key_prefix="json",
        guard_alarms=guard_alarms,
    )

# --- TAB 3: SLIP HISTORY ---
with tab_history:
    db_stats = get_storage_stats()
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Saved Slips", db_stats["slips"])
    sc2.metric("Screened Snapshots", db_stats["screened_snapshots"])
    sc3.metric("Closing Lines", db_stats["closing_lines"])
    sc4.metric("Settlements", db_stats["settlements"])
    st.caption(f"Active DB: `{db_stats['db_path']}`")
    if db_stats["json_migration_error"]:
        st.warning(f"Legacy JSON migration warning: {db_stats['json_migration_error']}")

    st.download_button(
        "Download Full SQLite Backup (JSON)",
        data=export_db_snapshot_json(),
        file_name=f"footy_quant_backup_{date.today().isoformat()}.json",
        mime="application/json",
        key="db_backup_dl",
    )

    slips = load_slips()
    if not slips:
        st.info("No slips booked yet. Generate a booking code to log history here.")
    else:
        for slip in reversed(slips):
            with st.expander(f"{slip.id} | Code: {slip.booking_code or 'N/A'} | {slip.created_at[:16]}"):
                st.dataframe(
                    pd.DataFrame([p.model_dump() for p in slip.picks]),
                    use_container_width=True,
                    hide_index=True,
                )

    snaps = list_pick_snapshots(limit=100)
    if snaps:
        with st.expander(f"Recent Pre-Kickoff Snapshots ({len(snaps)})"):
            snap_cols = [
                "snapshot_at",
                "snapshot_kind",
                "home",
                "away",
                "market",
                "outcome",
                "odds",
                "model_prob",
                "market_fair_prob",
                "mkt_method",
                "uncertainty_score",
                "lineup_home",
                "lineup_away",
                "script",
            ]
            st.dataframe(
                pd.DataFrame([{c: r.get(c) for c in snap_cols} for r in snaps]),
                use_container_width=True,
                hide_index=True,
            )

# --- TAB 4: AUTOMATED POST-MORTEM SCORER ---
with tab_pm:
    st.caption(
        "Fetches full-time scores from football-data.org (with Sportradar Gismo and ESPN Soccer API fallbacks) "
        "for slips stored in SQLite (data/footy_quant.db), grades every leg WON/LOST/VOID, and tracks hit rates, calibration, and CLV."
    )
    slips = load_slips()

    if not slips:
        st.info("No saved slips found in SQLite (data/footy_quant.db) yet.")
    else:
        pm_b1, pm_b2 = st.columns(2)
        if pm_b1.button("Fetch Final Scores & Grade Saved Slips", type="primary", key="pm_grade_all"):
            try:
                fetcher_pm: Optional[FootballDataFetcher] = None
                try:
                    fetcher_pm = FootballDataFetcher()
                except Exception:
                    fetcher_pm = None

                sr_pm = SportradarGismoClient()
                prog_bar = st.progress(0.0, text="Starting post-mortem score check...")

                for s_idx, slip in enumerate(slips):
                    def _on_leg(i: int, total: int, label: str, s_i: int = s_idx) -> None:
                        frac = min(1.0, (s_i + (i / max(1, total))) / max(1, len(slips)))
                        prog_bar.progress(frac, text=f"Slip {s_i + 1}/{len(slips)} — {label}")

                    scored = score_slip(
                        slip,
                        fetcher_pm,
                        force_refresh=True,
                        sr_client=sr_pm,
                        progress_callback=_on_leg,
                    )
                    update_slip_by_id(slip.id, scored)

                    kickoff_map = {
                        canonical_pair_key(p.home, p.away): p.kickoff for p in scored.picks
                    }
                    for a in scored.audits:
                        if a.status in ("WON", "LOST") and a.final_score:
                            record_settlement(
                                a.home,
                                a.away,
                                a.final_score,
                                kickoff=kickoff_map.get(canonical_pair_key(a.home, a.away)),
                                source="post_mortem",
                            )

                prog_bar.empty()
                for k in list(st.session_state.keys()):
                    if isinstance(k, str) and k.startswith(
                        ("pm_score_", "pm_status_", "pm_notes_", "pm_mprob_", "pm_codds_", "pm_cfair_")
                    ):
                        del st.session_state[k]
                st.success("All saved slips updated with latest full-time scores.")
                st.rerun()
            except Exception as exc:
                st.error(f"Post-mortem fetch error: {exc}")

        if pm_b2.button("Refresh Closing Lines (Upcoming Pending)", key="pm_refresh_clv"):
            with st.spinner("Capturing latest pre-kickoff Football.com closing lines..."):
                clv_upd, clv_errs = refresh_closing_lines_for_slips(slips, delay=delay_sec)
            if clv_upd:
                st.success(f"Updated closing lines for {clv_upd} pending leg(s).")
            else:
                st.info("No eligible upcoming pending legs updated.")
            if clv_errs:
                st.warning("Closing-line errors: " + " | ".join(clv_errs[:5]))
            if clv_upd:
                st.rerun()

        stats = compute_post_mortem_stats(slips)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Leg Hit Rate", f"{stats['overall_hit_rate']}%")
        m2.metric("Legs Won", stats["won"])
        m3.metric("Legs Lost", stats["lost"])
        m4.metric("Pending", stats["pending"])
        m5.metric("Full Slips Won", f"{stats['slips_won']} / {stats['slips_settled']}")

        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(
            "Brier Score",
            f"{stats['brier_score']:.4f}" if stats.get("brier_score") is not None else "—",
            help="Lower is better (0.00 = perfect, 0.25 = coin-flip).",
        )
        cm2.metric(
            "Log Loss",
            f"{stats['log_loss']:.4f}" if stats.get("log_loss") is not None else "—",
            help="Lower is better (0.693 = coin-flip).",
        )
        clv_label = (
            f"{stats['clv_avg_pct']:+.2f}%"
            if stats.get("clv_avg_pct") is not None
            else "—"
        )
        cm3.metric(
            f"Avg CLV ({stats.get('clv_count', 0)} legs)",
            clv_label,
            help=f"{stats.get('clv_fair_count', 0)} fair-prob CLV, remainder raw odds ratio.",
        )
        cm4.metric("Calibrated Legs (N)", stats.get("calibration_count", 0))

        if stats.get("calibration_buckets"):
            st.subheader("Probability Calibration (Reliability Table)")
            st.dataframe(
                pd.DataFrame(stats["calibration_buckets"]),
                use_container_width=True,
                hide_index=True,
            )

        c_mkt, c_rule = st.columns(2)
        with c_mkt:
            st.subheader("Hit Rate by Market")
            if stats["by_market"]:
                st.dataframe(pd.DataFrame(stats["by_market"]), use_container_width=True, hide_index=True)
            else:
                st.caption("Grade at least one finished leg to populate market accuracy.")

        with c_rule:
            st.subheader("Hit Rate by Rule & Failure Tags")
            if stats["by_rule"]:
                st.dataframe(pd.DataFrame(stats["by_rule"]), use_container_width=True, hide_index=True)
            else:
                st.caption("New slips log all passed rules automatically; grade them to track rule accuracy.")
            if stats["failure_tags"]:
                st.dataframe(pd.DataFrame(stats["failure_tags"]), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Slip-by-Slip Audit & Manual Override")
        for slip in reversed(slips):
            audits = slip.audits or [
                LegAudit(home=p.home, away=p.away, market=p.market, outcome=p.outcome)
                for p in slip.picks
            ]
            won_c = sum(1 for a in audits if a.status == "WON")
            lost_c = sum(1 for a in audits if a.status == "LOST")
            label = (
                f"{slip.id} | Code: {slip.booking_code or 'N/A'} | "
                f"{slip.created_at[:10]} | {won_c}W - {lost_c}L / {len(audits)} legs"
            )
            with st.expander(label):
                st.dataframe(
                    pd.DataFrame([a.model_dump() for a in audits]),
                    use_container_width=True,
                    hide_index=True,
                )

                leg_labels = [f"{a.home} vs {a.away} ({a.market}: {a.outcome})" for a in audits]
                sel_idx = st.selectbox(
                    "Edit leg grade or tag loss rule",
                    range(len(audits)),
                    format_func=lambda idx: leg_labels[idx],
                    key=f"pm_select_{slip.id}",
                )
                chosen_audit = audits[sel_idx]

                e1, e2, e3 = st.columns(3)
                new_score = e1.text_input(
                    "Final Score", value=chosen_audit.final_score, key=f"pm_score_{slip.id}_{sel_idx}"
                )
                status_opts_pm: list[Literal["WON", "LOST", "VOID", "PENDING"]] = [
                    "WON",
                    "LOST",
                    "VOID",
                    "PENDING",
                ]
                new_status = e2.selectbox(
                    "Status",
                    status_opts_pm,
                    index=status_opts_pm.index(chosen_audit.status),
                    key=f"pm_status_{slip.id}_{sel_idx}",
                )
                new_tag = e3.text_input(
                    "Post-Mortem Rule Tag (e.g. RULE_19_LOW_TEMPO)",
                    value=chosen_audit.rule_tag,
                    key=f"pm_tag_{slip.id}_{sel_idx}",
                )
                new_notes = st.text_input(
                    "Notes", value=chosen_audit.notes, key=f"pm_notes_{slip.id}_{sel_idx}"
                )

                ec1, ec2, ec3 = st.columns(3)
                new_model_prob_str = ec1.text_input(
                    "Model Prob (0-1, optional)",
                    value="" if chosen_audit.model_prob is None else str(chosen_audit.model_prob),
                    key=f"pm_mprob_{slip.id}_{sel_idx}",
                )
                new_close_odds_str = ec2.text_input(
                    "Closing Odds (raw, optional)",
                    value="" if chosen_audit.closing_odds is None else str(chosen_audit.closing_odds),
                    key=f"pm_codds_{slip.id}_{sel_idx}",
                )
                new_close_fair_str = ec3.text_input(
                    "Closing Fair Prob (0-1, optional)",
                    value=""
                    if chosen_audit.closing_fair_prob is None
                    else str(chosen_audit.closing_fair_prob),
                    key=f"pm_cfair_{slip.id}_{sel_idx}",
                )

                if st.button("Save Leg Audit", key=f"pm_save_{slip.id}_{sel_idx}"):
                    try:
                        parsed_mp = (
                            float(new_model_prob_str) if new_model_prob_str.strip() else None
                        )
                        parsed_co = (
                            float(new_close_odds_str) if new_close_odds_str.strip() else None
                        )
                        parsed_cf = (
                            float(new_close_fair_str) if new_close_fair_str.strip() else None
                        )
                        audit_kwargs: dict[str, Any] = {
                            "home": chosen_audit.home,
                            "away": chosen_audit.away,
                            "market": chosen_audit.market,
                            "outcome": chosen_audit.outcome,
                            "final_score": new_score,
                            "status": new_status,
                            "rule_tag": new_tag,
                            "notes": new_notes,
                            "model_prob": parsed_mp,
                            "market_fair_prob": chosen_audit.market_fair_prob,
                            "closing_odds": parsed_co,
                            "closing_fair_prob": parsed_cf,
                        }
                        if "specifier" in LegAudit.model_fields:
                            audit_kwargs["specifier"] = getattr(chosen_audit, "specifier", None)
                        if "event_id" in LegAudit.model_fields:
                            audit_kwargs["event_id"] = getattr(chosen_audit, "event_id", None)
                        updated_audit = LegAudit(**audit_kwargs)
                    except Exception as exc:
                        st.error(f"Invalid audit value: {exc}")
                    else:
                        audits[sel_idx] = updated_audit
                        update_slip_by_id(slip.id, slip.model_copy(update={"audits": audits}))

                        pick_match = next(
                            (
                                p
                                for p in slip.picks
                                if canonical_pair_key(p.home, p.away)
                                == canonical_pair_key(chosen_audit.home, chosen_audit.away)
                            ),
                            None,
                        )
                        ko_val = pick_match.kickoff if pick_match else None
                        if parsed_co is not None or parsed_cf is not None:
                            record_closing_line(
                                home=chosen_audit.home,
                                away=chosen_audit.away,
                                market=chosen_audit.market,
                                outcome=chosen_audit.outcome,
                                closing_odds=parsed_co,
                                closing_fair_prob=parsed_cf,
                                kickoff=ko_val,
                                specifier=pick_match.specifier if pick_match else None,
                                source="manual",
                                force=True,
                            )
                        if new_status in ("WON", "LOST") and new_score.strip():
                            record_settlement(
                                chosen_audit.home,
                                chosen_audit.away,
                                new_score,
                                kickoff=ko_val,
                                source="manual",
                            )

                        st.success("Leg audit saved.")
                        st.rerun()

# --- TAB 5: WALK-FORWARD BACKTEST & CALIBRATOR ---
with tab_bt:
    st.caption(
        "Replays immutable pre-kickoff snapshots against settled SQLite scores strictly chronologically "
        "(expanding-window walk-forward with a 2-hour finish buffer to prevent lookahead leakage). "
        "Note: 1X2 - 2UP settled from full-time goals omits early-payout flips."
    )
    if st.button(
        "Settle Pending SCREENED/BOOKED Snapshots",
        type="primary",
        key="bt_settle_pending",
        help="Fetches final 90m scores from football-data.org, Sportradar, and ESPN for unsettled snapshots past kickoff + 2h (including unbooked SCREENED legs).",
    ):
        try:
            fetcher_bt: Optional[FootballDataFetcher] = None
            try:
                fetcher_bt = FootballDataFetcher()
            except Exception:
                fetcher_bt = None

            sr_bt = SportradarGismoClient()
            bt_prog = st.progress(0.0, text="Checking unsettled snapshots...")

            def _on_bt_snap(i: int, total: int, label: str) -> None:
                bt_prog.progress(
                    min(1.0, i / max(1, total)),
                    text=f"Settling {i}/{total} — {label}",
                )

            settle_res = settle_pending_snapshots(
                fetcher=fetcher_bt,
                sr_client=sr_bt,
                force_refresh=True,
                min_hours_after_ko=2.0,
                allow_sr_search=os.getenv("ENABLE_SPORTRADAR_DISCOVERY", "").lower() == "true",
                progress_callback=_on_bt_snap,
            )
            bt_prog.empty()
            st.session_state["bt_settle_result"] = settle_res
            if settle_res["settled"] > 0:
                st.rerun()
        except Exception as exc:
            st.error(f"Snapshot settlement error: {exc}")

    last_settle = st.session_state.get("bt_settle_result")
    if isinstance(last_settle, dict):
        st.success(
            f"Last auto-settle: **{last_settle['settled']}** / {last_settle['candidates']} eligible match(es) "
            f"(sources: `{last_settle['by_source'] or 'none'}`, "
            f"still pending: {last_settle['still_pending']}, "
            f"not yet due: {last_settle['not_finished_yet']})."
        )
        if last_settle.get("void_skipped"):
            st.info("Postponed/Void skipped: " + ", ".join(last_settle["void_skipped"]))
        if last_settle.get("needs_review"):
            st.warning(
                "Extra-time/PEN — verify 90m regulation score manually in Post-Mortem tab: "
                + ", ".join(last_settle["needs_review"])
            )
        if last_settle.get("errors"):
            st.warning("Lookup warnings: " + " | ".join(last_settle["errors"][:5]))
    bc1, bc2 = st.columns(2)
    bt_kind = bc1.selectbox(
        "Snapshot Cohort",
        ["ALL", "SCREENED", "BOOKED"],
        index=0,
        help="Use SCREENED once accumulated for unbiased rule/model testing.",
        key="bt_kind",
    )
    bt_min_train = bc2.slider(
        "Min Training Legs per Fold",
        min_value=10,
        max_value=100,
        value=30,
        step=5,
        key="bt_min_train",
    )

    rep = run_walk_forward_backtest(
        snapshot_kind=cast(Literal["ALL", "SCREENED", "BOOKED"], bt_kind),
        min_train_size=bt_min_train,
    )

    if rep.readiness == "ACTIONABLE":
        st.success(f"**{rep.readiness}** — {rep.settled_count} settled pre-kickoff leg(s).")
    elif rep.readiness == "PRELIMINARY":
        st.warning(
            f"**{rep.readiness}** — {rep.settled_count} settled leg(s). "
            "Treat fitted weights as directional until N ≥ 150."
        )
    else:
        st.info(
            f"**{rep.readiness}** — {rep.settled_count} settled leg(s) "
            f"(raw={rep.raw_snapshots}, deduped pre-KO={rep.deduped_pre_ko}, "
            f"unsettled={rep.unsettled_count}, dropped post-KO={rep.dropped_post_ko}). "
            "Keep running Auto-Scout & grading Post-Mortems to populate data."
        )

    if rep.selection_bias_warning:
        st.warning(rep.selection_bias_warning)

    bm1, bm2, bm3, bm4, bm5 = st.columns(5)
    bm1.metric("Settled Legs", rep.settled_count, help=f"SCREENED={rep.screened_settled} | BOOKED={rep.booked_settled}")
    bm2.metric("Hit Rate", f"{rep.win_rate_pct}%" if rep.win_rate_pct is not None else "—")
    bm3.metric(
        "Flat 1u ROI",
        f"{rep.flat_roi_pct:+.2f}%" if rep.flat_roi_pct is not None else "—",
        delta=f"{rep.flat_profit_units:+.2f}u",
    )
    bm4.metric("Max Drawdown", f"{rep.max_drawdown_units:.2f}u")
    bm5.metric(
        f"Avg CLV ({rep.clv_count})",
        f"{rep.clv_avg_pct:+.2f}%" if rep.clv_avg_pct is not None else "—",
        help=f"{rep.clv_fair_count} fair-prob CLV, remainder raw odds ratio.",
    )

    if rep.paired_count or rep.rps_count:
        st.subheader("Model vs De-Vigged Market vs Walk-Forward Blend (Negative Diff = Beats Market)")
        comp_rows = [
            {
                "Metric": "Brier Score (All Paired)",
                "N": rep.paired_count,
                "Model": rep.model_brier,
                "Market Fair": rep.market_brier,
                "Diff vs Mkt": rep.brier_diff_vs_market,
                "WF Blend (OOS)": rep.wf_blend_brier,
                "WF Scaled (OOS)": rep.wf_scaled_brier,
            },
            {
                "Metric": "Log Loss (All Paired)",
                "N": rep.paired_count,
                "Model": rep.model_log_loss,
                "Market Fair": rep.market_log_loss,
                "Diff vs Mkt": rep.log_loss_diff_vs_market,
                "WF Blend (OOS)": rep.wf_blend_log_loss,
                "WF Scaled (OOS)": rep.wf_scaled_log_loss,
            },
            {
                "Metric": "3-Way 1X2 RPS",
                "N": rep.rps_count,
                "Model": rep.model_rps,
                "Market Fair": rep.market_rps,
                "Diff vs Mkt": rep.rps_diff_vs_market,
                "WF Blend (OOS)": None,
                "WF Scaled (OOS)": None,
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
        st.caption(
            f"Full-sample regularized diagnostic fit (do not promote until ACTIONABLE): "
            f"`w* (model weight) = {rep.fitted_blend_weight}` | "
            f"`alpha* (logit temp) = {rep.fitted_temp_alpha}` | "
            f"`rho* (Dixon-Coles) = {rep.fitted_rho}`"
        )

    if rep.reliability_buckets:
        st.subheader("Calibration Reliability Table")
        st.dataframe(pd.DataFrame(rep.reliability_buckets), use_container_width=True, hide_index=True)

    if rep.lambda_bias:
        st.subheader("Lambda (Est. xG) Bias Diagnostics — Deduplicated by Match")
        st.dataframe(pd.DataFrame(rep.lambda_bias), use_container_width=True, hide_index=True)

    if rep.folds:
        with st.expander(f"Expanding Walk-Forward Folds ({len(rep.folds)} test days, OOS N={rep.wf_oos_count})"):
            st.dataframe(pd.DataFrame(rep.folds), use_container_width=True, hide_index=True)

    if rep.settled_count:
        s1, s2 = st.columns(2)
        with s1:
            st.subheader("By Market")
            st.dataframe(pd.DataFrame(rep.by_market), use_container_width=True, hide_index=True)
            st.subheader("By Disagreement Alarm")
            st.dataframe(pd.DataFrame(rep.by_alarm), use_container_width=True, hide_index=True)
        with s2:
            st.subheader("By Game Script")
            st.dataframe(pd.DataFrame(rep.by_script), use_container_width=True, hide_index=True)
            st.subheader("By Lineup Status")
            st.dataframe(pd.DataFrame(rep.by_lineup), use_container_width=True, hide_index=True)

        if rep.by_rule:
            with st.expander(f"Performance by Passed Rule ({len(rep.by_rule)})"):
                st.dataframe(pd.DataFrame(rep.by_rule), use_container_width=True, hide_index=True)

        st.download_button(
            "Download Graded Backtest CSV",
            data=graded_rows_to_csv(rep.graded_rows),
            file_name=f"footy_backtest_{bt_kind.lower()}_{date.today().isoformat()}.csv",
            mime="text/csv",
            key="bt_csv_dl",
        )


# --- TAB 6: ANY-MATCH ANALYZER ---
with tab_analyze:
    st.subheader("Any-Match Analyzer (Dixon-Coles + Market-Anchored Blend)")
    st.caption(
        "Analyzes any fixture across football-data.org and ESPN (even below the 72% slip floor), "
        "pulls FotMob lineups/context + live Football.com multi-market odds, and separates "
        "Most Likely Outcome from Best EV Play."
    )
    ma1, ma2, ma3 = st.columns([2.2, 1.0, 1.0])
    ma_date = ma2.date_input("Match Date", value=date.today(), key="ma_date")
    fixture_options = _load_daily_fixture_labels(ma_date.isoformat())
    ma_pick = ma1.selectbox(
        "Fixture (type to search)",
        options=fixture_options,
        index=None,
        placeholder="Type e.g. Sevilla, Roma, Arsenal...",
        key="ma_query_select",
    )
    ma_query = ma_pick.split(" — ", 1)[0] if ma_pick else ""
    ma_weight = ma3.slider(
        "Model Weight (w)",
        0.0,
        1.0,
        0.30,
        0.05,
        help="Default 0.30 (30% Dixon-Coles / 70% power-devigged market). Update to w* once backtester hits N >= 30.",
        key="ma_weight",
    )
    mc1, mc2, mc3 = st.columns(3)
    ma_avail = mc1.checkbox("FotMob Lineups & Absences", value=True, key="ma_avail")
    ma_ctx = mc2.checkbox("Match Context (Congestion/Stakes)", value=True, key="ma_ctx")
    ma_odds = mc3.checkbox("Live Football.com Odds", value=True, key="ma_odds")

    if st.button("Analyze Match", type="primary", key="ma_run"):
        try:
            home_q, away_q = parse_match_query(ma_query)
        except ValueError as exc:
            st.error(str(exc))
        else:
            with st.spinner(f"Resolving and modeling {home_q} vs {away_q}..."):
                q_fn = (
                    (lambda fx: fetch_match_quotes(fx.home.name, fx.away.name))
                    if ma_odds
                    else None
                )
                analysis, warns = analyze_any_match(
                    home_q,
                    away_q,
                    ma_date.isoformat(),
                    quote_fn=q_fn,
                    model_weight=ma_weight,
                    enrich_availability=ma_avail,
                    enrich_context=ma_ctx,
                )
            st.session_state["ma_result"] = (analysis, warns)

    if "ma_result" in st.session_state:
        analysis, warns = st.session_state["ma_result"]
        for w in warns:
            st.warning(w)
        if analysis is not None:
            fx = analysis.fixture
            st.markdown(
                f"### {fx.home.name} vs {fx.away.name} — {fx.league}  "
                f"(`{fx.kickoff.isoformat()[:16]}Z` | Lineups: `{fx.home.lineup_status}/{fx.away.lineup_status}`)"
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Est. xG (λH / λA)",
                f"{analysis.lambda_home:.2f} / {analysis.lambda_away:.2f}",
                f"Total {analysis.expected_total_goals:.2f}",
            )
            k2.metric(
                "Most Likely 1X2",
                analysis.most_likely_1x2.outcome if analysis.most_likely_1x2 else "—",
                f"{analysis.most_likely_1x2.best_prob * 100:.1f}%"
                if analysis.most_likely_1x2
                else None,
            )
            k3.metric(
                "Most Likely Market",
                f"{analysis.most_likely_market.market}: {analysis.most_likely_market.outcome}"
                if analysis.most_likely_market
                else "—",
                f"{analysis.most_likely_market.best_prob * 100:.1f}%"
                if analysis.most_likely_market
                else None,
            )
            k4.metric(
                "Best EV Play",
                f"{analysis.best_ev_play.outcome} @ {analysis.best_ev_play.odds:.2f}"
                if analysis.best_ev_play and analysis.best_ev_play.odds is not None
                else "No odds",
                f"{analysis.best_ev_play.ev * 100:+.1f}% EV | Conf: {analysis.confidence}"
                if analysis.best_ev_play and analysis.best_ev_play.ev is not None
                else f"Conf: {analysis.confidence}",
            )

            sc_str = " | ".join(
                f"**{sc}** ({p * 100:.1f}%)" for sc, p in analysis.top_scorelines
            )
            st.markdown(f"**Top 5 Exact Scorelines:** {sc_str}")
            if analysis.rationale:
                st.caption(analysis.rationale)

            rows = [
                {
                    "Market": e.market,
                    "Outcome": e.outcome,
                    "Odds": f"{e.odds:.2f}" if e.odds is not None else "—",
                    "Model %": f"{e.model_prob * 100:.1f}%",
                    "Fair Mkt %": f"{e.market_fair_prob * 100:.1f}%"
                    if e.market_fair_prob is not None
                    else "—",
                    "Blend %": f"{e.blended_prob * 100:.1f}%"
                    if e.blended_prob is not None
                    else "—",
                    "EV": f"{e.ev * 100:+.1f}%" if e.ev is not None else "—",
                    "Gap": f"{e.gap * 100:+.1f}%" if e.gap is not None else "—",
                    "De-Vig": e.devig_method,
                    "Alarm": "⚠️" if e.disagreement_flag else "",
                }
                for e in sorted(analysis.evaluations, key=lambda x: -x.best_prob)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("Optional: Forebet Deep Match Analysis (HTML Upload)", expanded=False):
        st.caption(
            "Drop a saved Forebet match .html file for Cloudflare-safe venue splits, "
            "HT1/HT2 collapse flags, Low-Block / Proactive classification, and multi-market edges."
        )
        ma_uploaded_html = st.file_uploader(
            "Drop a saved Forebet match .html file (e.g. gharraf_sample.html)",
            type=["html", "htm"],
            key="ma_html_upload",
        )
        if ma_uploaded_html is not None:
            try:
                from data.forebet_client import parse_forebet_rich_html
                from engine.quant_model import evaluate_rich_forebet_signals

                html_text = ma_uploaded_html.read().decode("utf-8", errors="ignore")
                home_st, away_st = parse_forebet_match_html(html_text)
                h_prof = classify_low_block_profile(home_st.possession_pct, home_st.gf_per_game, home_st.ga_per_game)
                a_prof = classify_low_block_profile(away_st.possession_pct, away_st.gf_per_game, away_st.ga_per_game)
                verdict = evaluate_tactical_matchup(
                    h_prof,
                    a_prof,
                    away_st.ga_per_game,
                    away_st.gf_per_game,
                    home_st.ga_per_game,
                    home_st.gf_per_game,
                )

                rich = parse_forebet_rich_html(html_text)
                sig = evaluate_rich_forebet_signals(rich)

                brief = build_analyst_brief(rich, h_prof, a_prof, verdict, sig)
                if brief["action"] == "PLAY":
                    st.success(f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}")
                elif brief["action"] == "LEAN":
                    st.info(f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}")
                else:
                    st.warning(f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}")

                st.markdown("**Analyst Read:**")
                for line in brief["tactical_story"]:
                    st.markdown(f"- {line}")
                if brief["avoid"]:
                    st.markdown(f"- **Avoid:** {', '.join(brief['avoid'])}")
                if brief["red_flags"]:
                    st.caption("⚠ " + " | ".join(brief["red_flags"]))

                if sig["flags"]:
                    st.info("**Rich Signals:** " + " | ".join(sig["flags"]))
                if sig["suggested_markets"]:
                    st.caption("**Extra angles:** " + ", ".join(sig["suggested_markets"]))
                for w in sig.get("warnings", []):
                    st.warning(w)

                m1, m2 = st.columns(2)
                m1.metric(
                    "Home Profile",
                    h_prof,
                    f"GF {home_st.gf_per_game} | GA {home_st.ga_per_game} | Poss {home_st.possession_pct}%",
                )
                m2.metric(
                    "Away Profile",
                    a_prof,
                    f"GF {away_st.gf_per_game} | GA {away_st.ga_per_game} | Poss {away_st.possession_pct}%",
                )
                if verdict["script"] != "NO_EDGE":
                    st.success(
                        f"Script: **{verdict['script']}** — Allowed: {', '.join(verdict['allowed_markets']) or 'Skip'} | "
                        f"{verdict['note']}"
                    )
                elif brief["action"] in ("PLAY", "LEAN"):
                    st.info(
                        f"Base Profile: **NO_EDGE** ({h_prof} vs {a_prof}), overridden by Rich Signals above."
                    )
                else:
                    st.warning(
                        f"Script: **{verdict['script']}** — Allowed: {', '.join(verdict['allowed_markets']) or 'Skip'} | "
                        f"{verdict['note']}"
                    )
                if verdict["avoid_markets"]:
                    st.warning(f"Avoid: {', '.join(verdict['avoid_markets'])}")

                c_cmp, c_mkt = st.columns([1.3, 1.0])
                with c_cmp:
                    st.markdown("#### Venue-Split Comparison (Home at H vs Away at A)")
                    if sig.get("comparison"):
                        st.dataframe(
                            pd.DataFrame(sig["comparison"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                with c_mkt:
                    st.markdown("#### Forebet Multi-Market Edges")
                    if sig.get("markets"):
                        st.dataframe(
                            pd.DataFrame(sig["markets"]),
                            use_container_width=True,
                            hide_index=True,
                        )
            except Exception as exc:
                st.error(f"Could not parse uploaded HTML as a Forebet match page: {exc}")


# --- TAB 7: WEEKEND MEGA-SLIP BUILDER (100x - 1,000x+) ---
with tab_mega:
    st.subheader("Weekend Mega-Slip Builder (100x–1,000x+)")
    st.caption(
        "Stage 1 loads upcoming fixtures into a cached pool (either instant SQLite Forebet DB "
        "or live football-data.org + ESPN scan); Stage 2 optimizes target odds instantaneously "
        "(max 1 leg per match, 50-selection Football.com cap)."
    )

    mega_source = st.radio(
        "Pool Source",
        ["Forebet Cached DB (Instant)", "Live Scan (football-data.org + ESPN)"],
        horizontal=True,
        key="mega_pool_source",
    )

    days_to_sat = (5 - date.today().weekday()) % 7
    default_sat = date.today() + timedelta(days=days_to_sat)

    active_pool = None
    active_max_brier = None
    active_only_proven = False

    if mega_source == "Forebet Cached DB (Instant)":
        c1, c2, c3 = st.columns(3)
        with c1:
            fb_start = st.date_input(
                "Primary Date (e.g. Saturday)",
                value=default_sat,
                key="mega_fb_d1",
            )
        with c2:
            fb_inc_2nd = st.checkbox("Include 2nd Day (Sunday)", value=True, key="mega_fb_inc2")
            fb_end = st.date_input(
                "2nd Date",
                value=default_sat + timedelta(days=1),
                disabled=not fb_inc_2nd,
                key="mega_fb_d2",
            )
        with c3:
            fb_max_brier = st.slider(
                "Max League Brier", 0.45, 0.70, 0.62, 0.01, key="mega_fb_brier"
            )
            fb_only_proven = st.checkbox(
                "Only Proven Leagues (n ≥ 15)", value=True, key="mega_fb_proven"
            )

        fb_mkt_mode = st.radio(
            "Forebet Weekend Markets",
            ["Combined (1X2 + O/U 2.5)", "1X2 Only", "O/U 2.5 Only"],
            horizontal=True,
            key="mega_fb_market_mode",
        )

        if st.button("1. Load Forebet Pool", type="primary", key="btn_load_fb_mega"):
            from engine.mega_slip_builder import load_forebet_mega_pool

            dates = [fb_start.isoformat()]
            if fb_inc_2nd and fb_end.isoformat() != fb_start.isoformat():
                dates.append(fb_end.isoformat())

            inc_1x2 = fb_mkt_mode in ("Combined (1X2 + O/U 2.5)", "1X2 Only")
            inc_ou = fb_mkt_mode in ("Combined (1X2 + O/U 2.5)", "O/U 2.5 Only")

            pool = load_forebet_mega_pool(
                dates,
                min_league_samples=15,
                include_1x2=inc_1x2,
                include_ou=inc_ou,
                max_brier_ou=0.23,
            )
            st.session_state["mega_fb_pool"] = pool
            st.session_state["mega_fb_dates"] = dates
            st.session_state.pop("ms_booking", None)
            st.success(
                f"Loaded **{len(pool)}** {fb_mkt_mode} candidate legs across {', '.join(dates)}."
            )

        if "mega_fb_pool" in st.session_state:
            active_pool = st.session_state["mega_fb_pool"]
            active_max_brier = fb_max_brier
            active_only_proven = fb_only_proven
            st.caption(
                f"Active Forebet pool: **{len(active_pool)}** candidate legs "
                f"({', '.join(st.session_state.get('mega_fb_dates', []))})."
            )
    else:
        d1, d2, d3, d4 = st.columns([1.1, 1.1, 1.0, 1.0])
        ms_date1 = d1.date_input("Primary Date (e.g. Saturday)", value=default_sat, key="ms_date1")
        ms_use_day2 = d2.checkbox("Include 2nd Day (Sunday)", value=True, key="ms_use_day2")
        ms_date2 = d2.date_input(
            "2nd Date",
            value=default_sat + timedelta(days=1),
            disabled=not ms_use_day2,
            key="ms_date2",
        )
        ms_shortlist = d3.slider("Max Fixtures to Scan", 15, 150, 60, 5, key="ms_shortlist")
        ms_weight = d4.slider("Model Weight (w)", 0.0, 1.0, 0.30, 0.05, key="ms_weight")

        s1, s2, s3 = st.columns(3)
        ms_avail = s1.checkbox("FotMob Lineups & Absences", value=True, key="ms_avail")
        ms_ctx = s2.checkbox("Match Context (Slower)", value=False, key="ms_ctx")
        ms_delay = s3.slider("Football.com Delay (s)", 0.25, 1.50, 0.45, 0.05, key="ms_delay")

        if st.button("1. Scan Weekend Pool", type="primary", key="ms_scan"):
            scan_dates = [ms_date1.isoformat()]
            if ms_use_day2 and ms_date2.isoformat() != ms_date1.isoformat():
                scan_dates.append(ms_date2.isoformat())

            pbar = st.progress(0.0, text="Discovering fixtures...")

            def _prog(i: int, total: int, label: str) -> None:
                frac = min(1.0, max(0.0, i / max(1, total)))
                pbar.progress(frac, text=f"Scanning {i}/{total}: {label}")

            scan_res = scan_weekend_slate(
                dates=scan_dates,
                max_shortlist=ms_shortlist,
                delay_sec=ms_delay,
                model_weight=ms_weight,
                enrich_availability=ms_avail,
                enrich_context=ms_ctx,
                progress_callback=_prog,
            )
            pbar.empty()
            st.session_state["ms_scan_res"] = scan_res
            st.session_state.pop("ms_booking", None)

        if "ms_scan_res" in st.session_state:
            scan_res = st.session_state["ms_scan_res"]
            active_pool = scan_res.leg_pool
            st.success(
                f"Scanned **{scan_res.discovered_count}** fixture(s) → "
                f"**{scan_res.quoted_count}** with live Football.com quotes "
                f"(**{len(scan_res.leg_pool)}** candidate legs, {scan_res.unquoted_count} unlisted)."
            )
            if scan_res.warnings:
                with st.expander(f"Scan Warnings ({len(scan_res.warnings)})"):
                    for w in scan_res.warnings[:40]:
                        st.write(f"- {w}")

    if active_pool is not None:
        st.markdown("#### 2. Build & Rank Target-Odds Slip (Instant Re-Optimize)")
        o1, o2, o3, o4 = st.columns(4)
        ms_target = o1.number_input(
            "Target Total Odds",
            min_value=2.0,
            max_value=50000.0,
            value=100.0,
            step=25.0,
            key="ms_target",
        )
        ms_mode = o2.selectbox(
            "Ranking Mode",
            ["max_hit_prob", "max_ev", "safest_legs"],
            format_func=lambda m: {
                "max_hit_prob": "Max Slip Hit Prob (Recommended)",
                "max_ev": "Max EV Growth Rate",
                "safest_legs": "Highest Single-Leg Prob (High Vig Drag)",
            }[m],
            key="ms_mode",
        )
        ms_min_odds = o3.number_input(
            "Min Leg Odds (1.20 for Multibet Bonus)",
            min_value=1.01,
            max_value=5.0,
            value=1.20,
            step=0.05,
            key="ms_min_odds",
        )
        ms_max_legs = o4.slider("Max Legs", 2, 50, 30, 1, key="ms_max_legs")

        f1, f2, f3 = st.columns(3)
        ms_min_prob = f1.slider("Min Leg Prob (%)", 0, 90, 40, 5, key="ms_min_prob") / 100.0
        ms_max_unc = f2.slider("Max Uncertainty (%)", 20, 100, 100, 5, key="ms_max_unc") / 100.0
        ms_excl_dis = f3.checkbox(
            "Exclude ≥10% Disagreement Alarms", value=True, key="ms_excl_dis"
        )

        slip = build_mega_slip(
            active_pool,
            target_odds=float(ms_target),
            mode=cast(Literal["max_hit_prob", "safest_legs", "max_ev"], ms_mode),
            max_legs=int(ms_max_legs),
            min_leg_odds=float(ms_min_odds),
            min_leg_prob=ms_min_prob,
            max_uncertainty=ms_max_unc if ms_max_unc < 1.0 else None,
            exclude_disagreements=ms_excl_dis,
            max_league_brier=active_max_brier,
            require_known_league=active_only_proven,
        )

        for w in slip.warnings:
            st.warning(w)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Built Total Odds", f"{slip.total_odds:,.2f}x", f"{len(slip.legs)} leg(s)")
        r2.metric(
            "Est. Hit Probability",
            f"{slip.combined_prob * 100:.4f}%",
            f"~1 in {round(1.0 / slip.combined_prob):,}" if slip.combined_prob > 0 else None,
        )
        r3.metric(
            "Vig Retention",
            f"{slip.est_vig_retention * 100:.1f}%"
            if slip.est_vig_retention is not None
            else "—",
        )
        r4.metric(
            "Expected Return",
            f"{slip.expected_return:.2f}x",
            f"{(slip.expected_return - 1.0) * 100:+.1f}% EV",
        )

        if slip.legs:
            slip_rows = [
                {
                    "#": i + 1,
                    "Match": f"{c.home} vs {c.away}",
                    "League": c.league,
                    "Kickoff (UTC)": c.kickoff[:16].replace("T", " "),
                    "Market": c.market,
                    "Pick": c.outcome,
                    "Odds": f"{c.odds:.2f}",
                    "Prob %": f"{c.prob * 100:.1f}%",
                    "Fair %": f"{c.fair_prob * 100:.1f}%" if c.fair_prob is not None else "—",
                    "EV": f"{c.ev * 100:+.1f}%",
                    "Lg Brier": f"{c.league_brier:.4f}" if c.league_brier is not None else "—",
                    "Lineup": c.lineup_status,
                }
                for i, c in enumerate(slip.legs)
            ]
            st.dataframe(pd.DataFrame(slip_rows), use_container_width=True, hide_index=True)

            bookable = [c.order_payload for c in slip.legs if c.order_payload]
            slip_sig = tuple((c.match_key, c.market, c.outcome) for c in slip.legs)
            if len(bookable) < len(slip.legs):
                st.caption(
                    f"{len(slip.legs) - len(bookable)} leg(s) lacked a live booking payload "
                    "(Forebet cached rows need live Football.com lookup or Live Scan mode to book)."
                )
            if bookable and st.button(
                f"Generate Football.com Booking Code ({len(bookable)} Legs)",
                key="ms_book",
            ):
                try:
                    code = create_booking_code(bookable)
                    st.session_state["ms_booking"] = (slip_sig, code)
                except Exception as exc:
                    st.error(f"Booking failed: {exc}")

            saved_booking = st.session_state.get("ms_booking")
            if saved_booking and saved_booking[0] == slip_sig:
                st.success(
                    f"Booking Code: `{saved_booking[1]}` (verify live odds on Football.com before placing)"
                )

        if slip.ranked_pool:
            with st.expander(f"Top 25 Ranked Matches in Pool (1 Best Leg/Match, mode={ms_mode})"):
                pool_rows = [
                    {
                        "Rank": i + 1,
                        "Match": f"{c.home} vs {c.away}",
                        "League": c.league,
                        "Market": c.market,
                        "Pick": c.outcome,
                        "Odds": f"{c.odds:.2f}",
                        "Prob %": f"{c.prob * 100:.1f}%",
                        "EV": f"{c.ev * 100:+.1f}%",
                        "Lg Brier": f"{c.league_brier:.4f}" if c.league_brier is not None else "—",
                        "Lineup": c.lineup_status,
                    }
                    for i, c in enumerate(slip.ranked_pool[:25])
                ]
                st.dataframe(pd.DataFrame(pool_rows), use_container_width=True, hide_index=True)

# --- TAB 8: SLIP AUDITOR & TRIMMER ---
with tab_auditor:
    st.subheader("Slip Auditor & Trimmer")
    st.caption(
        "Loads a Football.com booking code, calculates exact implied probabilities, "
        "runs enrichment + optional Gemini risk audits, deterministically trims highest "
        "Risk Score legs into your target odds range, and generates a fresh booking code."
    )

    c1, c2, c3, c4 = st.columns([2.0, 1.0, 1.0, 1.0])
    sa_code = c1.text_input(
        "Football.com Booking Code",
        placeholder="e.g. ABC123",
        key="sa_booking_code",
    )
    sa_min = c2.number_input("Min Odds", min_value=1.5, value=450.0, step=10.0, key="sa_min_odds")
    sa_max = c3.number_input("Max Odds", min_value=1.5, value=550.0, step=10.0, key="sa_max_odds")
    sa_target = c4.number_input("Target Odds", min_value=1.5, value=500.0, step=10.0, key="sa_target_odds")

    sa_opt1, sa_opt2 = st.columns(2)
    sa_enrich = sa_opt1.checkbox(
        "Enrich with FotMob Lineups & Context", value=True, key="sa_enrich"
    )
    sa_use_gemini = sa_opt2.checkbox(
        "Use Gemini AI Risk Scoring (1–10)", value=gemini_ready, key="sa_use_gemini"
    )

    if st.button("Audit & Trim Slip", type="primary", key="sa_run_btn"):
        code_clean = sa_code.strip().upper()
        if not code_clean:
            st.warning("Enter a Football.com booking code first.")
        elif sa_min >= sa_max:
            st.error("Min Odds must be lower than Max Odds.")
        else:
            st.session_state.pop("sa_new_code", None)
            with st.spinner(f"Fetching booking code {code_clean} from Football.com..."):
                try:
                    raw_legs = fetch_booking_code(code_clean)
                except Exception as exc:
                    st.error(f"Failed to load booking code `{code_clean}`: {exc}")
                    raw_legs = []

            if raw_legs:
                audited_legs: list[SlipAuditedLeg] = []
                payload_by_num: dict[int, dict[str, Any]] = {}
                avail_client = FotMobLineupClient() if sa_enrich else None
                progress = st.progress(0.0, text=f"Auditing {len(raw_legs)} legs...")
                today_str = date.today().isoformat()

                for idx, leg in enumerate(raw_legs, start=1):
                    home = leg.get("home") or "Unknown Home"
                    away = leg.get("away") or "Unknown Away"
                    market = leg.get("market") or ""
                    specifier = str(leg.get("specifier") or "")
                    outcome = leg.get("outcome") or ""
                    odds = float(leg.get("odds") or 1.0)
                    implied_pct = round((1.0 / odds) * 100.0, 1) if odds > 1.0 else 0.0
                    kickoff_str = str(leg.get("kickoff") or "")

                    verified_stats = "DATA UNVERIFIED"
                    verified_news = "No major news verified"
                    # Baseline risk derived from implied probability when Gemini is off
                    if implied_pct >= 80:
                        risk_score = 2
                    elif implied_pct >= 74:
                        risk_score = 3
                    elif implied_pct >= 69:
                        risk_score = 4
                    elif implied_pct >= 64:
                        risk_score = 5
                    elif implied_pct >= 58:
                        risk_score = 6
                    else:
                        risk_score = 7

                    verdict_str: Literal["KEEP", "SWAP MARKET", "CUT"] = (
                        "KEEP" if risk_score <= 4 else ("SWAP MARKET" if risk_score <= 6 else "CUT")
                    )
                    reason_str = (
                        f"Implied probability is {implied_pct:.1f}% at {odds:.2f}; "
                        f"{'high-floor anchor' if risk_score <= 4 else 'elevated variance for accumulator'}."
                    )

                    if avail_client is not None:
                        try:
                            fx_stub = Fixture(
                                fixture_id=f"sa_{idx}",
                                home=TeamMetrics(name=home, rank=10, last_5=[]),
                                away=TeamMetrics(name=away, rank=10, last_5=[]),
                                league="",
                                league_tier=1,
                                kickoff=datetime.now(timezone.utc),
                            )
                            fm_res = avail_client.fetch_fixture_lineup(fx_stub, today_str)
                            if fm_res is not None:
                                verified_stats = f"FotMob matched | Lineups: {fm_res.home_status}/{fm_res.away_status}"
                                h_out = ", ".join(f"{p.name} ({p.status})" for p in fm_res.home_absences) or "None"
                                a_out = ", ".join(f"{p.name} ({p.status})" for p in fm_res.away_absences) or "None"
                                verified_news = f"H out: {h_out} | A out: {a_out}"
                        except Exception:
                            pass


                    audited_legs.append(
                        SlipAuditedLeg(
                            match_num=idx,
                            event_id=str(leg.get("event_id") or ""),
                            match_key=f"{home} vs {away}",
                            kickoff=kickoff_str,
                            home=home,
                            away=away,
                            market=market,
                            specifier=specifier,
                            outcome=outcome,
                            odds=odds,
                            implied_prob=implied_pct,
                            verified_stats=verified_stats,
                            verified_team_news=verified_news,
                            risk_score=risk_score,
                            verdict=verdict_str,
                            reason=reason_str,
                        )
                    )
                    if leg.get("order_payload"):
                        payload_by_num[idx] = leg["order_payload"]

                    progress.progress(
                        idx / len(raw_legs),
                        text=f"Audited {idx}/{len(raw_legs)}: {home} vs {away}",
                    )

                progress.empty()

                if sa_use_gemini and audited_legs:
                    with st.spinner(
                        f"Running Gemini AI risk audit on {len(audited_legs)} legs in batches of 10..."
                    ):
                        audited_legs, ai_warns = run_gemini_slip_audit(audited_legs, batch_size=10)
                    for w in ai_warns:
                        st.warning(w)

                trim_res = trim_slip_to_target_odds(
                    audited_legs,
                    min_odds=float(sa_min),
                    max_odds=float(sa_max),
                    target_odds=float(sa_target),
                )
                st.session_state["sa_result"] = trim_res
                st.session_state["sa_payloads"] = payload_by_num
                st.session_state["sa_source_code"] = code_clean

    if "sa_result" in st.session_state:
        res = st.session_state["sa_result"]
        payloads = st.session_state.get("sa_payloads", {})

        # 1. Top KPI Strip
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Original Odds", f"{res.original_odds:,.2f}x", f"{len(res.surviving) + len(res.cut)} legs")
        k2.metric(
            "Final Trimmed Odds",
            f"{res.final_odds:,.2f}x",
            f"{res.final_odds - res.target_odds:+.2f} vs target",
        )
        k3.metric("Surviving Legs", len(res.surviving))
        k4.metric("Cut Legs", len(res.cut))

        # 2. Surviving Legs Table with Running Product
        st.markdown("#### Final Surviving Matches")
        running = 1.0
        surv_rows = []
        for leg in res.surviving:
            running *= leg.odds
            surv_rows.append(
                {
                    "#": leg.match_num,
                    "Fixture": f"{leg.home} vs {leg.away}",
                    "Market": leg.market,
                    "Pick": leg.outcome,
                    "Odds": f"{leg.odds:.2f}",
                    "Implied %": f"{leg.implied_prob:.1f}%",
                    "Risk": leg.risk_score,
                    "Verdict": leg.verdict,
                    "Running Product": f"{running:,.2f}",
                }
            )
        st.dataframe(pd.DataFrame(surv_rows), use_container_width=True, hide_index=True)

        # 3. Book Surviving Legs -> New Football.com Booking Code
        bookable_payloads = [payloads[l.match_num] for l in res.surviving if l.match_num in payloads]
        c_book, c_cut = st.columns([1.2, 2.0])
        with c_book:
            if bookable_payloads and st.button(
                f"Generate New Booking Code ({len(bookable_payloads)} Legs)",
                type="primary",
                key="sa_book_btn",
            ):
                try:
                    new_code = create_booking_code(bookable_payloads)
                    st.session_state["sa_new_code"] = new_code
                except Exception as exc:
                    st.error(f"Booking failed: {exc}")

            if st.session_state.get("sa_new_code"):
                st.success(f"New Booking Code: **{st.session_state['sa_new_code']}**")

        with c_cut:
            cut_nums = ", ".join(f"#{l.match_num}" for l in res.cut) or "None"
            st.info(f"**Cut Match Numbers ({len(res.cut)}):** {cut_nums}")

        # 4. Pruning Cascade Log
        with st.expander("Risk Tier Pruning Cascade Log"):
            for line in res.tier_log:
                st.write(f"- {line}")

        # 5. Clean Expandable Per-Match Audit Cards
        with st.expander(f"Detailed Match-by-Match Audit ({len(res.surviving) + len(res.cut)} Legs)"):
            for leg in sorted(res.surviving + res.cut, key=lambda x: x.match_num):
                badge = "KEEP" if leg in res.surviving else "CUT"
                with st.expander(
                    f"Match #{leg.match_num}: {leg.home} vs {leg.away} | "
                    f"{leg.outcome} @ {leg.odds:.2f} | Risk {leg.risk_score}/10 | {badge}"
                ):
                    st.markdown(f"- **Implied Probability:** {leg.implied_prob:.1f}%")
                    st.markdown(f"- **Verified Stats:** {leg.verified_stats}")
                    st.markdown(f"- **Verified Team News:** {leg.verified_team_news}")
                    st.markdown(f"- **Verdict:** {leg.verdict} — {leg.reason}")


# --- TAB 9: ROLLOVER BUILDER (FOREBET BENCHMARKS + TACTICAL HTML CHECK) ---
with tab_rollover:
    st.subheader("Daily Rollover Builder (₦1k → ₦300k Compounding)")
    st.caption(
        "Screens your cached SQLite forebet_benchmarks table (zero live scraping), filters out "
        "noisy leagues by historical Brier score, auto-selects the best ~2.15x combo, "
        "books it on Football.com, and lets you upload saved Forebet match HTML files for "
        "Cloudflare-safe Low-Block / Proactive tactical checks."
    )

    # Compact compounding target strip
    rc1, rc2, rc3 = st.columns(3)
    start_bankroll = rc1.number_input("Start Bankroll (₦)", min_value=100.0, value=1000.0, step=500.0, key="rb_start")
    target_mult = rc2.number_input("Target Odds / Step", min_value=1.2, max_value=10.0, value=2.15, step=0.05, key="rb_mult")
    current_step = rc3.number_input("Current Step #", min_value=1, max_value=20, value=1, step=1, key="rb_step")
    step_in = start_bankroll * (target_mult ** (current_step - 1))
    step_out = step_in * target_mult
    st.info(f"Step {current_step}: **₦{step_in:,.0f}** × {target_mult:.2f}x → **₦{step_out:,.0f}**")

    st.divider()
    rb_market = st.radio(
        "Market Mode",
        ["Combined (1X2 + O/U 2.5)", "1X2 Only", "O/U 2.5 Only"],
        horizontal=True,
        key="rb_market_mode",
    )

    f1, f2, f3 = st.columns(3)
    rb_date = f1.date_input("Slate Date", value=date.today(), key="rb_date").isoformat()
    rb_min_prob = f2.slider("Min 1X2 Prob", 0.45, 0.75, 0.55, 0.01, key="rb_min_prob")
    rb_max_brier = f3.slider("Max 1X2 League Brier", 0.50, 0.70, 0.63, 0.01, key="rb_max_brier")

    rb_min_prob_ou = 0.58
    rb_max_brier_ou = 0.23
    if rb_market in ("Combined (1X2 + O/U 2.5)", "O/U 2.5 Only"):
        o1, o2 = st.columns(2)
        rb_min_prob_ou = o1.slider("Min O/U 2.5 Prob", 0.50, 0.80, 0.58, 0.01, key="rb_min_prob_ou")
        rb_max_brier_ou = o2.slider("Max O/U 2.5 League Brier", 0.15, 0.25, 0.23, 0.01, key="rb_max_brier_ou")

    rb_known_only = st.checkbox(
        "Only Proven Leagues (hide leagues with <15 settled games)",
        value=False,
        key="rb_known_only",
    )

    rb_hide_traps = st.checkbox(
        "Hide Mid-Price Traps (pred H-A ≥ 2 with 1X2 odds 1.60–2.50)",
        value=True,
        key="rb_hide_traps",
    )

    if st.button(f"Sync {rb_date} Forebet Slate into DB", key="rb_sync_btn"):
        with st.spinner(f"Fetching Forebet 1X2 + O/U 2.5 JSON for {rb_date}..."):
            try:
                from data.forebet_client import fetch_forebet_all, fetch_forebet_ou
                from data.storage import save_forebet_ou_rows, save_forebet_rows
                from engine.rollover_screener import clear_forebet_stats_cache

                n_1x2 = save_forebet_rows(fetch_forebet_all(rb_date), rb_date)
                n_ou = save_forebet_ou_rows(fetch_forebet_ou(rb_date), rb_date)
                clear_forebet_stats_cache()
                st.cache_data.clear()
                st.success(f"Saved {n_1x2} 1X2 rows and {n_ou} O/U 2.5 rows for {rb_date}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Sync failed (Cloudflare/network): {exc}")

    if rb_market == "Combined (1X2 + O/U 2.5)":
        cands = build_combined_rollover_slate(
            rb_date,
            min_prob_1x2=rb_min_prob,
            max_brier_1x2=rb_max_brier,
            min_prob_ou=rb_min_prob_ou,
            max_brier_ou=rb_max_brier_ou,
        )
    elif rb_market == "1X2 Only":
        cands = build_rollover_slate(
            rb_date,
            min_prob=rb_min_prob,
            max_league_brier=rb_max_brier,
        )
    else:
        cands = build_combined_rollover_slate(
            rb_date,
            min_prob_1x2=1.01,  # excludes 1X2 so only O/U 2.5 remains
            max_brier_1x2=0.0,
            min_prob_ou=rb_min_prob_ou,
            max_brier_ou=rb_max_brier_ou,
        )

    if rb_known_only:
        cands = [c for c in cands if c.league_brier is not None]

    @st.cache_data(ttl=300, show_spinner=False)
    def _load_pred_meta(date_str: str) -> dict[str, tuple[str, float, float]]:
        with sqlite3.connect("data/footy_quant.db") as con:
            rows = con.execute(
                "SELECT match_id, predicted_score, avg_goals, prob_1 FROM forebet_benchmarks WHERE match_date = ?",
                (date_str,),
            ).fetchall()
        return {
            str(mid): (str(ps or ""), float(ag or 0.0), float(p1 or 0.0))
            for mid, ps, ag, p1 in rows
        }

    pred_meta_map = _load_pred_meta(rb_date)

    def _margin_signal_badge(cand: Any) -> str:
        mid = str(getattr(cand, "match_id", ""))
        ps_meta, ag_meta, p1_meta = pred_meta_map.get(mid, ("", 0.0, 0.0))
        ps = str(getattr(cand, "predicted_score", "") or ps_meta)
        badges: list[str] = []

        if p1_meta >= 0.70:
            badges.append("⭐ P1≥70%")
            
        if ag_meta >= 3.20:
            badges.append("🔥 HI-GOALS (O1.5 83% / O2.5 65%)")

        m = re.search(r"(\d+)\s*[-:]\s*(\d+)", ps)
        if m:
            ph, pa = int(m.group(1)), int(m.group(2))
            if ph - pa >= 2:
                pick_u = str(getattr(cand, "pick", "") or "").upper()
                o1 = getattr(cand, "odds_1", None) or getattr(cand, "implied_odds", None)
                if pick_u in ("1", "HOME") and o1 is not None:
                    o_val = float(o1)
                    if 1.01 < o_val < 1.35:
                        badges.append("🟢 ANCHOR (O1.5 / 1)")
                    elif 1.60 <= o_val < 2.50:
                        badges.append("🔴 TRAP (Skip 1)")
                    else:
                        badges.append(f"H+{ph - pa}")
                else:
                    badges.append(f"H+{ph - pa}")

        return " | ".join(badges) if badges else "—"
        
    if rb_hide_traps:
        cands = [c for c in cands if "TRAP" not in _margin_signal_badge(c)]

    if cands:
        # Optional: default unpriced rows to unchecked
        rb_skip_unpriced = st.checkbox(
            "Uncheck rows with missing Forebet odds by default",
            value=True,
            key="rb_skip_unpriced",
        )

        df_slate = pd.DataFrame(
            [
                {
                    "Book": (c.implied_odds is not None) if rb_skip_unpriced else True,
                    "League": c.league_tag,
                    "Match": f"{c.home} vs {c.away}",
                    "Kickoff": c.kickoff_raw,
                    "Pick": c.pick,
                    "Prob": f"{c.model_prob * 100:.1f}%",
                    "Odds": c.implied_odds if c.implied_odds is not None else "—",
                    "Edge": f"{c.market_edge * 100:+.1f}%" if c.market_edge is not None else "n/a",
                    "Lg Brier": c.league_brier if c.league_brier is not None else "—",
                    "Margin Signal": _margin_signal_badge(c),
                }
                for c in cands
            ]
        )

        edited_df = st.data_editor(
            df_slate,
            column_config={
                "Book": st.column_config.CheckboxColumn("Book", default=True),
            },
            disabled=[col for col in df_slate.columns if col != "Book"],
            use_container_width=True,
            hide_index=True,
            key=f"rb_slate_editor_{rb_date}_{rb_market}_{rb_skip_unpriced}",
        )

        # Keep only the candidates whose checkbox is ticked (capped at 50 for Football.com)
        selected_indices = edited_df.index[edited_df["Book"] == True].tolist()
        bookable_cands = [cands[i] for i in selected_indices]
        all_table_legs = bookable_cands[:50]

        if len(bookable_cands) > 50:
            st.caption(
                f"{len(bookable_cands)} matches ticked; Football.com caps booking codes at 50 legs (booking first 50)."
            )

        # Calculate combined Forebet odds for currently checked rows
        priced_selected = [c for c in all_table_legs if c.implied_odds is not None and c.implied_odds > 1.0]
        unpriced_selected = len(all_table_legs) - len(priced_selected)
        comb_odds = 1.0
        for c in priced_selected:
            comb_odds *= float(c.implied_odds or 1.0)

        if priced_selected:
            unpriced_note = (
                f" ({unpriced_selected} unpriced row{'s' if unpriced_selected != 1 else ''} excluded from product)"
                if unpriced_selected
                else ""
            )
            st.info(
                f"Checked Slip Preview: **{len(all_table_legs)} selected** "
                f"→ Combined Forebet Odds: **{comb_odds:,.2f}x**{unpriced_note}"
            )
        elif all_table_legs:
            st.caption(f"{len(all_table_legs)} selected (none have Forebet odds listed).")

        # Calculate combined Forebet odds & model probability for currently checked rows
        priced_selected = [
            c for c in all_table_legs
            if c.implied_odds is not None and c.implied_odds > 1.0
        ]
        unpriced_selected = len(all_table_legs) - len(priced_selected)

        comb_odds = 1.0
        for c in priced_selected:
            comb_odds *= float(c.implied_odds or 1.0)

        comb_prob = 1.0
        for c in all_table_legs:
            comb_prob *= float(c.model_prob)

        if priced_selected:
            unpriced_note = (
                f" ({unpriced_selected} unpriced row{'s' if unpriced_selected != 1 else ''} excluded from odds)"
                if unpriced_selected
                else ""
            )
            # Only compare EV directly when all checked rows are priced
            ev_part = (
                f" | Est. EV: **{(comb_prob * comb_odds - 1.0):+.1%}**"
                if unpriced_selected == 0
                else ""
            )
            st.info(
                f"Checked Slip Preview: **{len(all_table_legs)} selected** → "
                f"Combined Odds: **{comb_odds:,.2f}x** | "
                f"Model Hit Prob: **{comb_prob * 100:.2f}%**{ev_part}{unpriced_note}"
            )
        elif all_table_legs:
            st.info(
                f"Checked Slip Preview: **{len(all_table_legs)} selected** → "
                f"Model Hit Prob: **{comb_prob * 100:.2f}%** (no Forebet odds listed)"
            )

        all_slate_sig = tuple((c.match_id, c.pick) for c in all_table_legs)
        b_col1, b_col2 = st.columns([2, 1])
        with b_col2:
            if st.button("Refresh Live Odds Cache", key="rb_clear_quotes_cache"):
                _cached_fetch_match_quotes.clear()
                st.toast("Live odds cache cleared.")
        with b_col1:
            book_all_clicked = st.button(
                f"Book {len(all_table_legs)} Selected Game{'s' if len(all_table_legs) != 1 else ''} on Football.com",
                disabled=not all_table_legs,
                key="rb_book_all_btn",
            )
        if book_all_clicked:
            with st.spinner(
                f"Resolving live Football.com quotes for {len(all_table_legs)} selected games..."
            ):
                # ... keep your existing loop and booking code unchanged ...
                all_payloads = []
                all_missing = []
                pick_aliases = {
                    "1": ("1X2", {"1", "HOME"}),
                    "X": ("1X2", {"X", "DRAW"}),
                    "2": ("1X2", {"2", "AWAY"}),
                    "OVER 2.5": ("OVER/UNDER", {"OVER 2.5", "OVER", "O 2.5"}),
                    "UNDER 2.5": ("OVER/UNDER", {"UNDER 2.5", "UNDER", "U 2.5"}),
                }
                for leg in all_table_legs:
                    try:
                        quotes = _cached_fetch_match_quotes(leg.home, leg.away)                        
                        target_mkt, valid_outcomes = pick_aliases.get(
                            leg.pick.upper(), ("1X2", {leg.pick.upper()})
                        )
                        match_q = next(
                            (
                                q
                                for q in quotes
                                if target_mkt in str(getattr(q, "market", "")).upper()
                                and str(getattr(q, "outcome", "")).upper() in valid_outcomes
                                and getattr(q, "order_payload", None)
                            ),
                            None,
                        )
                        if match_q:
                            all_payloads.append(match_q.order_payload)
                        else:
                            all_missing.append(f"{leg.home} vs {leg.away} ({leg.pick})")
                    except Exception as exc:
                        all_missing.append(f"{leg.home} vs {leg.away} ({exc})")

                if all_missing:
                    st.warning(
                        f"Unmatched / unlisted on Football.com ({len(all_missing)}): "
                        + " | ".join(all_missing)
                    )

                if all_payloads:
                    try:
                        code = create_booking_code(all_payloads)
                        st.session_state["rb_all_booking_code"] = (
                            all_slate_sig,
                            code,
                            len(all_payloads),
                        )
                    except Exception as exc:
                        st.error(f"Booking failed: {exc}")

        saved_all_rb = st.session_state.get("rb_all_booking_code")
        if isinstance(saved_all_rb, tuple) and saved_all_rb[0] == all_slate_sig:
            st.success(
                f"All-Slate Booking Code ({saved_all_rb[2]} legs booked): **{saved_all_rb[1]}**"
            )
    
        proven_cands = [c for c in cands if c.league_brier is not None]
        best_legs, best_odds = select_best_rollover_slip(
            proven_cands,
            target_odds=float(target_mult),
            min_odds=max(1.5, float(target_mult) - 0.30),
            max_odds=float(target_mult) + 0.50,
            max_legs=3,
        )
        st.divider()
        st.subheader(f"Recommended Slip for Step {current_step} (~{target_mult:.2f}x Target)")

        if best_legs:
            st.success(
                f"Auto-selected **{len(best_legs)} leg(s)** → Combined Forebet Odds: **{best_odds:.2f}x**"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Match": f"{c.home} vs {c.away}",
                            "Pick": c.pick,
                            "Prob": f"{c.model_prob * 100:.1f}%",
                            "Odds": c.implied_odds,
                            "Edge": f"{c.market_edge * 100:+.1f}%" if c.market_edge is not None else "n/a",
                        }
                        for c in best_legs
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

            slip_sig = tuple((c.match_id, c.pick) for c in best_legs)
            if st.button(
                f"Book Recommended {len(best_legs)}-Leg Slip on Football.com",
                type="primary",
                key="rb_book_btn",
            ):
                with st.spinner("Resolving live Football.com quotes & generating booking code..."):
                    payloads = []
                    missing = []
                    pick_aliases = {
                        "1": ("1X2", {"1", "HOME"}),
                        "X": ("1X2", {"X", "DRAW"}),
                        "2": ("1X2", {"2", "AWAY"}),
                        "OVER 2.5": ("OVER/UNDER", {"OVER 2.5", "OVER", "O 2.5"}),
                        "UNDER 2.5": ("OVER/UNDER", {"UNDER 2.5", "UNDER", "U 2.5"}),
                    }
                    for leg in best_legs:
                        try:
                            quotes = _cached_fetch_match_quotes(leg.home, leg.away)
                            target_mkt, valid_outcomes = pick_aliases.get(
                                leg.pick.upper(), ("1X2", {leg.pick.upper()})
                            )
                            match_q = next(
                                (
                                    q for q in quotes
                                    if target_mkt in str(getattr(q, "market", "")).upper()
                                    and str(getattr(q, "outcome", "")).upper() in valid_outcomes
                                    and getattr(q, "order_payload", None)
                                ),
                                None,
                            )
                            if match_q:
                                payloads.append(match_q.order_payload)
                            else:
                                missing.append(f"{leg.home} vs {leg.away} ({leg.pick})")
                        except Exception as exc:
                            missing.append(f"{leg.home} vs {leg.away} ({exc})")

                    if missing:
                        st.warning("Unmatched / unlisted on Football.com: " + " | ".join(missing))

                    if payloads:
                        try:
                            code = create_booking_code(payloads)
                            st.session_state["rb_booking_code"] = (slip_sig, code)
                        except Exception as exc:
                            st.error(f"Booking failed: {exc}")

            saved_rb = st.session_state.get("rb_booking_code")
            if isinstance(saved_rb, tuple) and saved_rb[0] == slip_sig:
                st.success(f"Football.com Booking Code: **{saved_rb[1]}**")
        else:
            st.info("No 1–3 leg combination landed inside the target odds range. Widen Min Prob or Target Odds.")
    else:
        st.info(f"No cached Forebet benchmarks found for {rb_date}. Backfill or upload a match HTML below.")

    st.divider()
    st.subheader("Tactical Check (Cloudflare-Safe Batch HTML Upload)")
    uploaded_htmls = st.file_uploader(
        "Drop one or more saved Forebet match .html files",
        type=["html", "htm"],
        accept_multiple_files=True,
        key="rb_html_upload_batch",
    )
    if uploaded_htmls:
        from engine.quant_model import compute_venue_split_dixon_coles

        action_rank = {"PLAY": 0, "LEAN": 1, "PASS": 2}
        batch_items: list[dict[str, Any]] = []

        for f_obj in uploaded_htmls:
            try:
                html_text = f_obj.read().decode("utf-8", errors="ignore")
                home_st, away_st = parse_forebet_match_html(html_text)
                h_prof = classify_low_block_profile(
                    home_st.possession_pct, home_st.gf_per_game, home_st.ga_per_game
                )
                a_prof = classify_low_block_profile(
                    away_st.possession_pct, away_st.gf_per_game, away_st.ga_per_game
                )
                verdict = evaluate_tactical_matchup(
                    h_prof,
                    a_prof,
                    away_st.ga_per_game,
                    away_st.gf_per_game,
                    home_st.ga_per_game,
                    home_st.gf_per_game,
                )
                rich = parse_forebet_rich_html(html_text)
                sig = evaluate_rich_forebet_signals(rich)
                brief = build_analyst_brief(rich, h_prof, a_prof, verdict, sig)
                h_gm = int(getattr(home_st, "games", 0) or 0)
                a_gm = int(getattr(away_st, "games", 0) or 0)
                if h_gm == 0 and a_gm == 0:
                    for row in sig.get("comparison") or []:
                        if "sample" in str(row.get("Metric", "")).lower():
                            vals = [str(v) for k, v in row.items() if k != "Metric"]
                            if len(vals) >= 2:
                                mh = re.search(r"\d+", vals[0])
                                ma = re.search(r"\d+", vals[1])
                                if mh:
                                    h_gm = int(mh.group())
                                if ma:
                                    a_gm = int(ma.group())
                            break

                dc = compute_venue_split_dixon_coles(
                    home_gf=float(home_st.gf_per_game or 1.35),
                    home_ga=float(home_st.ga_per_game or 1.35),
                    away_gf=float(away_st.gf_per_game or 1.35),
                    away_ga=float(away_st.ga_per_game or 1.35),
                    home_games=h_gm or 6,
                    away_games=a_gm or 6,
                )

                h_name = getattr(rich, "home_team", None) or getattr(home_st, "team", None) or ""
                a_name = getattr(rich, "away_team", None) or getattr(away_st, "team", None) or ""
                clean_name = f_obj.name.split(" Prediction")[0].split(" - ")[0].strip()
                label = f"{h_name} vs {a_name}".strip() if (h_name or a_name) else clean_name

                h_lbl_h2h, a_lbl_h2h = (
                    [p.strip() for p in label.split(" vs ", 1)]
                    if " vs " in label
                    else (h_name, a_name)
                )
                h2h = parse_forebet_h2h(html_text, home_name=h_lbl_h2h, away_name=a_lbl_h2h)

                batch_items.append(
                    {
                        "label": label,
                        "filename": f_obj.name,
                        "home_st": home_st,
                        "away_st": away_st,
                        "h_prof": h_prof,
                        "a_prof": a_prof,
                        "verdict": verdict,
                        "rich": rich,
                        "sig": sig,
                        "brief": brief,
                        "dc": dc,
                        "h2h": h2h,
                        "sort_key": (
                            action_rank.get(str(brief.get("action", "PASS")).upper(), 2),
                            -int(len(sig.get("flags") or [])),
                            label.lower(),
                        ),
                    }
                )
            except Exception as exc:
                st.warning(f"Could not parse `{f_obj.name}`: {exc}")

        if batch_items:
            batch_items.sort(key=lambda x: x["sort_key"])

            if len(batch_items) > 1:
                st.markdown(f"#### Ranked Tactical Shortlist ({len(batch_items)} Matches)")
                shortlist_rows = []
                for it in batch_items:
                    dc = it["dc"] or {}
                    shortlist_rows.append(
                        {
                            "Match": it["label"],
                            "Action": it["brief"].get("action", "PASS"),
                            "Script": it["verdict"].get("script", "NO_EDGE"),
                            "Profiles": f"{it['h_prof']} vs {it['a_prof']}",
                            "Best Angle": it["brief"].get("best_angle", "—"),
                            "Venue xG": (
                                f"{dc['lambda_home']}–{dc['lambda_away']}"
                                if dc
                                else "—"
                            ),
                            "DC O2.5 / BTTS": (
                                f"{dc['p_over25']*100:.0f}% / {dc['p_btts_yes']*100:.0f}%"
                                if dc
                                else "—"
                            ),
                            "Signals": len(it["sig"].get("flags") or []),
                        }
                    )
                st.dataframe(
                    pd.DataFrame(shortlist_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            for idx, it in enumerate(batch_items):
                brief = it["brief"]
                verdict = it["sig"]
                t_verdict = it["verdict"]
                home_st = it["home_st"]
                away_st = it["away_st"]
                h_prof = it["h_prof"]
                a_prof = it["a_prof"]
                dc = it["dc"]

                exp_title = (
                    f"{brief['action']} | {it['label']} — "
                    f"{t_verdict['script']} | {brief['best_angle']}"
                )
                with st.expander(exp_title, expanded=(idx == 0)):
                    if brief["action"] == "PLAY":
                        st.success(
                            f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}"
                        )
                    elif brief["action"] == "LEAN":
                        st.info(
                            f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}"
                        )
                    else:
                        st.warning(
                            f"### {brief['headline']}\n**Best Angle:** {brief['best_angle']}"
                        )

                    st.markdown("**Analyst Read:**")
                    for line in brief["tactical_story"]:
                        st.markdown(f"- {line}")
                    if brief["avoid"]:
                        st.markdown(f"- **Avoid:** {', '.join(brief['avoid'])}")
                    if brief["red_flags"]:
                        st.caption("⚠ " + " | ".join(brief["red_flags"]))

                    if verdict["flags"]:
                        st.info("**Rich Signals:** " + " | ".join(verdict["flags"]))
                    if verdict["suggested_markets"]:
                        st.caption("**Extra angles:** " + ", ".join(verdict["suggested_markets"]))
                    for w in verdict.get("warnings", []):
                        st.warning(w)

                    h_gm = int(getattr(home_st, "games", 0) or 0)
                    a_gm = int(getattr(away_st, "games", 0) or 0)
                    if h_gm == 0 and a_gm == 0:
                        for row in verdict.get("comparison") or []:
                            if "sample" in str(row.get("Metric", "")).lower():
                                vals = [str(v) for k, v in row.items() if k != "Metric"]
                                if len(vals) >= 2:
                                    mh = re.search(r"\d+", vals[0])
                                    ma = re.search(r"\d+", vals[1])
                                    if mh:
                                        h_gm = int(mh.group())
                                    if ma:
                                        a_gm = int(ma.group())
                                break
                    min_gm = min(h_gm, a_gm)
                    if min_gm >= 8:
                        conf_badge = f"🟢 High Confidence ({h_gm} H / {a_gm} A games)"
                    elif min_gm >= 5:
                        conf_badge = f"🟡 Medium Confidence ({h_gm} H / {a_gm} A games)"
                    else:
                        conf_badge = f"🔴 Small Sample ({h_gm} H / {a_gm} A games — heavily shrunk)"
                    st.caption(f"**Sample Size:** {conf_badge}")

                    h2h_info = it.get("h2h") or {}
                    if h2h_info.get("games", 0) > 0:
                        st.caption(f"**Recent H2H:** {h2h_info['summary']}")
                        for hw in h2h_info.get("warnings") or []:
                            st.warning(f"⚔️ {hw}")

                    m1, m2 = st.columns(2)
                    m1.metric(
                        "Home Profile",
                        h_prof,
                        f"GF {home_st.gf_per_game} | GA {home_st.ga_per_game} | Poss {home_st.possession_pct}%",
                    )
                    m2.metric(
                        "Away Profile",
                        a_prof,
                        f"GF {away_st.gf_per_game} | GA {away_st.ga_per_game} | Poss {away_st.possession_pct}%",
                    )

                    if t_verdict["script"] != "NO_EDGE":
                        st.success(
                            f"Script: **{t_verdict['script']}** — "
                            f"Allowed: {', '.join(t_verdict['allowed_markets']) or 'Skip'} | "
                            f"{t_verdict['note']}"
                        )
                    elif brief["action"] in ("PLAY", "LEAN"):
                        st.info(
                            f"Base Profile: **NO_EDGE** ({h_prof} vs {a_prof}), overridden by Rich Signals above."
                        )
                    else:
                        st.warning(
                            f"Script: **{t_verdict['script']}** — "
                            f"Allowed: {', '.join(t_verdict['allowed_markets']) or 'Skip'} | "
                            f"{t_verdict['note']}"
                        )

                    if t_verdict["avoid_markets"]:
                        st.warning(f"Avoid: {', '.join(t_verdict['avoid_markets'])}")
                    # 1a. Contradiction / In-Play Override Callout
                    flag_set = set(str(f).upper() for f in (verdict.get("flags") or []))
                    has_2h_collapse = any("2H_COLLAPSE" in f for f in flag_set)
                    has_low_ht1 = any("LOW_EVENT_HT1" in f for f in flag_set)
                    if brief.get("action") == "PASS" and has_2h_collapse and has_low_ht1:
                        st.warning(
                            "⚡ **Tactical Override / Live Angle:** Pre-match reads **PASS**, "
                            "but signals show **LOW_EVENT_HT1 + 2H_COLLAPSE**. "
                            "In-Play Watch: *Late goal / 2H Over / 2H Home Goal* if still 0–0 at halftime."
                        )

                    # 1b. Live Football.com Odds Cross-Check
                    if " vs " in it["label"]:
                        h_lbl, a_lbl = [p.strip() for p in it["label"].split(" vs ", 1)]
                        btn_key = f"tc_live_odds_{idx}_{it['filename']}"
                        cache_key = f"tc_live_quotes_{it['label']}"
                        if st.button(f"Compare vs Live Football.com Odds ({it['label']})", key=btn_key):
                            with st.spinner("Fetching live Football.com quotes..."):
                                try:
                                    live_q = fetch_match_quotes(h_lbl, a_lbl)
                                    st.session_state[cache_key] = live_q
                                except Exception as exc:
                                    st.error(f"Live odds lookup failed: {exc}")

                        live_quotes = st.session_state.get(cache_key)
                        if live_quotes:
                            from engine.quant_model import apply_odds_context_correction

                            corr = apply_odds_context_correction(
                                dc=dc or {},
                                live_quotes=live_quotes,
                                min_games=min_gm or 6,
                                h2h=h2h_info,
                            )
                            if corr["rows"]:
                                st.markdown("#### Live Football.com vs Market-Anchored DC Edge")
                                st.dataframe(
                                    pd.DataFrame(corr["rows"]),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                st.caption(
                                    "* `Mkt Fair %` marked with `*` uses an approx 5.5% margin discount (incomplete book). "
                                    "`w` drops automatically on small samples or `≥12%` model-vs-market gaps."
                                )
                                if corr["escalate_context"]:
                                    st.warning(
                                        "⚠️ **HIDDEN_CONTEXT_RISK — Model & Market Strongly Disagree:**\n\n"
                                        + "\n".join(f"- {a}" for a in corr["context_alerts"])
                                    )
                            else:
                                st.caption(
                                    "Fetched quotes, but no matching 1X2 / O/U 2.5 / BTTS markets found."
                                )
                    c_cmp, c_mkt = st.columns([1.3, 1.0])
                    with c_cmp:
                        st.markdown("#### Venue-Split Comparison (Home at H vs Away at A)")
                        if verdict.get("comparison"):
                            st.dataframe(
                                pd.DataFrame(verdict["comparison"]),
                                use_container_width=True,
                                hide_index=True,
                            )
                    with c_mkt:
                        st.markdown("#### Forebet Multi-Market Edges")
                        if verdict.get("markets"):
                            st.dataframe(
                                pd.DataFrame(verdict["markets"]),
                                use_container_width=True,
                                hide_index=True,
                            )

                    if dc:
                        st.markdown(
                            "#### Venue-Split Dixon-Coles Projection (Shrunk for Small Samples)"
                        )
                        dc1, dc2, dc3, dc4 = st.columns(4)
                        dc1.metric(
                            "Venue xG (H / A)",
                            f"{dc['lambda_home']} – {dc['lambda_away']}",
                            f"Total {dc['total_xg']}",
                        )
                        dc2.metric(
                            "1X2 Fair %",
                            f"{dc['p_home']*100:.0f}% / {dc['p_draw']*100:.0f}% / {dc['p_away']*100:.0f}%",
                        )
                        dc3.metric(
                            "O/U 2.5 Fair %",
                            f"O {dc['p_over25']*100:.0f}% | U {dc['p_under25']*100:.0f}%",
                        )
                        dc4.metric(
                            "BTTS Fair %",
                            f"Y {dc['p_btts_yes']*100:.0f}% | N {dc['p_btts_no']*100:.0f}%",
                        )
                        sc_line = " | ".join(
                            f"**{sc}** ({pct}%)" for sc, pct in dc["top_scorelines"]
                        )
                        st.caption(f"Top 5 Exact Scorelines: {sc_line}")

                    # Normalized 5-driver visual comparison (Home at H vs Away at A)
                    if dc:
                        h_poss = float(getattr(home_st, "possession_pct", 50.0) or 50.0)
                        a_poss = float(getattr(away_st, "possession_pct", 50.0) or 50.0)
                        chart_df = pd.DataFrame(
                            {
                                "Driver": ["GF/gm (×20)", "GA/gm (×20)", "Possession %"],
                                "Home (at H)": [
                                    round(float(home_st.gf_per_game or 0.0) * 20, 1),
                                    round(float(home_st.ga_per_game or 0.0) * 20, 1),
                                    round(h_poss, 1),
                                ],
                                "Away (at A)": [
                                    round(float(away_st.gf_per_game or 0.0) * 20, 1),
                                    round(float(away_st.ga_per_game or 0.0) * 20, 1),
                                    round(a_poss, 1),
                                ],
                            }
                        ).set_index("Driver")
                        st.markdown("#### Core Profile Comparison (Home at H vs Away at A)")
                        st.bar_chart(chart_df, horizontal=True)


    logged_tcs = load_tactical_checks(limit=100)
    if logged_tcs:
        with st.expander(f"Logged Tactical Checks ({len(logged_tcs)} saved in SQLite)"):
            st.dataframe(
                pd.DataFrame(logged_tcs)[
                    [
                        "logged_at",
                        "match_label",
                        "brief_action",
                        "script",
                        "home_profile",
                        "away_profile",
                        "best_angle",
                        "lambda_home",
                        "lambda_away",
                        "dc_p_over25",
                        "dc_p_btts_yes",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )