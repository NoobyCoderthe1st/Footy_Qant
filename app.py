import json
import os
from datetime import date, datetime, timezone
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Literal, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from booker.odds_auditor import AuditedLeg, run_hostile_audit
from booker.sportradar_client import SportradarGismoClient, resolve_event_id
from data.availability_client import FotMobAvailabilityClient
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.storage import load_slips, update_slip_by_id
from engine.ai_scout import AIScout
from engine.post_mortem import compute_post_mortem_stats, score_slip
from engine.quant_model import (
    _selection_model_prob,
    analyze_match_flow,
    build_5x_verdict_slip,
    propose_frontier_selection,
)
from engine.slip_builder import book_audited_legs, export_picks_json
from models.domain import (
    AbsenceStatus,
    Fixture,
    FormChar,
    LegAudit,
    PlayerAbsence,
    PlayerPosition,
    Selection,
    TeamMetrics,
)

load_dotenv(override=False)

st.set_page_config(page_title="Footy Quant & Booker", layout="wide")
st.title("Footy Quant Engine — 24-Rule Auditor & Booker")

for key, default in {
    "approved_legs": [],
    "rejected_legs": [],
    "last_booking_code": None,
    "availability_logs": {},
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
) -> Selection:
    """Enriches via football-data.org / Sportradar Gismo, then attaches ESPN/Sportradar & AIScout availability."""
    home_name = item["home"]
    away_name = item["away"]
    fixture: Optional[Fixture] = None

    # 1. Try football-data.org (12 major leagues)
    if fetcher is not None and raw_v4_matches:
        target_h = home_name.lower().strip()
        target_a = away_name.lower().strip()
        for raw in raw_v4_matches:
            h_obj = raw.get("homeTeam", {})
            a_obj = raw.get("awayTeam", {})
            h_cands = [n.lower() for n in (h_obj.get("shortName"), h_obj.get("name")) if n]
            a_cands = [n.lower() for n in (a_obj.get("shortName"), a_obj.get("name")) if n]
            if not h_cands or not a_cands:
                continue
            h_sim = max(SequenceMatcher(None, target_h, c).ratio() for c in h_cands)
            a_sim = max(SequenceMatcher(None, target_a, c).ratio() for c in a_cands)
            if (h_sim + a_sim) / 2 >= 0.65:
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

    # 3. Last-resort neutral metrics if fixture is unlisted on both feeds
    if fixture is None:
        market = item["market"]
        outcome = item["outcome"]
        win_streak: list[FormChar] = ["W", "W", "W", "W", "W"]
        neutral_form: list[FormChar] = ["W", "D", "W", "D", "W"]
        weak_form: list[FormChar] = ["L", "D", "L", "W", "L"]

        if market == "1X2 - 2UP" and outcome == "Home":
            h_metrics = TeamMetrics(name=home_name, rank=1, last_5=win_streak)
            a_metrics = TeamMetrics(name=away_name, rank=14, last_5=weak_form)
        elif market == "1X2 - 2UP" and outcome == "Away":
            h_metrics = TeamMetrics(name=home_name, rank=14, last_5=weak_form)
            a_metrics = TeamMetrics(name=away_name, rank=1, last_5=win_streak)
        else:
            h_metrics = TeamMetrics(name=home_name, rank=6, last_5=neutral_form)
            a_metrics = TeamMetrics(name=away_name, rank=10, last_5=neutral_form)

        fixture = Fixture(
            fixture_id=f"manual_{idx}",
            league=item.get("league", "Manual Slate"),
            league_tier=int(item.get("league_tier", 1)),
            league_size=20,
            kickoff=now_utc,
            home=h_metrics,
            away=a_metrics,
        )

    # 4. Deterministic ESPN/Sportradar availability + optional AIScout synthesis with telemetry
    fm_status = "Skipped"
    if avail_client is not None:
        try:
            fixture = avail_client.enrich_fixture_availability(fixture, date_str)
            fm_status = avail_client.last_status
        except Exception as exc:
            fm_status = f"Error: {exc}"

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

    verdict = build_5x_verdict_slip(approved, target_odds=target_odds)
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

    st.subheader("Proof-of-Work Table (Dixon-Coles Flow & +EV Audit)")
    if chosen:
        rows = []
        for leg in chosen:
            sel = leg.report.selection
            f = sel.fixture
            is_manual = f.fixture_id.startswith("manual_")
            flow = verdict.analyses.get(f.fixture_id) or analyze_match_flow(f)
            p_model = _selection_model_prob(flow, sel)
            leg_ev = (p_model * float(sel.odds) - 1.0) if sel.odds else 0.0

            rows.append(
                {
                    "Match": f"{f.home.name} vs {f.away.name}",
                    "League": f.league,
                    "Availability": _format_availability_badge(f),
                    "Ranks": "Manual" if is_manual else f"{f.home.rank} vs {f.away.rank}",
                    "Lineup": f"{f.home.lineup_status}/{f.away.lineup_status}",
                    "Match Flow": f"{flow.script} ({flow.lambda_home}–{flow.lambda_away} Est. xG)",
                    "Top Scorelines": flow.top_scorelines or "—",
                    "Market": sel.market,
                    "Pick": sel.outcome,
                    "Model Prob": f"{p_model:.0%}",
                    "Live Odds": str(sel.odds or "—"),
                    "Edge (EV)": f"{leg_ev:+.1%}",
                    "Scout / Rationale": flow.script_rationale,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if approved:
        with st.expander("Availability & AI Scout Diagnostics (Full Unclipped Logs)", expanded=True):
            avail_logs = st.session_state.get("availability_logs", {})
            for leg in approved:
                fx = leg.report.selection.fixture
                flow = verdict.analyses.get(fx.fixture_id) or analyze_match_flow(fx)
                log_entry = avail_logs.get(fx.fixture_id, {})
                st.markdown(
                    f"**{fx.home.name} vs {fx.away.name}** — "
                    f"Feed: `{log_entry.get('fotmob', 'N/A')}` | "
                    f"AI Scout: `{log_entry.get('ai_scout', 'N/A')}`  \n"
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
            for leg in extra_approved:
                sel = leg.report.selection
                f = sel.fixture
                flow = verdict.analyses.get(f.fixture_id) or analyze_match_flow(f)
                p_model = _selection_model_prob(flow, sel)
                leg_ev = (p_model * float(sel.odds) - 1.0) if sel.odds else 0.0
                extra_rows.append(
                    {
                        "Match": f"{f.home.name} vs {f.away.name}",
                        "League": f.league,
                        "Availability": _format_availability_badge(f),
                        "Market": sel.market,
                        "Pick": sel.outcome,
                        "Model Prob": f"{p_model:.0%}",
                        "Live Odds": str(sel.odds or "—"),
                        "Edge (EV)": f"{leg_ev:+.1%}",
                        "Scout / Rationale": flow.script_rationale,
                    }
                )
            st.dataframe(pd.DataFrame(extra_rows), use_container_width=True, hide_index=True)

    bookable_legs = chosen if chosen else approved
    if bookable_legs:
        if not verdict.possible_today:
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
                code = book_audited_legs(legs_to_book, save_history=True)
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

    st.divider()
    st.subheader("API Key Status")
    fd_ready = bool(os.getenv("FOOTBALL_DATA_KEY") or os.getenv("FOOTBALL_DATA_API_TOKEN"))
    gemini_ready = bool(os.getenv("GEMINI_API_KEY"))
    st.write(f"football-data.org: {'Connected' if fd_ready else 'Missing key'}")
    st.write(f"Gemini AI Scout: {'Connected' if gemini_ready else 'Missing key'}")


tab_auto, tab_json, tab_history, tab_pm = st.tabs(
    ["Auto-Scout Pipeline", "Paste JSON & Live Audit", "Slip History", "Post-Mortem Scorer"]
)

# --- TAB 1: FULL AUTO-SCOUT PIPELINE ---
with tab_auto:
    st.caption(
        "Pulls live 2026 fixtures, standings, and H2H from football-data.org (12 major competitions), "
        "Sportradar Gismo, and ESPN Soccer API, enriches ESPN/Sportradar injuries & lineups, "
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
        date_str = selected_date.isoformat()
        try:
            fetcher = FootballDataFetcher()
            avail_client = FotMobAvailabilityClient()
            scout = AIScout() if use_ai_scout else None
            now_utc = datetime.now(timezone.utc)
            fixtures: list[Fixture] = []
            v4_count = 0
            sr_count = 0
            espn_count = 0
            sr_warning: Optional[str] = None
            espn_warning: Optional[str] = None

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
                        fx = fetcher.build_fixture(raw, date_str)
                        if fx is not None:
                            fixtures.append(fx)
                    v4_count = len(fixtures)
                except Exception:
                    v4_count = 0

            if len(fixtures) < max_fixtures:
                remaining = max_fixtures - len(fixtures)
                with st.spinner(f"Scanning secondary leagues (Sportradar Gismo) for {date_str}..."):
                    try:
                        sr_auto = SportradarGismoClient()
                        sr_fixtures = sr_auto.fetch_daily_fixtures(date_str, max_fixtures=remaining)
                        sr_warning = sr_auto.last_discovery_error
                        existing_pairs = {
                            (f.home.name.lower().strip(), f.away.name.lower().strip())
                            for f in fixtures
                        }
                        for fx in sr_fixtures:
                            pair = (fx.home.name.lower().strip(), fx.away.name.lower().strip())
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
                        existing_pairs = {
                            (f.home.name.lower().strip(), f.away.name.lower().strip())
                            for f in fixtures
                        }
                        for fx in espn_fixtures:
                            pair = (fx.home.name.lower().strip(), fx.away.name.lower().strip())
                            if pair not in existing_pairs:
                                fixtures.append(fx)
                                existing_pairs.add(pair)
                        espn_count = len(fixtures) - before_espn
                    except Exception as exc:
                        espn_warning = str(exc)

            st.caption(
                f"Feed Scan ({date_str}): football-data.org = {v4_count} | "
                f"Sportradar = {sr_count} | ESPN = {espn_count} fixture(s)"
            )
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
                    text=f"Enriching availability & screening {len(fixtures)} fixtures...",
                )
                for idx, fixture in enumerate(fixtures):
                    try:
                        fixture = avail_client.enrich_fixture_availability(fixture, date_str)
                        fm_status = avail_client.last_status
                    except Exception as exc:
                        fm_status = f"Error: {exc}"

                    sel = propose_frontier_selection(fixture)
                    ai_status = "Skipped (non-candidate)"
                    if sel is not None:
                        if scout is not None:
                            try:
                                fixture, ai_summary = scout.enrich_fixture(fixture)
                                ai_status = ai_summary
                            except Exception as exc:
                                ai_status = f"Error: {exc}"
                            sel = propose_frontier_selection(fixture)
                        else:
                            ai_status = "Disabled"

                        if sel is not None:
                            candidates.append(sel)

                    avail_logs[fixture.fixture_id] = {
                        "match": f"{fixture.home.name} vs {fixture.away.name}",
                        "fotmob": fm_status,
                        "ai_scout": ai_status,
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

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

    _render_audit_results(
        st.session_state["approved_legs"],
        st.session_state["rejected_legs"],
        target_odds,
        key_prefix="auto",
    )

# --- TAB 2: PASTE JSON & LIVE HOSTILE AUDIT ---
with tab_json:
    st.caption(
        "Paste any picks.json array to pull live Football.com odds, enrich stats from football-data.org "
        "or Sportradar Gismo, check ESPN/Sportradar availability, enforce Rules 12/13/21, and generate a booking code."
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

            avail_client_json = FotMobAvailabilityClient()
            scout_json = AIScout() if use_ai_scout_json else None
            json_avail_logs: dict[str, dict[str, str]] = {}

            selections = [
                _build_manual_selection(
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
                )
                for i, item in enumerate(items)
            ]
            st.session_state["availability_logs"] = json_avail_logs

            with st.spinner(f"Pulling live Football.com odds for {len(selections)} legs..."):
                approved, rejected = run_hostile_audit(selections, delay=delay_sec)
                st.session_state["approved_legs"] = approved
                st.session_state["rejected_legs"] = rejected
        except Exception as exc:
            st.error(f"JSON Audit error: {exc}")

    _render_audit_results(
        st.session_state["approved_legs"],
        st.session_state["rejected_legs"],
        target_odds,
        key_prefix="json",
    )

# --- TAB 3: SLIP HISTORY ---
with tab_history:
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

# --- TAB 4: AUTOMATED POST-MORTEM SCORER ---
with tab_pm:
    st.caption(
        "Fetches full-time scores from football-data.org (with Sportradar Gismo and ESPN Soccer API fallbacks) "
        "for your saved slips, grades every leg WON/LOST/VOID, and tracks hit rates by market and rule."
    )
    slips = load_slips()

    if not slips:
        st.info("No saved slips found in data/slips_history.json yet.")
    else:
        if st.button("Fetch Final Scores & Grade Saved Slips", type="primary", key="pm_grade_all"):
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

                prog_bar.empty()
                for k in list(st.session_state.keys()):
                    if isinstance(k, str) and k.startswith(("pm_score_", "pm_status_", "pm_notes_")):
                        del st.session_state[k]
                st.success("All saved slips updated with latest full-time scores.")
                st.rerun()
            except Exception as exc:
                st.error(f"Post-mortem fetch error: {exc}")

        stats = compute_post_mortem_stats(slips)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Leg Hit Rate", f"{stats['overall_hit_rate']}%")
        m2.metric("Legs Won", stats["won"])
        m3.metric("Legs Lost", stats["lost"])
        m4.metric("Pending", stats["pending"])
        m5.metric("Full Slips Won", f"{stats['slips_won']} / {stats['slips_settled']}")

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

                if st.button("Save Leg Audit", key=f"pm_save_{slip.id}_{sel_idx}"):
                    audits[sel_idx] = LegAudit(
                        home=chosen_audit.home,
                        away=chosen_audit.away,
                        market=chosen_audit.market,
                        outcome=chosen_audit.outcome,
                        final_score=new_score,
                        status=new_status,
                        rule_tag=new_tag,
                        notes=new_notes,
                    )
                    update_slip_by_id(slip.id, slip.model_copy(update={"audits": audits}))
                    st.success("Leg audit saved.")
                    st.rerun()