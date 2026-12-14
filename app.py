import json
import os
from datetime import date, datetime, timezone
from decimal import Decimal

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from data.storage import load_slips, update_slip_by_id
from engine.post_mortem import compute_post_mortem_stats, score_slip
from models.domain import Fixture, LegAudit, Selection, TeamMetrics
from booker.odds_auditor import AuditedLeg, run_hostile_audit
from data.fetcher import FootballDataFetcher
from data.storage import load_slips
from engine.ai_scout import AIScout, propose_selection
from engine.slip_builder import (
    book_audited_legs,
    build_target_slip,
    export_picks_json,
)
from models.domain import Fixture, Selection, TeamMetrics

load_dotenv(override=False)

st.set_page_config(page_title="Footy Quant & Booker", layout="wide")
st.title("Footy Quant Engine — 24-Rule Auditor & Booker")

for key, default in {
    "approved_legs": [],
    "rejected_legs": [],
    "last_booking_code": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _render_audit_results(
    approved: list[AuditedLeg],
    rejected: list[AuditedLeg],
    target_odds: Decimal,
    key_prefix: str,
) -> None:
    if not approved and not rejected:
        return

    chosen, final_odds, portfolio_checks = build_target_slip(approved, target_odds)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Approved Legs", len(approved))
    col2.metric("Vetoed / Skipped", len(rejected))
    col3.metric("Selected for Slip", len(chosen))
    col4.metric("Slip Total Odds", f"{final_odds}")

    st.subheader("Proof-of-Work Table (Selected Slip)")
    if chosen:
        rows = []
        for leg in chosen:
            sel = leg.report.selection
            f = sel.fixture
            rows.append(
                {
                    "Match": f"{f.home.name} vs {f.away.name}",
                    "League": f.league,
                    "Ranks": f"{f.home.rank} vs {f.away.rank}",
                    "Home L5": "-".join(f.home.last_5),
                    "Away L5": "-".join(f.away.last_5),
                    "H2H Draw %": f"{f.h2h_draw_rate:.0%}",
                    "O1.5 Rate": (
                        f"{((f.home.over_15_rate_last_5 + f.away.over_15_rate_last_5) / 2):.0%}"
                        if f.home.over_15_rate_last_5 is not None
                        and f.away.over_15_rate_last_5 is not None
                        else "—"
                    ),
                    "Goals/Gm": (
                        f"{((f.home.avg_total_goals_last_5 + f.away.avg_total_goals_last_5) / 2):.2f}"
                        if f.home.avg_total_goals_last_5 is not None
                        and f.away.avg_total_goals_last_5 is not None
                        else "—"
                    ),
                    "Market": sel.market,
                    "Pick": sel.outcome,
                    "Live Odds": str(sel.odds or "—"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for check in portfolio_checks:
            if check.passed:
                st.success(f"{check.rule_id}: {check.reason}")
            else:
                st.warning(f"{check.rule_id}: {check.reason}")

        c_book, c_json = st.columns(2)
        if c_book.button("Generate Football.com Booking Code", type="primary",key=f"{key_prefix}_book_btn",):
            try:
                export_picks_json(chosen, "picks.json")
                code = book_audited_legs(chosen, save_history=True)
                st.session_state["last_booking_code"] = code
            except Exception as exc:
                st.error(f"Booking error: {exc}")

        if st.session_state["last_booking_code"]:
            st.success(f"Live Booking Code: **{st.session_state['last_booking_code']}**")

        with c_json.expander("Preview picks.json"):
            st.code(
                json.dumps([leg.report.selection.to_booker_dict() for leg in chosen], indent=2),
                language="json",
            )
    else:
        st.warning("No approved legs survived to build a slip.")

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
        "Target Total Odds", min_value=1.5, max_value=500.0, value=20.0, step=1.0
    )
    target_odds = Decimal(str(target_odds_val))
    delay_sec = st.slider("Football.com Request Delay (s)", 0.2, 2.0, 0.5, 0.1)

    st.divider()
    st.subheader("API Key Status")
    fd_ready = bool(os.getenv("FOOTBALL_DATA_KEY") or os.getenv("FOOTBALL_DATA_API_TOKEN"))
    gemini_ready = bool(os.getenv("GEMINI_API_KEY"))
    st.write(f"football-data.org: {'Connected' if fd_ready else 'Missing key'}")
    st.write(f"Gemini AI Scout: {'Connected' if gemini_ready else 'Missing key'}")


tab_auto, tab_json, tab_history = st.tabs(
    ["Auto-Scout Pipeline", "Paste JSON & Live Audit", "Slip History"]
)

# --- TAB 1: FULL AUTO-SCOUT PIPELINE ---
with tab_auto:
    st.caption(
        "Pulls live 2026 fixtures, standings, and H2H from football-data.org (12 major competitions, "
        "cached daily), runs the 24 Veteran Rules, and audits live Football.com odds."
    )
    c1, c2, c3 = st.columns(3)
    selected_date = c1.date_input("Match Date", value=date.today())
    max_fixtures = c2.slider("Max Fixtures to Inspect", 5, 30, 15)
    use_ai_scout = c3.checkbox("Enable Gemini AI Scout (Injuries/Fatigue)", value=False)

    if st.button("Run Full Pipeline", type="primary"):
        st.session_state["last_booking_code"] = None
        date_str = selected_date.isoformat()
        try:
            fetcher = FootballDataFetcher()
            scout = AIScout() if use_ai_scout else None
            now_utc = datetime.now(timezone.utc)

            with st.spinner(f"Fetching football-data.org matches for {date_str}..."):
                raw_matches = fetcher.fetch_raw_fixtures(date_str)
                upcoming = [
                    r for r in raw_matches
                    if r.get("status") in ("SCHEDULED", "TIMED")
                    and datetime.fromisoformat(r["utcDate"].replace("Z", "+00:00")) > now_utc
                ][:max_fixtures]

            if not upcoming:
                st.info(
                    f"No upcoming matches found across football-data.org's 12 free competitions for {date_str}. "
                    "Try tomorrow's date or use Tab 2 (Paste JSON & Live Audit) for secondary leagues."
                )
            else:
                candidates: list[Selection] = []
                progress = st.progress(0.0, text="Building Fixture models & H2H...")
                for idx, raw in enumerate(upcoming):
                    fixture = fetcher.build_fixture(raw, date_str)
                    if fixture is not None:
                        if scout is not None:
                            fixture, _ = scout.enrich_fixture(fixture)
                        sel = propose_selection(fixture)
                        if sel is not None:
                            candidates.append(sel)
                    progress.progress((idx + 1) / len(upcoming))

                with st.spinner(f"Auditing {len(candidates)} candidates against live Football.com odds..."):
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
        "Paste any picks.json array to pull live Football.com odds, enforce Rules 12/13/21, "
        "build your target odds, and generate a booking code immediately."
    )
    raw_json = st.text_area("Paste picks.json array", height=240, placeholder='[{"home": "Atalanta", ...}]')

    if st.button("Run Live Odds Audit on JSON", type="primary"):
        st.session_state["last_booking_code"] = None
        try:
            items = json.loads(raw_json)
            if not isinstance(items, list) or not items:
                raise ValueError("Input must be a non-empty JSON array.")

            selections: list[Selection] = []
            now_utc = datetime.now(timezone.utc)
            for i, item in enumerate(items):
                fixture = Fixture(
                    fixture_id=f"manual_{i}",
                    league=item.get("league", "Manual Slate"),
                    league_tier=int(item.get("league_tier", 1)),
                    league_size=20,
                    kickoff=now_utc,
                    home=TeamMetrics(name=item["home"], rank=5, last_5=["W", "D", "W", "L", "W"]),
                    away=TeamMetrics(name=item["away"], rank=12, last_5=["L", "D", "L", "W", "L"]),
                )
                sel = Selection.model_validate(
                    {
                        "fixture": fixture,
                        "market": item["market"],
                        "outcome": item["outcome"],
                        "specifier": item.get("specifier"),
                    }
                )
                selections.append(sel)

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


tab_auto, tab_json, tab_history, tab_pm = st.tabs(
    ["Auto-Scout Pipeline", "Paste JSON & Live Audit", "Slip History", "Post-Mortem Scorer"]
)

# --- TAB 4: AUTOMATED POST-MORTEM SCORER ---
with tab_pm:
    st.caption(
        "Fetches full-time scores from football-data.org for your saved slips, grades every leg "
        "WON/LOST/VOID, and tracks hit rates by market and rule."
    )
    slips = load_slips()

    if not slips:
        st.info("No saved slips found in data/slips_history.json yet.")
    else:
        if st.button("Fetch Final Scores & Grade Saved Slips", type="primary", key="pm_grade_all"):
            try:
                fetcher = FootballDataFetcher()
                with st.spinner(f"Fetching finished scores for {len(slips)} slip(s)..."):
                    for slip in slips:
                        scored = score_slip(slip, fetcher, force_refresh=True)
                        update_slip_by_id(slip.id, scored)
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

                # Manual score / rule-tag editor (useful for secondary leagues & 2UP early payouts)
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
                status_opts: list[str] = ["WON", "LOST", "VOID", "PENDING"]
                new_status = e2.selectbox(
                    "Status",
                    status_opts,
                    index=status_opts.index(chosen_audit.status),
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
                    audits[sel_idx] = LegAudit.model_validate(
                        {
                            "home": chosen_audit.home,
                            "away": chosen_audit.away,
                            "market": chosen_audit.market,
                            "outcome": chosen_audit.outcome,
                            "final_score": new_score,
                            "status": new_status,
                            "rule_tag": new_tag,
                            "notes": new_notes,
                        }
                    )
                    update_slip_by_id(slip.id, slip.model_copy(update={"audits": audits}))
                    st.success("Leg audit saved.")
                    st.rerun()