import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any, Literal, Optional

from booker.sportradar_client import SportradarGismoClient, resolve_event_id
from data.fetcher import FootballDataFetcher
from models.domain import LegAudit, Pick, Slip

GradeStatus = Literal["WON", "LOST", "VOID"]


def _normalize_team(name: str) -> str:
    text = name.lower().strip()
    text = re.sub(r"\butd\b", "united", text)
    text = re.sub(r"\b(fc|afc|sc|cf|fk|ac|as|rcd|sl|ud|cd|ca|de|club)\b", "", text)
    return " ".join(text.split())


def _extract_goal_line(pick: Pick) -> float:
    for text in (pick.specifier or "", pick.outcome):
        match = re.search(r"(\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1))
    raise ValueError(f"Could not parse goal line from {pick.market} / {pick.outcome}")


def grade_pick(pick: Pick, home_goals: int, away_goals: int) -> tuple[GradeStatus, str]:
    """Grades a single Pick against a final score. Returns (status, auto_note)."""
    market = pick.market.strip().lower()
    outcome = pick.outcome.strip().lower()
    total_goals = home_goals + away_goals

    if "1x2" in market:
        if outcome == "home":
            won = home_goals > away_goals
        elif outcome == "away":
            won = away_goals > home_goals
        elif outcome == "draw":
            won = home_goals == away_goals
        else:
            return "VOID", f"Unsupported 1X2 outcome '{pick.outcome}'."

        note = ""
        if not won and "2up" in market:
            note = "Verify if favored team led by 2 goals for 2UP early payout."
        return ("WON" if won else "LOST"), note

    if market == "double chance":
        if outcome == "home or draw":
            won = home_goals >= away_goals
        elif outcome == "draw or away":
            won = away_goals >= home_goals
        elif outcome == "home or away":
            won = home_goals != away_goals
        else:
            return "VOID", f"Unsupported DC outcome '{pick.outcome}'."
        return ("WON" if won else "LOST"), ""

    if "over/under" in market:
        line = _extract_goal_line(pick)
        if "over" in outcome:
            return ("WON" if total_goals > line else "LOST"), ""
        if "under" in outcome:
            return ("WON" if total_goals < line else "LOST"), ""
        return "VOID", f"Unsupported Over/Under outcome '{pick.outcome}'."

    if market == "draw no bet":
        if home_goals == away_goals:
            return "VOID", "Draw refunded (DNB)."
        won = (outcome == "home" and home_goals > away_goals) or (
            outcome == "away" and away_goals > home_goals
        )
        return ("WON" if won else "LOST"), ""

    return "VOID", f"Unrecognized market '{pick.market}'."


def grade_pick_from_score(pick: Pick, home_goals: int, away_goals: int) -> GradeStatus:
    """Convenience wrapper returning only the WON/LOST/VOID status."""
    status, _ = grade_pick(pick, home_goals, away_goals)
    return status


def match_pick_to_finished_game(
    pick: Pick, finished_matches: list[dict[str, Any]], threshold: float = 0.62
) -> Optional[dict[str, Any]]:
    """Fuzzy-matches a Pick against football-data.org FINISHED matches."""
    target_h = _normalize_team(pick.home)
    target_a = _normalize_team(pick.away)

    best_match: Optional[dict[str, Any]] = None
    best_score = 0.0

    for m in finished_matches:
        h_obj = m.get("homeTeam", {})
        a_obj = m.get("awayTeam", {})
        h_names = [n for n in (h_obj.get("shortName"), h_obj.get("name")) if n]
        a_names = [n for n in (a_obj.get("shortName"), a_obj.get("name")) if n]
        if not h_names or not a_names:
            continue

        h_score = max(SequenceMatcher(None, target_h, _normalize_team(n)).ratio() for n in h_names)
        a_score = max(SequenceMatcher(None, target_a, _normalize_team(n)).ratio() for n in a_names)
        avg_score = (h_score + a_score) / 2

        if avg_score > best_score:
            best_score = avg_score
            best_match = m

    if best_match is None or best_score < threshold:
        return None
    return best_match


def _slip_date_window(slip: Slip) -> tuple[str, str]:
    """Returns a v4-safe (dateFrom, dateTo) window (<= 9 days) covering the slip's matches."""
    dates: list[date] = []
    try:
        dates.append(datetime.fromisoformat(slip.created_at.replace("Z", "+00:00")).date())
    except ValueError:
        dates.append(date.today())

    for pick in slip.picks:
        if pick.kickoff:
            try:
                dates.append(datetime.fromisoformat(pick.kickoff.replace("Z", "+00:00")).date())
            except ValueError:
                pass

    start = min(dates) - timedelta(days=1)
    end = min(max(dates) + timedelta(days=3), start + timedelta(days=9))
    return start.isoformat(), end.isoformat()


def _build_audit_entry(
    pick: Pick,
    prior: Optional[LegAudit],
    final_score: str,
    status: Literal["WON", "LOST", "VOID", "PENDING"],
    notes: str,
    event_id: Optional[str] = None,
) -> LegAudit:
    kwargs: dict[str, Any] = {
        "home": pick.home,
        "away": pick.away,
        "market": pick.market,
        "outcome": pick.outcome,
        "final_score": final_score,
        "status": status,
        "rule_tag": prior.rule_tag if prior else "",
        "notes": notes,
    }
    if "specifier" in LegAudit.model_fields:
        kwargs["specifier"] = pick.specifier
    if "event_id" in LegAudit.model_fields:
        kwargs["event_id"] = event_id or getattr(pick, "event_id", None)
    return LegAudit(**kwargs)

def _merge_notes(prior: Optional[LegAudit], auto_note: str) -> str:
    if prior and prior.notes and not prior.notes.startswith("Awaiting FT score"):
        return prior.notes
    return auto_note

def score_slip(
    slip: Slip,
    fetcher: Optional[FootballDataFetcher],
    force_refresh: bool = True,
    sr_client: Optional[SportradarGismoClient] = None,
    progress_callback: Optional[Any] = None,
) -> Slip:
    """Fetches final scores from football-data.org (with Sportradar Gismo fallback) to grade a Slip."""
    finished_matches: list[dict[str, Any]] = []
    if fetcher is not None:
        try:
            date_from, date_to = _slip_date_window(slip)
            finished_matches = fetcher.fetch_finished_matches_by_date_range(
                date_from, date_to, force_refresh=force_refresh
            )
        except Exception:
            finished_matches = []

    existing_by_pair = {
        (a.home.lower(), a.away.lower()): a for a in slip.audits
    }
    updated_audits: list[LegAudit] = []
    active_sr: Optional[SportradarGismoClient] = sr_client
    total_picks = max(1, len(slip.picks))

    for idx, pick in enumerate(slip.picks):
        if callable(progress_callback):
            progress_callback(idx, total_picks, f"{pick.home} vs {pick.away}")

        prior = existing_by_pair.get((pick.home.lower(), pick.away.lower()))
        matched = match_pick_to_finished_game(pick, finished_matches) if finished_matches else None

        # 1. Primary grading via football-data.org (12 major leagues)
        if matched is not None:
            ft = matched.get("score", {}).get("fullTime", {})
            hg, ag = ft.get("home"), ft.get("away")
            if isinstance(hg, int) and isinstance(ag, int):
                status, auto_note = grade_pick(pick, hg, ag)
                updated_audits.append(
                    _build_audit_entry(
                        pick,
                        prior,
                        final_score=f"{hg}-{ag}",
                        status=status,
                        notes=(prior.notes if prior and prior.notes else auto_note),
                    )
                )
                continue

        # 2. Preserve manual grade if previously entered
        if prior is not None and prior.status != "PENDING":
            updated_audits.append(prior)
            continue

        # 3. Secondary-league fallback via Sportradar Gismo
        resolved_eid: Optional[str] = getattr(pick, "event_id", None) or resolve_event_id(
            pick.home, pick.away
        )
        if resolved_eid:
            if active_sr is None:
                active_sr = SportradarGismoClient()
            slip_date = (
                pick.kickoff[:10]
                if pick.kickoff
                else (slip.created_at[:10] if slip.created_at else date.today().isoformat())
            )
            try:
                sr_res = active_sr.fetch_match_result(
                    resolved_eid, slip_date, force_refresh=force_refresh
                )
            except Exception:
                sr_res = None

            if sr_res is not None:
                hg, ag, state = sr_res
                if "event_id" in type(pick).model_fields and not getattr(pick, "event_id", None):
                    pick.event_id = resolved_eid

                if state == "VOID":
                    updated_audits.append(
                        _build_audit_entry(
                            pick,
                            prior,
                            final_score="VOID",
                            status="VOID",
                            notes=(
                                prior.notes
                                if prior and prior.notes
                                else "Match cancelled/walkover (Sportradar)."
                            ),
                            event_id=resolved_eid,
                        )
                    )
                    continue

                if state == "ENDED" and isinstance(hg, int) and isinstance(ag, int):
                    status, auto_note = grade_pick(pick, hg, ag)
                    updated_audits.append(
                        _build_audit_entry(
                            pick,
                            prior,
                            final_score=f"{hg}-{ag}",
                            status=status,
                            notes=(prior.notes if prior and prior.notes else auto_note),
                            event_id=resolved_eid,
                        )
                    )
                    continue

        # 4. Otherwise keep PENDING
        updated_audits.append(
            _build_audit_entry(
                pick,
                prior,
                final_score=prior.final_score if prior else "—",
                status="PENDING",
                notes=prior.notes if prior else "Awaiting FT score.",
                event_id=resolved_eid,
            )
        )

    if callable(progress_callback):
        progress_callback(total_picks, total_picks, "Done")

    return slip.model_copy(update={"audits": updated_audits})


def compute_post_mortem_stats(slips: list[Slip]) -> dict[str, Any]:
    """Aggregates overall leg hit rate, slip win rate, market hit rate, and rule hit rate."""
    won = lost = void = pending = 0
    slips_settled = slips_won = 0

    market_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"won": 0, "lost": 0})
    rule_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"won": 0, "lost": 0})
    failure_tags: dict[str, int] = defaultdict(int)

    for slip in slips:
        if not slip.audits:
            pending += len(slip.picks)
            continue

        pick_by_pair = {(p.home.lower(), p.away.lower()): p for p in slip.picks}
        slip_statuses: list[str] = []

        for audit in slip.audits:
            slip_statuses.append(audit.status)
            pick = pick_by_pair.get((audit.home.lower(), audit.away.lower()))
            market_label = audit.market or (pick.market if pick else "Unknown")

            if audit.status == "WON":
                won += 1
                market_counts[market_label]["won"] += 1
                if pick:
                    for rule_id in pick.rules_checked:
                        rule_counts[rule_id]["won"] += 1
            elif audit.status == "LOST":
                lost += 1
                market_counts[market_label]["lost"] += 1
                if pick:
                    for rule_id in pick.rules_checked:
                        rule_counts[rule_id]["lost"] += 1
                tag = audit.rule_tag.strip() or "UNTAGGED_LOSS"
                failure_tags[tag] += 1
            elif audit.status == "VOID":
                void += 1
            else:
                pending += 1

        if slip_statuses and all(s != "PENDING" for s in slip_statuses):
            slips_settled += 1
            if any(s == "WON" for s in slip_statuses) and all(
                s in ("WON", "VOID") for s in slip_statuses
            ):
                slips_won += 1

    settled = won + lost
    overall_rate = round((won / settled) * 100, 1) if settled else 0.0

    market_rows = []
    for market_name, c in sorted(market_counts.items()):
        m_settled = c["won"] + c["lost"]
        market_rows.append(
            {
                "Market": market_name,
                "Settled": m_settled,
                "Won": c["won"],
                "Lost": c["lost"],
                "Hit Rate %": round((c["won"] / m_settled) * 100, 1) if m_settled else 0.0,
            }
        )

    rule_rows = []
    for rule_id, c in sorted(rule_counts.items()):
        r_settled = c["won"] + c["lost"]
        rule_rows.append(
            {
                "Rule": rule_id,
                "Settled": r_settled,
                "Won": c["won"],
                "Lost": c["lost"],
                "Hit Rate %": round((c["won"] / r_settled) * 100, 1) if r_settled else 0.0,
            }
        )

    failure_rows = [
        {"Post-Mortem Rule Tag": tag, "Losses": count}
        for tag, count in sorted(failure_tags.items(), key=lambda kv: kv[1], reverse=True)
    ]

    return {
        "won": won,
        "lost": lost,
        "void": void,
        "pending": pending,
        "settled": settled,
        "overall_hit_rate": overall_rate,
        "slips_settled": slips_settled,
        "slips_won": slips_won,
        "by_market": market_rows,
        "by_rule": rule_rows,
        "failure_tags": failure_rows,
    }