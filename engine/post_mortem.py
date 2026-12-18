import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from curl_cffi import requests as cffi_requests

from booker.sportradar_client import SportradarGismoClient, resolve_event_id
from data.availability_client import (
    ESPN_SCOREBOARD_URL,
    _as_dict,
    _as_list,
    _clean_team_name,
    _team_similarity,
)
from data.cache import get_cached, set_cached
from data.fetcher import FootballDataFetcher
from data.storage import init_db, record_settlement
from models.domain import LegAudit, Pick, Slip
from utils.calibration import (
    brier_score,
    build_calibration_table,
    compute_clv,
    log_loss,
)
from utils.team_registry import canonical_pair_key, normalize_team_name, team_similarity

GradeStatus = Literal["WON", "LOST", "VOID"]

_ESPN_SCORE_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
_VOID_STATUSES = ("POSTPONED", "CANCELED", "CANCELLED", "ABANDONED")
_EXTRA_TIME_RE = re.compile(r"(?:^|[^A-Za-z])(AET|PEN|PENS)(?:$|[^A-Za-z])", re.IGNORECASE)


def _normalize_team(name: str) -> str:
    return normalize_team_name(name)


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
        if abs(total_goals - line) < 1e-9:
            return "VOID", f"Goal line push ({line:g})."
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


def match_teams_to_finished_game(
    home: str,
    away: str,
    finished_matches: list[dict[str, Any]],
    threshold: float = 0.62,
) -> Optional[dict[str, Any]]:
    """Fuzzy-matches a (home, away) pair against football-data.org FINISHED matches."""
    best_match: Optional[dict[str, Any]] = None
    best_score = 0.0

    for m in finished_matches:
        h_obj = m.get("homeTeam", {})
        a_obj = m.get("awayTeam", {})
        h_names = [n for n in (h_obj.get("shortName"), h_obj.get("name")) if n]
        a_names = [n for n in (a_obj.get("shortName"), a_obj.get("name")) if n]
        if not h_names or not a_names:
            continue

        h_score = max(team_similarity(home, n) for n in h_names)
        a_score = max(team_similarity(away, n) for n in a_names)
        if h_score < 0.55 or a_score < 0.55:
            continue
        avg_score = (h_score + a_score) / 2.0

        if avg_score > best_score:
            best_score = avg_score
            best_match = m

    if best_match is None or best_score < threshold:
        return None
    return best_match


def match_pick_to_finished_game(
    pick: Pick, finished_matches: list[dict[str, Any]], threshold: float = 0.62
) -> Optional[dict[str, Any]]:
    """Fuzzy-matches a Pick against football-data.org FINISHED matches."""
    return match_teams_to_finished_game(pick.home, pick.away, finished_matches, threshold=threshold)


def _parse_score_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip()
    return int(text) if text.isdigit() else None


def _candidate_dates(date_str: str) -> list[str]:
    """Checks match date first, then +/- 1 day to absorb UTC/WAT/JST boundary shifts."""
    try:
        base = date.fromisoformat(date_str[:10])
    except ValueError:
        return [date_str]
    return [
        base.isoformat(),
        (base - timedelta(days=1)).isoformat(),
        (base + timedelta(days=1)).isoformat(),
    ]


def _fetch_espn_scoreboard_scores(
    date_str: str,
    espn_cache: dict[str, list[dict[str, Any]]],
    league_slug: str = "all",
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    cache_id = f"{league_slug}:{date_str}"
    if cache_id in espn_cache:
        return espn_cache[cache_id]

    compact = date_str.replace("-", "")
    disk_key = f"espn_scores_{league_slug}_{compact}"
    if not force_refresh:
        cached = get_cached(date_str, disk_key)
        if isinstance(cached, list) and cached:
            cleaned = [x for x in cached if isinstance(x, dict)]
            espn_cache[cache_id] = cleaned
            return cleaned

    url = (
        ESPN_SCOREBOARD_URL
        if league_slug == "all"
        else f"{_ESPN_SCORE_BASE}/{league_slug}/scoreboard"
    )
    try:
        resp = cffi_requests.get(
            url,
            params={"dates": compact},
            headers={"Accept": "application/json"},
            impersonate="chrome",
            timeout=6,
        )
        if resp.status_code != 200:
            espn_cache[cache_id] = []
            return []
        payload = _as_dict(resp.json())
    except Exception:
        espn_cache[cache_id] = []
        return []

    entries: list[dict[str, Any]] = []
    for ev in _as_list(payload.get("events")):
        ev_dict = _as_dict(ev)
        comps = _as_list(ev_dict.get("competitions"))
        if not comps:
            continue
        comp0 = _as_dict(comps[0])
        competitors = _as_list(comp0.get("competitors"))
        if len(competitors) < 2:
            continue

        status_obj = _as_dict(comp0.get("status") or ev_dict.get("status"))
        status_type = _as_dict(status_obj.get("type"))
        status_name = str(status_type.get("name") or "").upper()
        completed = bool(status_type.get("completed"))
        detail = str(
            status_type.get("shortDetail") or status_type.get("description") or ""
        ).strip()

        home_name = away_name = ""
        home_score: Optional[int] = None
        away_score: Optional[int] = None
        for c in competitors:
            c_dict = _as_dict(c)
            t_obj = _as_dict(c_dict.get("team"))
            t_name = str(
                t_obj.get("displayName")
                or t_obj.get("shortDisplayName")
                or t_obj.get("name")
                or ""
            ).strip()
            score_val = _parse_score_int(c_dict.get("score"))
            if c_dict.get("homeAway") == "home":
                home_name, home_score = t_name, score_val
            elif c_dict.get("homeAway") == "away":
                away_name, away_score = t_name, score_val

        if home_name and away_name:
            entries.append(
                {
                    "event_id": str(ev_dict.get("id") or ""),
                    "home": home_name,
                    "away": away_name,
                    "home_score": home_score,
                    "away_score": away_score,
                    "completed": completed,
                    "status_name": status_name,
                    "detail": detail,
                }
            )

    if entries:
        set_cached(date_str, disk_key, entries)
    espn_cache[cache_id] = entries
    return entries


def fetch_espn_final_score(
    home: str,
    away: str,
    date_str: str,
    espn_cache: dict[str, list[dict[str, Any]]],
    league_slugs: tuple[str, ...] = ("all",),
    force_refresh: bool = False,
) -> Optional[dict[str, Any]]:
    """
    Returns {'home_score': Optional[int], 'away_score': Optional[int], 'state': 'FINAL'|'VOID', 'note': str}
    or None if no finished/void match was found on ESPN.
    """
    target_h = _clean_team_name(home)
    target_a = _clean_team_name(away)

    best_entry: Optional[dict[str, Any]] = None
    best_score = 0.0

    for d_str in _candidate_dates(date_str):
        for slug in league_slugs:
            for item in _fetch_espn_scoreboard_scores(
                d_str, espn_cache, league_slug=slug, force_refresh=force_refresh
            ):
                h_sim = _team_similarity(target_h, _clean_team_name(str(item.get("home") or "")))
                a_sim = _team_similarity(target_a, _clean_team_name(str(item.get("away") or "")))
                if h_sim < 0.55 or a_sim < 0.55:
                    continue
                score = (h_sim + a_sim) / 2.0
                if score > best_score:
                    best_score = score
                    best_entry = item
        if best_entry is not None and best_score >= 0.65:
            break

    if best_entry is None or best_score < 0.65:
        return None

    status_name = str(best_entry.get("status_name") or "")
    detail = str(best_entry.get("detail") or "")
    event_id = str(best_entry.get("event_id") or "")
    if any(tok in status_name for tok in _VOID_STATUSES):
        return {
            "home_score": None,
            "away_score": None,
            "state": "VOID",
            "note": f"ESPN #{event_id} ({detail or status_name})",
        }

    if not best_entry.get("completed"):
        return None

    hs, as_ = best_entry.get("home_score"), best_entry.get("away_score")
    if not isinstance(hs, int) or not isinstance(as_, int):
        return None

    note = f"ESPN #{event_id}"
    if _EXTRA_TIME_RE.search(f"{status_name} {detail}"):
        note += f" — verify 90m regulation score ({detail or status_name})"

    return {
        "home_score": hs,
        "away_score": as_,
        "state": "FINAL",
        "note": note,
    }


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
    for field_name in ("model_prob", "market_fair_prob", "closing_odds", "closing_fair_prob"):
        if field_name in LegAudit.model_fields:
            prior_val = getattr(prior, field_name, None) if prior else None
            pick_val = getattr(pick, field_name, None)
            kwargs[field_name] = prior_val if prior_val is not None else pick_val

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
    espn_cache: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> Slip:
    """
    Fetches final scores from football-data.org, falling back to Sportradar Gismo
    and ESPN's public Soccer API to grade a Slip.
    """
    finished_matches: list[dict[str, Any]] = []
    if fetcher is not None:
        try:
            date_from, date_to = _slip_date_window(slip)
            finished_matches = fetcher.fetch_finished_matches_by_date_range(
                date_from, date_to, force_refresh=force_refresh
            )
        except Exception:
            finished_matches = []

    existing_by_pair = {(a.home.lower(), a.away.lower()): a for a in slip.audits}
    updated_audits: list[LegAudit] = []
    active_sr: Optional[SportradarGismoClient] = sr_client
    local_espn_cache: dict[str, list[dict[str, Any]]] = (
        espn_cache if espn_cache is not None else {}
    )
    total_picks = max(1, len(slip.picks))

    for idx, pick in enumerate(slip.picks):
        if callable(progress_callback):
            progress_callback(idx, total_picks, f"{pick.home} vs {pick.away}")

        prior = existing_by_pair.get((pick.home.lower(), pick.away.lower()))
        matched = match_pick_to_finished_game(pick, finished_matches) if finished_matches else None

        # 1. Primary grading via football-data.org (12 major leagues)
        if matched is not None:
            ft = _as_dict(_as_dict(matched.get("score")).get("fullTime"))
            hg, ag = _extract_score_pair(ft)
            if isinstance(hg, int) and isinstance(ag, int):
                status, auto_note = grade_pick(pick, hg, ag)
                updated_audits.append(
                    _build_audit_entry(
                        pick,
                        prior,
                        final_score=f"{hg}-{ag}",
                        status=status,
                        notes=_merge_notes(prior, auto_note),
                    )
                )
                continue

        # 2. Preserve manual grade if previously entered
        if prior is not None and prior.status != "PENDING":
            updated_audits.append(prior)
            continue

        slip_date = (
            pick.kickoff[:10]
            if pick.kickoff
            else (slip.created_at[:10] if slip.created_at else date.today().isoformat())
        )

        # 3. Secondary-league fallback via Sportradar Gismo
        resolved_eid: Optional[str] = getattr(pick, "event_id", None) or resolve_event_id(
            pick.home, pick.away
        )
        if resolved_eid:
            if active_sr is None:
                active_sr = SportradarGismoClient()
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
                            notes=_merge_notes(prior, "Match cancelled/walkover (Sportradar)."),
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
                            notes=_merge_notes(prior, auto_note),
                            event_id=resolved_eid,
                        )
                    )
                    continue

        # 4. Secondary-league fallback via ESPN Soccer API (J.League, UWCL, etc.)
        try:
            espn_res = fetch_espn_final_score(
                pick.home,
                pick.away,
                slip_date,
                espn_cache=local_espn_cache,
                force_refresh=force_refresh,
            )
        except Exception:
            espn_res = None

        if espn_res is not None:
            espn_state = str(espn_res.get("state") or "")
            espn_note = str(espn_res.get("note") or "")
            if espn_state == "VOID":
                updated_audits.append(
                    _build_audit_entry(
                        pick,
                        prior,
                        final_score="VOID",
                        status="VOID",
                        notes=_merge_notes(prior, espn_note),
                        event_id=resolved_eid,
                    )
                )
                continue

            hg, ag = espn_res.get("home_score"), espn_res.get("away_score")
            if espn_state == "FINAL" and isinstance(hg, int) and isinstance(ag, int):
                status, auto_note = grade_pick(pick, hg, ag)
                combined_note = f"{auto_note} ({espn_note})" if auto_note else espn_note
                updated_audits.append(
                    _build_audit_entry(
                        pick,
                        prior,
                        final_score=f"{hg}-{ag}",
                        status=status,
                        notes=_merge_notes(prior, combined_note),
                        event_id=resolved_eid,
                    )
                )
                continue

        # 5. Otherwise keep PENDING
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
    """Aggregates hit rates alongside Brier Score, Log Loss, calibration buckets, and CLV."""
    won = lost = void = pending = 0
    slips_settled = slips_won = 0

    market_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"won": 0, "lost": 0})
    rule_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"won": 0, "lost": 0})
    failure_tags: dict[str, int] = defaultdict(int)
    cal_obs: list[tuple[float, int]] = []
    brier_vals: list[float] = []
    logloss_vals: list[float] = []
    clv_vals: list[float] = []
    clv_fair_count = 0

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

            p_model = (
                audit.model_prob
                if audit.model_prob is not None
                else (pick.model_prob if pick else None)
            )
            c_fair = (
                audit.closing_fair_prob
                if audit.closing_fair_prob is not None
                else (pick.closing_fair_prob if pick else None)
            )
            c_raw = (
                audit.closing_odds
                if audit.closing_odds is not None
                else (pick.closing_odds if pick else None)
            )
            pick_odds = pick.est_odds if pick and pick.est_odds > 1.0 else None

            if audit.status in ("WON", "LOST", "VOID"):
                clv_val, is_fair = compute_clv(pick_odds, c_fair, c_raw)
                if clv_val is not None:
                    clv_vals.append(clv_val)
                    if is_fair:
                        clv_fair_count += 1

            if audit.status == "WON":
                won += 1
                market_counts[market_label]["won"] += 1
                if p_model is not None:
                    cal_obs.append((p_model, 1))
                    brier_vals.append(brier_score(p_model, 1))
                    logloss_vals.append(log_loss(p_model, 1))
                if pick:
                    for rule_id in pick.rules_checked:
                        rule_counts[rule_id]["won"] += 1
            elif audit.status == "LOST":
                lost += 1
                market_counts[market_label]["lost"] += 1
                if p_model is not None:
                    cal_obs.append((p_model, 0))
                    brier_vals.append(brier_score(p_model, 0))
                    logloss_vals.append(log_loss(p_model, 0))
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

    market_rows = [
        {
            "Market": market_name,
            "Settled": c["won"] + c["lost"],
            "Won": c["won"],
            "Lost": c["lost"],
            "Hit Rate %": round((c["won"] / (c["won"] + c["lost"])) * 100, 1)
            if (c["won"] + c["lost"])
            else 0.0,
        }
        for market_name, c in sorted(market_counts.items())
    ]

    rule_rows = [
        {
            "Rule": rule_id,
            "Settled": c["won"] + c["lost"],
            "Won": c["won"],
            "Lost": c["lost"],
            "Hit Rate %": round((c["won"] / (c["won"] + c["lost"])) * 100, 1)
            if (c["won"] + c["lost"])
            else 0.0,
        }
        for rule_id, c in sorted(rule_counts.items())
    ]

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
        "brier_score": round(sum(brier_vals) / len(brier_vals), 4) if brier_vals else None,
        "log_loss": round(sum(logloss_vals) / len(logloss_vals), 4) if logloss_vals else None,
        "calibration_count": len(cal_obs),
        "calibration_buckets": build_calibration_table(cal_obs),
        "clv_avg_pct": round((sum(clv_vals) / len(clv_vals)) * 100.0, 2) if clv_vals else None,
        "clv_count": len(clv_vals),
        "clv_fair_count": clv_fair_count,
    }


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _build_date_chunks(dates: list[date], max_span_days: int = 8) -> list[tuple[str, str]]:
    """Groups match dates into <= 9-day inclusive chunks safe for football-data.org v4."""
    if not dates:
        return []
    ordered = sorted(set(dates))
    chunks: list[tuple[str, str]] = []
    chunk_start = ordered[0] - timedelta(days=1)
    chunk_end = ordered[0] + timedelta(days=1)

    for d in ordered[1:]:
        target_end = d + timedelta(days=1)
        if (target_end - chunk_start).days <= max_span_days:
            if target_end > chunk_end:
                chunk_end = target_end
        else:
            chunks.append((chunk_start.isoformat(), chunk_end.isoformat()))
            chunk_start = d - timedelta(days=1)
            chunk_end = target_end

    chunks.append((chunk_start.isoformat(), chunk_end.isoformat()))
    return chunks


def settle_pending_snapshots(
    db_path: Optional[Path] = None,
    fetcher: Optional[FootballDataFetcher] = None,
    sr_client: Optional[SportradarGismoClient] = None,
    force_refresh: bool = True,
    min_hours_after_ko: float = 2.0,
    allow_sr_search: bool = True,
    progress_callback: Optional[Any] = None,
    now_utc: Optional[datetime] = None,
    espn_cache: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """
    Fetches full-time 90m scores for unsettled SCREENED/BOOKED pick_snapshots and writes
    them into the SQLite settlements table so unbooked screened picks feed backtesting.

    Pass fetcher=None / sr_client=None to skip those providers (useful in offline tests).
    Cup matches settled via extra time or penalties without regularTime scores are routed
    to needs_review rather than polluting 90-minute calibration stats.
    """
    target_db = init_db(db_path, auto_migrate=(db_path is None))
    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    cutoff_sec = max(0.0, float(min_hours_after_ko)) * 3600.0

    with closing(sqlite3.connect(str(target_db), timeout=15.0)) as conn:
        conn.row_factory = sqlite3.Row
        snap_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT match_key, home, away, kickoff, event_id, fixture_id, snapshot_at
                FROM pick_snapshots
                WHERE UPPER(snapshot_kind) IN ('SCREENED', 'BOOKED')
                ORDER BY id ASC
                """
            ).fetchall()
        ]
        settled_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT match_key, home, away, kickoff, home_goals, away_goals FROM settlements"
            ).fetchall()
        ]

    settled_exact: set[str] = set()
    settled_by_pair: dict[tuple[str, str], list[Optional[datetime]]] = defaultdict(list)
    for row in settled_rows:
        if row.get("home_goals") is None or row.get("away_goals") is None:
            continue
        settled_exact.add(str(row["match_key"]))
        settled_by_pair[canonical_pair_key(row["home"], row["away"])].append(
            _parse_iso_utc(row.get("kickoff"))
        )

    # Deduplicate to one lookup entry per match_key while keeping any populated event_id/kickoff
    unique_matches: dict[str, dict[str, Any]] = {}
    for row in snap_rows:
        mk = str(row["match_key"])
        prev = unique_matches.get(mk)
        if prev is None:
            unique_matches[mk] = dict(row)
        else:
            if not prev.get("event_id") and row.get("event_id"):
                prev["event_id"] = row["event_id"]
            if not prev.get("kickoff") and row.get("kickoff"):
                prev["kickoff"] = row["kickoff"]
            if not prev.get("fixture_id") and row.get("fixture_id"):
                prev["fixture_id"] = row["fixture_id"]
            if str(row.get("snapshot_at") or "") > str(prev.get("snapshot_at") or ""):
                prev["snapshot_at"] = row.get("snapshot_at")

    already_settled = 0
    not_finished_yet = 0
    pending: list[dict[str, Any]] = []

    for mk, entry in unique_matches.items():
        home = str(entry["home"])
        away = str(entry["away"])
        ko_dt = _parse_iso_utc(entry.get("kickoff"))
        snap_dt = _parse_iso_utc(entry.get("snapshot_at"))

        if mk in settled_exact:
            already_settled += 1
            continue
        if ko_dt is not None:
            pair_dates = settled_by_pair.get(canonical_pair_key(home, away), [])
            if any(
                s_dt is not None and abs((s_dt.date() - ko_dt.date()).days) <= 1
                for s_dt in pair_dates
            ):
                already_settled += 1
                continue

        ref_dt = ko_dt or snap_dt
        if ref_dt is None or (ref_now - ref_dt).total_seconds() < cutoff_sec:
            not_finished_yet += 1
            continue

        entry["_ref_date"] = ref_dt.date()
        pending.append(entry)

    # Batch football-data.org v4 lookups across <= 9-day windows
    finished_v4: list[dict[str, Any]] = []
    seen_v4_ids: set[str] = set()
    errors: list[str] = []
    if fetcher is not None and pending:
        for d_from, d_to in _build_date_chunks([e["_ref_date"] for e in pending]):
            try:
                batch = fetcher.fetch_finished_matches_by_date_range(
                    d_from, d_to, force_refresh=force_refresh
                )
                for m in batch:
                    mid = m.get("id")
                    if mid is not None:
                        m_key = f"id:{mid}"
                    else:
                        m_key = (
                            f"{_as_dict(m.get('homeTeam')).get('name')}|"
                            f"{_as_dict(m.get('awayTeam')).get('name')}|"
                            f"{m.get('utcDate')}"
                        )
                    if m_key not in seen_v4_ids:
                        seen_v4_ids.add(m_key)
                        finished_v4.append(m)
            except Exception as exc:
                errors.append(f"football-data.org ({d_from}..{d_to}): {exc}")

    local_espn_cache: dict[str, list[dict[str, Any]]] = (
        espn_cache if espn_cache is not None else {}
    )
    by_source: dict[str, int] = defaultdict(int)
    void_skipped: list[str] = []
    needs_review: list[str] = []
    settled_count = 0
    still_pending = 0
    total = max(1, len(pending))

    for idx, entry in enumerate(pending):
        home = str(entry["home"])
        away = str(entry["away"])
        ko_raw = entry.get("kickoff")
        date_str = entry["_ref_date"].isoformat()
        label = f"{home} vs {away} ({date_str})"
        if callable(progress_callback):
            progress_callback(idx, total, label)

        # 1. Primary: batched football-data.org v4
        matched = match_teams_to_finished_game(home, away, finished_v4) if finished_v4 else None
        if matched is not None:
            score_obj = _as_dict(matched.get("score"))
            duration = str(score_obj.get("duration") or "REGULAR").upper()
            if duration in ("EXTRA_TIME", "PENALTY_SHOOTOUT"):
                reg = _as_dict(score_obj.get("regularTime"))
                hg, ag = _extract_score_pair(reg)
                if not (isinstance(hg, int) and isinstance(ag, int)):
                    needs_review.append(f"{label} [v4 {duration} — verify 90m]")
                    continue
            else:
                ft = _as_dict(score_obj.get("fullTime"))
                hg, ag = _extract_score_pair(ft)

            if isinstance(hg, int) and isinstance(ag, int):
                if record_settlement(
                    home,
                    away,
                    f"{hg}-{ag}",
                    kickoff=ko_raw,
                    source="auto_fd_v4",
                    db_path=target_db,
                ):
                    settled_count += 1
                    by_source["auto_fd_v4"] += 1
                continue

        # 2. Secondary (stored event_id only — avoids unnecessary Football.com search calls)
        stored_eid = str(entry.get("event_id") or "").strip() or None
        if stored_eid and sr_client is not None:
            try:
                sr_res = sr_client.fetch_match_result(
                    stored_eid, date_str, force_refresh=force_refresh
                )
            except Exception as exc:
                errors.append(f"Sportradar {label}: {exc}")
                sr_res = None

            if sr_res is not None:
                hg, ag, state = sr_res
                if state == "VOID":
                    void_skipped.append(f"{label} [Sportradar VOID]")
                    continue
                if state == "ENDED" and isinstance(hg, int) and isinstance(ag, int):
                    if record_settlement(
                        home,
                        away,
                        f"{hg}-{ag}",
                        kickoff=ko_raw,
                        source="auto_sportradar",
                        db_path=target_db,
                    ):
                        settled_count += 1
                        by_source["auto_sportradar"] += 1
                    continue

        # 3. Tertiary: ESPN public Soccer API (shared cache per date)
        try:
            espn_res = fetch_espn_final_score(
                home,
                away,
                date_str,
                espn_cache=local_espn_cache,
                force_refresh=force_refresh,
            )
        except Exception as exc:
            errors.append(f"ESPN {label}: {exc}")
            espn_res = None

        if espn_res is not None:
            espn_state = str(espn_res.get("state") or "")
            espn_note = str(espn_res.get("note") or "")
            if espn_state == "VOID":
                void_skipped.append(f"{label} [{espn_note or 'ESPN VOID'}]")
                continue
            hg, ag = espn_res.get("home_score"), espn_res.get("away_score")
            if espn_state == "FINAL" and isinstance(hg, int) and isinstance(ag, int):
                if _EXTRA_TIME_RE.search(espn_note):
                    needs_review.append(f"{label} [{espn_note}]")
                    continue
                if record_settlement(
                    home,
                    away,
                    f"{hg}-{ag}",
                    kickoff=ko_raw,
                    source="auto_espn",
                    db_path=target_db,
                ):
                    settled_count += 1
                    by_source["auto_espn"] += 1
                continue

        # 4. Last resort: Sportradar search lookup when neither v4 nor ESPN matched
        if allow_sr_search and not stored_eid and sr_client is not None:
            try:
                searched_eid = resolve_event_id(home, away)
                if searched_eid:
                    sr_res = sr_client.fetch_match_result(
                        searched_eid, date_str, force_refresh=force_refresh
                    )
                    if sr_res is not None:
                        hg, ag, state = sr_res
                        if state == "VOID":
                            void_skipped.append(f"{label} [Sportradar VOID]")
                            continue
                        if state == "ENDED" and isinstance(hg, int) and isinstance(ag, int):
                            if record_settlement(
                                home,
                                away,
                                f"{hg}-{ag}",
                                kickoff=ko_raw,
                                source="auto_sportradar",
                                db_path=target_db,
                            ):
                                settled_count += 1
                                by_source["auto_sportradar"] += 1
                            continue
            except Exception as exc:
                errors.append(f"Sportradar search {label}: {exc}")

        still_pending += 1

    if callable(progress_callback):
        progress_callback(total, total, "Done")

    return {
        "candidates": len(pending),
        "not_finished_yet": not_finished_yet,
        "already_settled": already_settled,
        "settled": settled_count,
        "by_source": dict(by_source),
        "still_pending": still_pending,
        "void_skipped": void_skipped,
        "needs_review": needs_review,
        "errors": errors,
    }


def _extract_score_pair(node: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    h = node.get("home") if node.get("home") is not None else node.get("homeTeam")
    a = node.get("away") if node.get("away") is not None else node.get("awayTeam")
    if isinstance(h, int) and isinstance(a, int):
        return h, a
    return None, None