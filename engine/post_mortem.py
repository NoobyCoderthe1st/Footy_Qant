import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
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
from models.domain import LegAudit, Pick, Slip
from utils.calibration import (
    brier_score,
    build_calibration_table,
    compute_clv,
    log_loss,
)
from utils.team_registry import normalize_team_name, team_similarity


GradeStatus = Literal["WON", "LOST", "VOID"]

_ESPN_SCORE_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
_VOID_STATUSES = ("POSTPONED", "CANCELED", "CANCELLED", "ABANDONED")
_EXTRA_TIME_RE = re.compile(r"\b(AET|PEN)\b", re.IGNORECASE)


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

        h_score = max(team_similarity(pick.home, n) for n in h_names)
        a_score = max(team_similarity(pick.away, n) for n in a_names)
        if h_score < 0.55 or a_score < 0.55:
            continue
        avg_score = (h_score + a_score) / 2

        if avg_score > best_score:
            best_score = avg_score
            best_match = m

    if best_match is None or best_score < threshold:
        return None
    return best_match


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
            hg, ag = ft.get("home"), ft.get("away")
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
