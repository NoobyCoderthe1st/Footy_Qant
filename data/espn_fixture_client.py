import re
from datetime import datetime, timezone
from typing import Any, Optional

from utils.team_registry import normalize_team_name, team_similarity
from curl_cffi import requests as cffi_requests

from data.availability_client import (
    ESPN_SCOREBOARD_URL,
    ESPN_SUMMARY_BASE,
    _as_dict,
    _as_list,
    _clean_team_name,
    _team_similarity,
)
from data.cache import get_cached, set_cached
from models.domain import Fixture, FormChar, TeamMetrics

ESPN_STANDINGS_BASE = "https://site.api.espn.com/apis/v2/sports/soccer"

# Priority scoreboards checked before falling back to 'all'
PRIORITY_LEAGUE_SLUGS: tuple[str, ...] = (
    "uefa.europa.conf",
    "uefa.europa",
    "uefa.champions",
    "uefa.wchampions",
)

TIER_2_SLUGS: set[str] = {
    "eng.2",
    "eng.3",
    "eng.4",
    "esp.2",
    "ger.2",
    "ita.2",
    "fra.2",
    "ned.2",
}

_TIER_2_NAME_RE = re.compile(
    r"(championship|league one|league two|segunda|serie b|2\.\s*bundesliga|ligue 2|eerste divisie|liga 2)",
    re.IGNORECASE,
)


def _parse_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    text = str(val).strip()
    if text.isdigit():
        return int(text)
    return None


def _parse_stat_map(entry: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in _as_list(entry.get("stats")):
        sd = _as_dict(s)
        name = str(sd.get("name") or "").strip()
        val = sd.get("value")
        if name and isinstance(val, (int, float)) and not isinstance(val, bool):
            out[name] = float(val)
    return out


def _extract_standings_tables(node: Any) -> list[list[dict[str, Any]]]:
    """Recursively collects every standings entries array from ESPN's nested children tree."""
    tables: list[list[dict[str, Any]]] = []
    if isinstance(node, dict):
        standings_obj = _as_dict(node.get("standings"))
        raw_entries = _as_list(standings_obj.get("entries"))
        entries = [_as_dict(e) for e in raw_entries if isinstance(e, dict)]
        if entries:
            tables.append(entries)
        for child in _as_list(node.get("children")):
            tables.extend(_extract_standings_tables(child))
    elif isinstance(node, list):
        for item in node:
            tables.extend(_extract_standings_tables(item))
    return tables


def _fallback_form_from_stats(stats: dict[str, float]) -> list[FormChar]:
    played = max(1, int(stats.get("gamesPlayed", 1)))
    w = round((int(stats.get("wins", 0)) / played) * 5)
    d = round((int(stats.get("ties", 0)) / played) * 5)
    l = max(0, 5 - w - d)
    chars: list[FormChar] = []
    for _ in range(w):
        chars.append("W")
    for _ in range(d):
        chars.append("D")
    for _ in range(l):
        chars.append("L")
    chars = chars[:5]
    while len(chars) < 5:
        chars.append("D")
    return chars


def _infer_tier(league_slug: str, league_name: str) -> int:
    if league_slug in TIER_2_SLUGS or _TIER_2_NAME_RE.search(league_name):
        return 2
    return 1


def _parse_last_five(
    summary: dict[str, Any],
    team_id: str,
    team_name: str,
    kickoff: datetime,
    fallback_stats: dict[str, float],
) -> tuple[list[FormChar], bool, int, int, Optional[float], Optional[float], Optional[int]]:
    """
    Extracts (last_5, clean_sheet, goals_last_5, goals_conceded_last_5,
              avg_total_goals_last_5, over_15_rate_last_5, rest_days) from ESPN summary.
    """
    target_block: Optional[dict[str, Any]] = None
    cleaned_target = _clean_team_name(team_name)
    for raw_block in _as_list(summary.get("lastFiveGames")):
        blk = _as_dict(raw_block)
        t_obj = _as_dict(blk.get("team"))
        bid = str(t_obj.get("id") or "").strip()
        if team_id and bid == team_id:
            target_block = blk
            break
        b_name = _clean_team_name(str(t_obj.get("displayName") or t_obj.get("name") or ""))
        if cleaned_target and b_name and _team_similarity(cleaned_target, b_name) >= 0.75:
            target_block = blk
            break

    events = _as_list(target_block.get("events")) if target_block else []
    events_sorted = sorted(
        (_as_dict(e) for e in events if isinstance(e, dict)),
        key=lambda e: str(e.get("gameDate") or ""),
        reverse=True,
    )

    valid_map: dict[str, FormChar] = {"W": "W", "D": "D", "T": "D", "L": "L"}
    form: list[FormChar] = []
    gf_list: list[int] = []
    ga_list: list[int] = []
    clean_sheet = False
    rest_days: Optional[int] = None

    for idx, ev in enumerate(events_sorted):
        if len(form) >= 5:
            break
        raw_res = str(ev.get("gameResult") or "").strip().upper()
        if raw_res not in valid_map:
            continue
        form.append(valid_map[raw_res])

        hs = _parse_int(ev.get("homeTeamScore"))
        aws = _parse_int(ev.get("awayTeamScore"))
        if hs is not None and aws is not None:
            home_tid = str(ev.get("homeTeamId") or "").strip()
            away_tid = str(ev.get("awayTeamId") or "").strip()
            if team_id and home_tid == team_id:
                gf, ga = hs, aws
            elif team_id and away_tid == team_id:
                gf, ga = aws, hs
            else:
                gf, ga = (aws, hs) if str(ev.get("atVs") or "").strip() == "@" else (hs, aws)
            gf_list.append(gf)
            ga_list.append(ga)
            if idx == 0:
                clean_sheet = ga == 0

        if idx == 0 and ev.get("gameDate"):
            try:
                g_dt = datetime.fromisoformat(str(ev["gameDate"]).replace("Z", "+00:00"))
                diff = (kickoff.date() - g_dt.date()).days
                if diff >= 0:
                    rest_days = diff
            except ValueError:
                pass

    if not form:
        played = max(1, int(fallback_stats.get("gamesPlayed", 1)))
        gf_tot = int(fallback_stats.get("pointsFor", 0))
        ga_tot = int(fallback_stats.get("pointsAgainst", 0))
        return (
            _fallback_form_from_stats(fallback_stats),
            False,
            round((gf_tot / played) * 5),
            round((ga_tot / played) * 5),
            round((gf_tot + ga_tot) / played, 2),
            None,
            None,
        )

    if gf_list:
        n = len(gf_list)
        totals = [g + c for g, c in zip(gf_list, ga_list)]
        goals_5 = round((sum(gf_list) / n) * 5)
        ga_5 = round((sum(ga_list) / n) * 5)
        avg_tg = round(sum(totals) / n, 2)
        o15_rate = round(sum(1 for t in totals if t >= 2) / n, 2)
    else:
        goals_5, ga_5, avg_tg, o15_rate = 5, 5, None, None

    return form, clean_sheet, goals_5, ga_5, avg_tg, o15_rate, rest_days


class ESPNFixtureClient:
    """
    Token-free fixture, standings, and recent-form builder backed by ESPN's public Soccer API.
    Shares the espn_summary_{event_id} cache key with AvailabilityClient.
    """

    def __init__(self) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {"Accept": "application/json"}
        self._standings_cache: dict[str, tuple[str, list[list[dict[str, Any]]]]] = {}
        self.last_discovery_error: Optional[str] = None

    def _fetch_scoreboard_events(
        self, slug: str, date_str: str
    ) -> list[tuple[str, dict[str, Any]]]:
        compact = date_str.replace("-", "")
        cache_key = f"espn_fx_sb_{slug}_{compact}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list) and cached:
            return [(slug, _as_dict(e)) for e in cached if isinstance(e, dict)]

        url = (
            ESPN_SCOREBOARD_URL
            if slug == "all"
            else f"{ESPN_SUMMARY_BASE}/{slug}/scoreboard"
        )
        try:
            resp = self.session.get(
                url,
                params={"dates": compact},
                headers=self.headers,
                timeout=8,
            )
            if resp.status_code != 200:
                if not self.last_discovery_error:
                    self.last_discovery_error = f"ESPN {slug} scoreboard HTTP {resp.status_code}"
                return []
            payload = _as_dict(resp.json())
            raw_events = [_as_dict(e) for e in _as_list(payload.get("events")) if isinstance(e, dict)]
            if raw_events:
                set_cached(date_str, cache_key, raw_events)
            return [(slug, e) for e in raw_events]
        except Exception as exc:
            if not self.last_discovery_error:
                self.last_discovery_error = f"ESPN {slug} scoreboard error: {exc}"
            return []

    def _fetch_summary(self, event_id: str, slug: str, date_str: str) -> dict[str, Any]:
        cache_key = f"espn_summary_{event_id}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, dict) and cached:
            return cached

        req_slug = slug if slug and slug != "None" else "all"
        try:
            resp = self.session.get(
                f"{ESPN_SUMMARY_BASE}/{req_slug}/summary",
                params={"event": event_id},
                headers=self.headers,
                timeout=6,
            )
            if resp.status_code != 200:
                return {}
            payload = _as_dict(resp.json())
            if payload:
                set_cached(date_str, cache_key, payload)
            return payload
        except Exception:
            return {}

    def _fetch_standings(
        self, slug: str, date_str: str
    ) -> tuple[str, list[list[dict[str, Any]]]]:
        if not slug or slug in ("all", "None"):
            return "", []
        if slug in self._standings_cache:
            return self._standings_cache[slug]

        cache_key = f"espn_standings_v1_{slug}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, dict) and "tables" in cached:
            res = (str(cached.get("name") or slug), _as_list(cached.get("tables")))
            self._standings_cache[slug] = res
            return res

        try:
            resp = self.session.get(
                f"{ESPN_STANDINGS_BASE}/{slug}/standings",
                headers=self.headers,
                timeout=8,
            )
            if resp.status_code != 200:
                self._standings_cache[slug] = ("", [])
                return "", []
            payload = _as_dict(resp.json())
            lg_name = str(payload.get("name") or payload.get("abbreviation") or slug).strip()
            tables = _extract_standings_tables(payload)
            if tables:
                set_cached(date_str, cache_key, {"name": lg_name, "tables": tables})
            self._standings_cache[slug] = (lg_name, tables)
            return lg_name, tables
        except Exception:
            self._standings_cache[slug] = ("", [])
            return "", []

    @staticmethod
    def _find_team_pair(
        tables: list[list[dict[str, Any]]],
        home_id: str,
        home_name: str,
        away_id: str,
        away_name: str,
    ) -> Optional[tuple[list[dict[str, Any]], dict[str, Any], int, dict[str, Any], int]]:
        clean_h = _clean_team_name(home_name)
        clean_a = _clean_team_name(away_name)

        for entries in tables:
            by_id: dict[str, tuple[dict[str, Any], int]] = {}
            by_name: list[tuple[str, dict[str, Any], int]] = []
            for idx, entry in enumerate(entries):
                t_obj = _as_dict(entry.get("team"))
                tid = str(t_obj.get("id") or "").strip()
                t_name = _clean_team_name(
                    str(t_obj.get("displayName") or t_obj.get("name") or "")
                )
                stats = _parse_stat_map(entry)
                rank = int(stats.get("rank", idx + 1)) or (idx + 1)
                if tid:
                    by_id[tid] = (entry, rank)
                if t_name:
                    by_name.append((t_name, entry, rank))

            h_hit = by_id.get(home_id)
            a_hit = by_id.get(away_id)
            if h_hit is None and clean_h:
                for cand, entry, rank in by_name:
                    if _team_similarity(clean_h, cand) >= 0.78:
                        h_hit = (entry, rank)
                        break
            if a_hit is None and clean_a:
                for cand, entry, rank in by_name:
                    if _team_similarity(clean_a, cand) >= 0.78:
                        a_hit = (entry, rank)
                        break

            if h_hit is not None and a_hit is not None:
                return entries, h_hit[0], h_hit[1], a_hit[0], a_hit[1]

        return None

    def fetch_daily_fixtures(
        self,
        date_str: str,
        max_fixtures: int = 20,
        league_slugs: tuple[str, ...] = PRIORITY_LEAGUE_SLUGS,
    ) -> list[Fixture]:
        """Discovers upcoming ESPN soccer fixtures and builds Pydantic Fixture objects."""
        self.last_discovery_error = None
        now_utc = datetime.now(timezone.utc)
        seen_ids: set[str] = set()
        candidates: list[tuple[str, dict[str, Any]]] = []

        for slug in (*league_slugs, "all"):
            for src_slug, ev in self._fetch_scoreboard_events(slug, date_str):
                ev_id = str(ev.get("id") or "").strip()
                if not ev_id or ev_id in seen_ids:
                    continue
                raw_date = str(ev.get("date") or "").strip()
                if not raw_date:
                    continue
                try:
                    kickoff = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                except ValueError:
                    continue
                if kickoff.date().isoformat() != date_str or kickoff <= now_utc:
                    continue

                comps = _as_list(ev.get("competitions"))
                comp0 = _as_dict(comps[0]) if comps else {}
                st_type = _as_dict(_as_dict(comp0.get("status") or ev.get("status")).get("type"))
                if st_type.get("completed") or str(st_type.get("state") or "pre").lower() != "pre":
                    continue

                ev_lg_slug = str(_as_dict(ev.get("league")).get("slug") or "").strip()
                resolved_slug = ev_lg_slug or src_slug
                seen_ids.add(ev_id)
                candidates.append((resolved_slug, ev))

        fixtures: list[Fixture] = []
        skipped_no_table = 0
        build_errors = 0
        first_err: Optional[str] = None

        for src_slug, ev in candidates:
            if len(fixtures) >= max_fixtures:
                break
            ev_id = str(ev.get("id") or "").strip()
            try:
                kickoff = datetime.fromisoformat(str(ev["date"]).replace("Z", "+00:00"))
                comps = _as_list(ev.get("competitions"))
                comp0 = _as_dict(comps[0]) if comps else {}
                competitors = _as_list(comp0.get("competitors"))
                if len(competitors) < 2:
                    continue

                home_id = home_name = away_id = away_name = ""
                for c in competitors:
                    cd = _as_dict(c)
                    t_obj = _as_dict(cd.get("team"))
                    t_name = str(
                        t_obj.get("displayName")
                        or t_obj.get("shortDisplayName")
                        or t_obj.get("name")
                        or ""
                    ).strip()
                    t_id = str(t_obj.get("id") or "").strip()
                    if cd.get("homeAway") == "home":
                        home_id, home_name = t_id, t_name
                    elif cd.get("homeAway") == "away":
                        away_id, away_name = t_id, t_name

                if not home_name or not away_name:
                    continue

                summary = self._fetch_summary(ev_id, src_slug, date_str)
                hdr_lg = _as_dict(_as_dict(summary.get("header")).get("league"))
                lg_slug = str(hdr_lg.get("slug") or src_slug).strip()
                lg_name_hdr = str(hdr_lg.get("name") or "").strip()

                st_lg_name, tables = self._fetch_standings(lg_slug, date_str)
                if not tables:
                    skipped_no_table += 1
                    continue

                pair = self._find_team_pair(tables, home_id, home_name, away_id, away_name)
                if pair is None:
                    skipped_no_table += 1
                    continue

                table_entries, h_entry, h_rank, a_entry, a_rank = pair
                h_stats = _parse_stat_map(h_entry)
                a_stats = _parse_stat_map(a_entry)

                # Compute competition goal baseline from the selected table
                total_gp = sum(int(_parse_stat_map(e).get("gamesPlayed", 0)) for e in table_entries)
                total_gf = sum(int(_parse_stat_map(e).get("pointsFor", 0)) for e in table_entries)
                lg_team_gpg = (total_gf / total_gp) if total_gp >= 10 else 1.32
                lg_avg_home = round(lg_team_gpg * 1.12, 3)
                lg_avg_away = round(lg_team_gpg * 0.88, 3)

                # Bayesian shrinkage (prior weight = 4 games) for low-sample league phases (e.g. MD6)
                prior = 4.0
                h_gp = h_stats.get("gamesPlayed", 0.0)
                a_gp = a_stats.get("gamesPlayed", 0.0)
                h_gf_rate = (h_stats.get("pointsFor", 0.0) + prior * lg_team_gpg) / (h_gp + prior)
                h_ga_rate = (h_stats.get("pointsAgainst", 0.0) + prior * lg_team_gpg) / (h_gp + prior)
                a_gf_rate = (a_stats.get("pointsFor", 0.0) + prior * lg_team_gpg) / (a_gp + prior)
                a_ga_rate = (a_stats.get("pointsAgainst", 0.0) + prior * lg_team_gpg) / (a_gp + prior)

                (
                    h_form,
                    h_cs,
                    h_gf5,
                    h_ga5,
                    h_avg_tg,
                    h_o15,
                    h_rest,
                ) = _parse_last_five(summary, home_id, home_name, kickoff, h_stats)
                (
                    a_form,
                    a_cs,
                    a_gf5,
                    a_ga5,
                    a_avg_tg,
                    a_o15,
                    a_rest,
                ) = _parse_last_five(summary, away_id, away_name, kickoff, a_stats)

                league_display = lg_name_hdr or st_lg_name or lg_slug
                # Fixture.league_size enforces le=24 in models/domain.py
                clamped_size = max(8, min(len(table_entries), 36))

                fixtures.append(
                    Fixture(
                        fixture_id=f"espn:{ev_id}",
                        league=league_display,
                        league_tier=_infer_tier(lg_slug, league_display),
                        league_size=clamped_size,
                        league_avg_home_goals=lg_avg_home,
                        league_avg_away_goals=lg_avg_away,
                        kickoff=kickoff,
                        home=TeamMetrics(
                            name=home_name,
                            rank=max(1, h_rank),
                            last_5=h_form,
                            last_match_clean_sheet=h_cs,
                            goals_last_5=h_gf5,
                            goals_conceded_last_5=h_ga5,
                            avg_total_goals_last_5=h_avg_tg,
                            over_15_rate_last_5=h_o15,
                            xg_last_5=float(h_gf5),
                            rest_days=h_rest,
                            home_attack_rate=round(h_gf_rate * 1.12, 3),
                            home_concede_rate=round(h_ga_rate * 0.88, 3),
                            away_attack_rate=round(h_gf_rate * 0.88, 3),
                            away_concede_rate=round(h_ga_rate * 1.12, 3),
                        ),
                        away=TeamMetrics(
                            name=away_name,
                            rank=max(1, a_rank),
                            last_5=a_form,
                            last_match_clean_sheet=a_cs,
                            goals_last_5=a_gf5,
                            goals_conceded_last_5=a_ga5,
                            avg_total_goals_last_5=a_avg_tg,
                            over_15_rate_last_5=a_o15,
                            xg_last_5=float(a_gf5),
                            rest_days=a_rest,
                            home_attack_rate=round(a_gf_rate * 1.12, 3),
                            home_concede_rate=round(a_ga_rate * 0.88, 3),
                            away_attack_rate=round(a_gf_rate * 0.88, 3),
                            away_concede_rate=round(a_ga_rate * 1.12, 3),
                        ),
                    )
                )
            except Exception as exc:
                build_errors += 1
                if first_err is None:
                    first_err = f"espn:{ev_id}: {exc}"

        if not fixtures and not self.last_discovery_error:
            self.last_discovery_error = (
                f"ESPN found {len(candidates)} pre-match event(s), built 0 "
                f"({skipped_no_table} without standings/cup, {build_errors} errors"
                + (f", first: {first_err}" if first_err else "")
                + ")."
            )

        return fixtures