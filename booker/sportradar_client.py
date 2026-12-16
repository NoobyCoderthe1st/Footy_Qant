import math
import os
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any, Optional

from curl_cffi import requests as cffi_requests
from dotenv import load_dotenv

import booker.client as fb_client_mod
import booker.matcher as fb_matcher_mod
from data.cache import get_cached, set_cached
from models.domain import Fixture, FormChar, TeamMetrics

GISMO_BASE_URL = "https://lmt.fn.sportradar.com/common/en/Etc:UTC/gismo"
FB_SEARCH_URL = "https://www.football.com/api/ng/factsCenter/event/search"

DEFAULT_SPORTRADAR_TOKEN = (
    "exp=1797445509~acl=/*~data=eyJvIjoiaHR0cHM6Ly93d3cuZm9vdGJhbGwuY29tIiwiYSI6IjYzODg0NmI5M2IyM2VjZmM5NGNlMWE2ZDQ1YjFkYmU2IiwiYWN0Ijoib3JpZ2luY2hlY2siLCJvc3JjIjoib3JpZ2luIn0"
    "~hmac=6958b62b134f0a64adf16ab0a4216359e8e7f7f0cb615b83e9ceea1751d34e51"
)

TIER_2_KEYWORDS = (
    "liga 2",
    "liga ii",
    "serie b",
    "2. bundesliga",
    "segunda",
    "championship",
    "ligue 2",
    "eerste divisie",
    "division 2",
    "league one",
    "league two",
    "super league 2",
)

_SHARED_FB_SESSION: Optional[cffi_requests.Session] = None
_RESOLVED_EVENT_CACHE: dict[tuple[str, str], Optional[str]] = {}


def _get_fb_session() -> cffi_requests.Session:
    global _SHARED_FB_SESSION
    if _SHARED_FB_SESSION is None:
        _SHARED_FB_SESSION = cffi_requests.Session(impersonate="chrome")
    return _SHARED_FB_SESSION


def resolve_event_id(home: str, away: str) -> Optional[str]:
    """Resolves and caches a Football.com sr:match:<id> string via booker.client."""
    cache_key = (home.lower().strip(), away.lower().strip())
    if cache_key in _RESOLVED_EVENT_CACHE:
        return _RESOLVED_EVENT_CACHE[cache_key]

    try:
        res = fb_client_mod.resolve_event_id(home, away)
        if isinstance(res, str) and "sr:match:" in res:
            _RESOLVED_EVENT_CACHE[cache_key] = res
            return res
    except Exception:
        pass

    resolved = _search_football_com_event_id(home, away)
    _RESOLVED_EVENT_CACHE[cache_key] = resolved
    return resolved


def _search_football_com_event_id(home: str, away: str) -> Optional[str]:
    session = _get_fb_session()
    headers = {
        "Accept": "application/json",
        "Referer": "https://www.football.com/ng/",
    }
    target_h = home.lower().strip()
    target_a = away.lower().strip()
    best_id: Optional[str] = None
    best_score = 0.0

    try:
        resp = session.get(
            FB_SEARCH_URL,
            params={"keyword": home, "sportId": "sr:sport:1"},
            headers=headers,
            timeout=5,
        )
        if resp.status_code != 200:
            return None
        payload: dict[str, Any] = resp.json()
    except Exception:
        return None

    data = payload.get("data")
    events: list[dict[str, Any]] = []
    if isinstance(data, list):
        events = [e for e in data if isinstance(e, dict)]
    elif isinstance(data, dict):
        for key in ("events", "matches", "list", "content"):
            val = data.get(key)
            if isinstance(val, list):
                events.extend(e for e in val if isinstance(e, dict))

    for ev in events:
        eid = str(ev.get("eventId") or ev.get("id") or "")
        if "sr:match:" not in eid:
            continue
        ev_h = str(ev.get("homeTeamName") or ev.get("home") or "").lower().strip()
        ev_a = str(ev.get("awayTeamName") or ev.get("away") or "").lower().strip()
        if not ev_h or not ev_a:
            continue
        score = (
            SequenceMatcher(None, target_h, ev_h).ratio()
            + SequenceMatcher(None, target_a, ev_a).ratio()
        ) / 2.0
        if score > best_score:
            best_score = score
            best_id = eid

    return best_id if best_score >= 0.65 else None


class SportradarGismoClient:
    """Fetches standings, form, derby flags, H2H, and final scores via Football.com's Gismo feed."""

    def __init__(self, token: Optional[str] = None) -> None:
        load_dotenv(override=False)
        self.token = token or os.getenv("SPORTRADAR_TOKEN") or DEFAULT_SPORTRADAR_TOKEN
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://www.football.com",
            "Referer": "https://www.football.com/",
        }
        self.last_discovery_error: Optional[str] = None


    def _get_gismo_doc(
        self,
        path: str,
        date_str: str,
        cache_key: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        if not force_refresh:
            cached = get_cached(date_str, cache_key)
            if isinstance(cached, dict):
                return cached

        url = f"{GISMO_BASE_URL}/{path}?T={self.token}"
        resp = self.session.get(url, headers=self.headers, timeout=6)
        resp.raise_for_status()
        payload: dict[str, Any] = resp.json()
        docs = payload.get("doc") or []
        if not docs or docs[0].get("event") == "exception":
            return {}

        data = docs[0].get("data")
        if isinstance(data, dict) and data:
            set_cached(date_str, cache_key, data)
            return data
        return {}

    def fetch_match_info(
        self,
        numeric_match_id: str,
        date_str: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        return self._get_gismo_doc(
            f"match_info/{numeric_match_id}",
            date_str,
            f"sr_match_info_{numeric_match_id}",
            force_refresh=force_refresh,
        )

    def fetch_match_result(
        self,
        event_id: str,
        date_str: str,
        force_refresh: bool = True,
    ) -> Optional[tuple[Optional[int], Optional[int], str]]:
        """
        Returns (home_goals, away_goals, state) where state is 'ENDED', 'VOID', or 'PENDING'.
        Returns None if the match cannot be retrieved.
        """
        numeric_id = event_id.split(":")[-1].strip()
        if not numeric_id.isdigit():
            return None

        info = self.fetch_match_info(numeric_id, date_str, force_refresh=force_refresh)
        match = info.get("match")
        if not isinstance(match, dict):
            return None

        if match.get("cancelled") or match.get("walkover"):
            return None, None, "VOID"
        
        status_obj = match.get("status") if isinstance(match.get("status"), dict) else {}
        short_status = str(status_obj.get("shortName") or "").upper()
        match_status = str(match.get("matchstatus") or "").lower()
        result_obj = match.get("result") if isinstance(match.get("result"), dict) else {}
        hg = result_obj.get("home")
        ag = result_obj.get("away")

        is_finished = match_status == "ended" or short_status in ("FT", "AET", "AP")
        if is_finished and isinstance(hg, int) and isinstance(ag, int):
            return hg, ag, "ENDED"

        return None, None, "PENDING"

    def fetch_season_livetable(self, season_id: int | str, date_str: str) -> dict[str, Any]:
        return self._get_gismo_doc(
            f"season_livetable/{season_id}",
            date_str,
            f"sr_livetable_{season_id}",
        )


    def fetch_form_map(self, season_id: int | str, date_str: str) -> dict[int, list[FormChar]]:
        """Fetches last-5 form per team ID from stats_formtable/{season_id}."""
        try:
            data = self._get_gismo_doc(
                f"stats_formtable/{season_id}",
                date_str,
                f"sr_formtable_{season_id}",
            )
        except Exception:
            return {}

        form_map: dict[int, list[FormChar]] = {}
        for table in data.get("tables") or []:
            if not isinstance(table, dict):
                continue
            for row in table.get("tablerows") or []:
                if not isinstance(row, dict):
                    continue
                team = row.get("team")
                if not isinstance(team, dict):
                    continue
                raw_form = row.get("form") or row.get("formTotal")
                parsed = self._parse_gismo_form(raw_form)
                if not parsed:
                    continue
                if team.get("_id") is not None:
                    form_map[int(team["_id"])] = parsed
                if team.get("uid") is not None:
                    form_map[int(team["uid"])] = parsed
        return form_map


    def fetch_h2h_metrics(
        self,
        numeric_match_id: str,
        home_id: int,
        away_id: int,
        underdog_id: int,
        date_str: str,
    ) -> tuple[int, int, int, int]:
        """Returns (h2h_played, h2h_draws, underdog_wins_last_3, consecutive_no_draws)."""
        try:
            data = self._get_gismo_doc(
                f"stats_match_head2head/{numeric_match_id}",
                date_str,
                f"sr_h2h_{numeric_match_id}",
            )
        except Exception:
            return 0, 0, 0, 0

        raw_matches = data.get("matches") or data.get("previousmeetings") or []
        finished: list[dict[str, Any]] = []
        for m in raw_matches:
            res = m.get("result") or {}
            hg, ag = res.get("home"), res.get("away")
            if isinstance(hg, int) and isinstance(ag, int):
                finished.append(m)

        finished.sort(key=lambda m: (m.get("_dt") or {}).get("uts", 0), reverse=True)
        h2h_played = len(finished)
        h2h_draws = sum(
            1 for m in finished if m["result"]["home"] == m["result"]["away"]
        )

        no_draws = 0
        for m in finished:
            if m["result"]["home"] != m["result"]["away"]:
                no_draws += 1
            else:
                break

        underdog_wins_3 = 0
        for m in finished[:3]:
            res = m["result"]
            teams = m.get("teams") or {}
            m_home_id = (teams.get("home") or {}).get("_id")
            m_away_id = (teams.get("away") or {}).get("_id")
            if m_home_id == underdog_id and res["home"] > res["away"]:
                underdog_wins_3 += 1
            elif m_away_id == underdog_id and res["away"] > res["home"]:
                underdog_wins_3 += 1

        return h2h_played, h2h_draws, min(underdog_wins_3, 3), no_draws

    @staticmethod
    def _parse_gismo_form(raw_form: Any) -> list[FormChar]:
        valid_map: dict[str, FormChar] = {"W": "W", "D": "D", "L": "L"}
        chars: list[FormChar] = []
        if isinstance(raw_form, str):
            chars = [valid_map[c] for c in raw_form.upper() if c in valid_map]
        elif isinstance(raw_form, list):
            for item in raw_form:
                token = (
                    item.get("result") or item.get("type")
                    if isinstance(item, dict)
                    else str(item)
                )
                if token and token.upper() in valid_map:
                    chars.append(valid_map[token.upper()])
        return chars[:5]

    @staticmethod
    def _fallback_form_from_record(row: dict[str, Any]) -> list[FormChar]:
        played = max(1, int(row.get("total") or 1))
        w = round((int(row.get("winTotal") or 0) / played) * 5)
        d = round((int(row.get("drawTotal") or 0) / played) * 5)
        l = max(0, 5 - w - d)
        sample: list[FormChar] = []
        for _ in range(w):
            sample.append("W")
        for _ in range(d):
            sample.append("D")
        for _ in range(l):
            sample.append("L")
        sample = sample[:5]
        while len(sample) < 5:
            sample.append("D")
        return sample

    @staticmethod
    def _row_goal_metrics(row: dict[str, Any]) -> tuple[int, int, float, float]:
        played = max(1, int(row.get("total") or 1))
        gf = int(row.get("goalsForTotal") or 0)
        ga = int(row.get("goalsAgainstTotal") or 0)

        goals_5 = max(0, round((gf / played) * 5))
        ga_5 = max(0, round((ga / played) * 5))
        avg_total = round((gf + ga) / played, 2)
        o15_prob = round(1.0 - math.exp(-avg_total) * (1.0 + avg_total), 2)
        return goals_5, ga_5, avg_total, max(0.0, min(o15_prob, 1.0))

    @staticmethod
    def _infer_league_tier(tournament_name: str, override: Optional[int]) -> int:
        if override is not None:
            return override
        lower = tournament_name.lower()
        return 2 if any(kw in lower for kw in TIER_2_KEYWORDS) else 1

    def build_fixture_from_event_id(
        self,
        event_id: str,
        date_str: str,
        league_tier_override: Optional[int] = None,
    ) -> Optional[Fixture]:
        numeric_id = event_id.split(":")[-1].strip()
        if not numeric_id.isdigit():
            return None

        info = self.fetch_match_info(numeric_id, date_str)
        match = info.get("match") or {}
        season_id = match.get("_seasonid") or (info.get("season") or {}).get("_id")
        teams = match.get("teams") or {}
        home_info = teams.get("home") or {}
        away_info = teams.get("away") or {}

        if not season_id or not home_info.get("_id") or not away_info.get("_id"):
            return None

        home_id = int(home_info["_id"])
        away_id = int(away_info["_id"])
        home_uid = int(home_info.get("uid") or home_id)
        away_uid = int(away_info.get("uid") or away_id)

        table_data = self.fetch_season_livetable(season_id, date_str)
        tables = table_data.get("tables") or []
        if not tables:
            return None

        chosen_table = tables[0]
        table_by_id: dict[int, dict[str, Any]] = {}
        for tbl in tables:
            candidate_map: dict[int, dict[str, Any]] = {}
            for row in tbl.get("tablerows") or []:
                t = row.get("team") or {}
                if t.get("_id") is not None:
                    candidate_map[int(t["_id"])] = row
                if t.get("uid") is not None:
                    candidate_map[int(t["uid"])] = row
            if (home_id in candidate_map or home_uid in candidate_map) and (
                away_id in candidate_map or away_uid in candidate_map
            ):
                chosen_table = tbl
                table_by_id = candidate_map
                break

        h_row = table_by_id.get(home_id) or table_by_id.get(home_uid)
        a_row = table_by_id.get(away_id) or table_by_id.get(away_uid)
        if not h_row or not a_row:
            return None

        home_rank = int(h_row["pos"])
        away_rank = int(a_row["pos"])
        total_rows = int(chosen_table.get("totalrows") or len(chosen_table.get("tablerows") or []))
        league_size = max(8, min(total_rows, 24))

        form_map = self.fetch_form_map(season_id, date_str)
        h_form = (
            form_map.get(home_id)
            or form_map.get(home_uid)
            or self._fallback_form_from_record(h_row)
        )
        a_form = (
            form_map.get(away_id)
            or form_map.get(away_uid)
            or self._fallback_form_from_record(a_row)
        )

        h_gf5, h_ga5, h_avg_tg, h_o15 = self._row_goal_metrics(h_row)
        a_gf5, a_ga5, a_avg_tg, a_o15 = self._row_goal_metrics(a_row)

        underdog_id = home_id if home_rank > away_rank else away_id
        h2h_played, h2h_draws, underdog_wins_3, no_draws = self.fetch_h2h_metrics(
            numeric_id, home_id, away_id, underdog_id, date_str
        )

        country = (info.get("realcategory") or {}).get("name", "")
        tourney = (info.get("tournament") or {}).get("name", "")
        league_name = (
            f"{country} - {tourney}"
            if country and tourney
            else (tourney or "Football.com League")
        )

        uts = (match.get("_dt") or {}).get("uts")
        kickoff = (
            datetime.fromtimestamp(int(uts), tz=timezone.utc)
            if uts
            else datetime.now(timezone.utc)
        )

        # Compute actual competition-wide home/away goal averages from the live table
        total_home_gp = sum(int(r.get("home") or 0) for r in chosen_table.get("tablerows") or [])
        total_away_gp = sum(int(r.get("away") or 0) for r in chosen_table.get("tablerows") or [])
        total_home_gf = sum(int(r.get("goalsForHome") or 0) for r in chosen_table.get("tablerows") or [])
        total_away_gf = sum(int(r.get("goalsForAway") or 0) for r in chosen_table.get("tablerows") or [])

        lg_avg_home = round(total_home_gf / total_home_gp, 3) if total_home_gp >= 10 else 1.48
        lg_avg_away = round(total_away_gf / total_away_gp, 3) if total_away_gp >= 10 else 1.16

        # Bayesian shrinkage (prior weight = 4 games at league average) prevents 1-2 game flukes
        prior_games = 4.0
        h_home_gp = float(int(h_row.get("home") or 0))
        h_away_gp = float(int(h_row.get("away") or 0))
        a_home_gp = float(int(a_row.get("home") or 0))
        a_away_gp = float(int(a_row.get("away") or 0))

        h_home_att = (int(h_row.get("goalsForHome") or 0) + prior_games * lg_avg_home) / (h_home_gp + prior_games)
        h_home_def = (int(h_row.get("goalsAgainstHome") or 0) + prior_games * lg_avg_away) / (h_home_gp + prior_games)
        h_away_att = (int(h_row.get("goalsForAway") or 0) + prior_games * lg_avg_away) / (h_away_gp + prior_games)
        h_away_def = (int(h_row.get("goalsAgainstAway") or 0) + prior_games * lg_avg_home) / (h_away_gp + prior_games)

        a_home_att = (int(a_row.get("goalsForHome") or 0) + prior_games * lg_avg_home) / (a_home_gp + prior_games)
        a_home_def = (int(a_row.get("goalsAgainstHome") or 0) + prior_games * lg_avg_away) / (a_home_gp + prior_games)
        a_away_att = (int(a_row.get("goalsForAway") or 0) + prior_games * lg_avg_away) / (a_away_gp + prior_games)
        a_away_def = (int(a_row.get("goalsAgainstAway") or 0) + prior_games * lg_avg_home) / (a_away_gp + prior_games)

        return Fixture(
            fixture_id=f"sr:match:{numeric_id}",
            league=league_name,
            league_tier=self._infer_league_tier(tourney, league_tier_override),
            league_size=league_size,
            league_avg_home_goals=lg_avg_home,
            league_avg_away_goals=lg_avg_away,
            kickoff=kickoff,
            is_derby=bool(match.get("localderby", False)),
            home=TeamMetrics(
                name=home_info.get("name") or home_info.get("mediumname", "Home"),
                rank=home_rank,
                last_5=h_form,
                goals_last_5=h_gf5,
                goals_conceded_last_5=h_ga5,
                avg_total_goals_last_5=h_avg_tg,
                over_15_rate_last_5=h_o15,
                xg_last_5=float(h_gf5),
                home_attack_rate=round(h_home_att, 3),
                home_concede_rate=round(h_home_def, 3),
                away_attack_rate=round(h_away_att, 3),
                away_concede_rate=round(h_away_def, 3),
            ),
            away=TeamMetrics(
                name=away_info.get("name") or away_info.get("mediumname", "Away"),
                rank=away_rank,
                last_5=a_form,
                goals_last_5=a_gf5,
                goals_conceded_last_5=a_ga5,
                avg_total_goals_last_5=a_avg_tg,
                over_15_rate_last_5=a_o15,
                xg_last_5=float(a_gf5),
                home_attack_rate=round(a_home_att, 3),
                home_concede_rate=round(a_home_def, 3),
                away_attack_rate=round(a_away_att, 3),
                away_concede_rate=round(a_away_def, 3),
            ),
            h2h_played=h2h_played,
            h2h_draws=h2h_draws,
            h2h_underdog_wins_last_3=underdog_wins_3,
            h2h_consecutive_no_draws=no_draws,
        )


    def fetch_daily_fixtures(
        self,
        date_str: str,
        max_fixtures: int = 15,
    ) -> list[Fixture]:
        """Discovers the full daily slate for date_str via Football.com feeds and search."""
        self.last_discovery_error = None
        cache_key = f"sr_daily_event_ids_v2_{date_str}"
        event_ids: list[str] = []
        cached_ids = get_cached(date_str, cache_key)
        if isinstance(cached_ids, list):
            event_ids = [str(e) for e in cached_ids if "sr:match:" in str(e)]

        seen: set[str] = set(event_ids)
        now_utc = datetime.now(timezone.utc)
        day_start = datetime.fromisoformat(f"{date_str}T00:00:00+00:00")
        day_end_ms = int((day_start + timedelta(days=1)).timestamp() * 1000)
        start_floor_ms = max(
            int(now_utc.timestamp() * 1000),
            int(day_start.timestamp() * 1000),
        )

        def _extract_fb_events(node: Any) -> None:
            if isinstance(node, dict):
                eid = str(node.get("eventId") or "")
                if eid.startswith("sr:match:") and eid not in seen:
                    raw_ts = int(node.get("estimateStartTime") or 0)
                    if raw_ts > 0:
                        start_ms = raw_ts if raw_ts > 10**11 else raw_ts * 1000
                        if start_floor_ms <= start_ms < day_end_ms:
                            seen.add(eid)
                            event_ids.append(eid)
                    else:
                        seen.add(eid)
                        event_ids.append(eid)
                for val in node.values():
                    _extract_fb_events(val)
            elif isinstance(node, list):
                for item in node:
                    _extract_fb_events(item)

        # 1. Pull full upcoming tournament pages via DoH-protected _request_with_retry
        if not event_ids:
            feed_calls = [
                (
                    f"{fb_client_mod.BASE_URL}/factsCenter/pcUpcomingEvents",
                    {"sportId": "sr:sport:1", "marketId": "1,18,10", "pageSize": 100, "pageNum": 1, "timeline": 48},
                ),
                (
                    f"{fb_client_mod.BASE_URL}/factsCenter/pcUpcomingEvents",
                    {"sportId": "sr:sport:1", "marketId": "1,18,10", "pageSize": 100, "pageNum": 2, "timeline": 48},
                ),
                (
                    f"{fb_client_mod.BASE_URL}/factsCenter/liveOrPrematchEvents",
                    {"sportId": "sr:sport:1", "marketId": "1,18,10", "pageSize": 100, "pageNum": 1, "timeline": 48},
                ),
            ]
            for url, params in feed_calls:
                try:
                    resp = fb_client_mod._request_with_retry("GET", url, params=params, timeout=8)
                    _extract_fb_events(resp.json())
                except Exception as exc:
                    if not self.last_discovery_error:
                        self.last_discovery_error = f"{url.split('/')[-1]}: {exc}"
                if len(event_ids) >= max_fixtures * 3:
                    break

        # 2. Top up via search_events across broad club prefixes if needed
        if len(event_ids) < max_fixtures * 2:
            keywords = (
                "FC", "United", "SC", "AC", "Real", "Club", "City",
                "Athletic", "Sporting", "CD", "CF", "SV", "AS", "CA",
                "CS", "Al", "El", "Inter", "Olympique", "Atletico",
            )
            for kw in keywords:
                try:
                    _extract_fb_events(fb_client_mod.search_events(kw))
                except Exception as exc:
                    if not self.last_discovery_error:
                        self.last_discovery_error = f"search_events('{kw}'): {exc}"
                if len(event_ids) >= max_fixtures * 3:
                    break

        if event_ids:
            set_cached(date_str, cache_key, event_ids)

        fixtures: list[Fixture] = []
        for eid in event_ids[: max_fixtures * 4]:
            if len(fixtures) >= max_fixtures:
                break
            try:
                fx = self.build_fixture_from_event_id(eid, date_str)
                if fx is None:
                    continue
                if fx.kickoff.date().isoformat() != date_str or fx.kickoff <= now_utc:
                    continue
                fixtures.append(fx)
            except Exception:
                continue

        return fixtures    