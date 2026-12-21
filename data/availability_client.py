import gzip
import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Optional

from utils.team_registry import normalize_team_name, team_similarity
from curl_cffi import requests as cffi_requests

from data.cache import get_cached, set_cached
from models.domain import (
    AbsenceStatus,
    Fixture,
    LineupStatus,
    PlayerAbsence,
    PlayerPosition,
    TeamMetrics,
)

ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/all/scoreboard"
ESPN_SUMMARY_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SPORTRADAR_TIMELINE_URL = (
    "https://stats.fn.sportradar.com/common/en/Etc:UTC/gismo/match_timeline"
)

_SHARED_FX_CACHE_SLUGS: tuple[str, ...] = (
    "uefa.europa.conf",
    "uefa.europa",
    "uefa.champions",
    "uefa.wchampions",
    "all",
)

_NOISE_TOKENS = re.compile(
    r"\b(fc|cf|sc|ac|afc|bfc|sfc|fk|sk|bk|if|ik|cd|ca|ud|sd|rc|rcd|as|us|ss|vfl|vfb|tsv|fsv|sv|kv|krc|club|united|city|sporting|athletic|atletico|women|w)\b",
    re.IGNORECASE,
)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


_LINEUP_RANK: dict[LineupStatus, int] = {
    "UNCONFIRMED": 0,
    "PREDICTED": 1,
    "CONFIRMED": 2,
}


def _upgrade_lineup_status(current: LineupStatus, candidate: LineupStatus) -> LineupStatus:
    return candidate if _LINEUP_RANK[candidate] > _LINEUP_RANK[current] else current


def _merge_absences(
    primary: list[PlayerAbsence],
    extra: list[PlayerAbsence],
) -> list[PlayerAbsence]:
    merged = list(primary)
    seen = {
        re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", p.name).lower())
        for p in primary
    }
    for item in extra:
        key = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", item.name).lower())
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        merged.append(item)
    return merged

def _short_err(err: str, limit: int = 110) -> str:
    cleaned = err.split(" See https://curl.se/")[0].strip()
    return cleaned if len(cleaned) <= limit else f"{cleaned[:limit]}..."


def _clean_team_name(name: str) -> str:
    return normalize_team_name(name)


def _team_similarity(a: str, b: str) -> float:
    return team_similarity(a, b)

def _map_position(raw_pos: Any) -> PlayerPosition:
    text = str(raw_pos or "").strip().lower()
    if text in ("g", "gk") or any(k in text for k in ("keeper", "goalkeeper")):
        return "GK"
    if text in ("d", "cb", "lb", "rb", "wb") or any(k in text for k in ("def", "back")):
        return "DEF"
    if text in ("f", "cf", "st", "lw", "rw") or any(
        k in text for k in ("att", "fwd", "forward", "strik", "wing")
    ):
        return "FWD"
    return "MID"


def _map_absence_status(raw_type: Any, reason_text: str) -> AbsenceStatus:
    combined = f"{raw_type or ''} {reason_text}".lower()
    if any(k in combined for k in ("susp", "red card", "yellow card", "ban")):
        return "SUSPENDED"
    if any(k in combined for k in ("doubt", "questionable", "fitness test", "knock", "day-to-day")):
        return "DOUBTFUL"
    return "OUT"


def player_absence_impact(p: PlayerAbsence) -> float:
    """
    Weighted on-pitch impact score for a single missing player (0.0 to ~1.0).
    Fringe players with low minutes_share and low goal involvement score < 0.25.
    """
    mins = max(0.0, min(1.0, float(p.minutes_share)))
    gi = max(0.0, min(1.0, float(p.goal_involvement_share)))
    status_mult = 0.50 if p.status == "DOUBTFUL" else 1.0
    rep_penalty = max(0.10, min(1.0, 1.0 - float(p.replacement_quality) * 0.5))

    if p.position in ("FWD", "MID"):
        base = 0.65 * mins + 0.35 * min(1.0, gi * 2.5)
    else:
        base = 0.85 * mins + 0.15 * min(1.0, gi * 2.5)

    return round(base * status_mult * rep_penalty, 3)


def summarize_team_availability(absences: list[PlayerAbsence]) -> dict[str, Any]:
    """
    Classifies a team's absences by summed impact score instead of raw headcount.
    """
    scored = [(p.name, p.position, player_absence_impact(p)) for p in absences]
    total_impact = round(sum(s for _, _, s in scored), 3)
    meaningful = [item for item in scored if item[2] >= 0.25]

    if total_impact < 0.25:
        label = "FULL_STRENGTH"
        att_mult, def_mult = 1.0, 1.0
    elif total_impact < 0.85:
        label = "MINOR_ROTATION"
        att_mult, def_mult = 0.97, 1.02
    elif total_impact < 1.60:
        label = "KEY_ABSENCE"
        att_mult, def_mult = 0.93, 1.06
    else:
        label = "MAJOR_CRISIS"
        att_mult, def_mult = 0.88, 1.12

    return {
        "label": label,
        "total_impact": total_impact,
        "meaningful_absences": meaningful,
        "attack_lambda_mult": att_mult,
        "defense_lambda_mult": def_mult,
    }


def _parse_espn_events_index(raw_events: list[Any], fallback_slug: str = "all") -> list[dict[str, str]]:
    index: list[dict[str, str]] = []
    for ev in raw_events:
        ev_dict = _as_dict(ev)
        ev_id = str(ev_dict.get("id") or "").strip()
        comps = _as_list(ev_dict.get("competitions"))
        if not ev_id or not comps:
            continue
        comp0 = _as_dict(comps[0])
        competitors = _as_list(comp0.get("competitors"))
        if len(competitors) < 2:
            continue

        home_name = away_name = home_id = away_id = ""
        for c in competitors:
            c_dict = _as_dict(c)
            t_obj = _as_dict(c_dict.get("team"))
            t_name = str(
                t_obj.get("displayName")
                or t_obj.get("shortDisplayName")
                or t_obj.get("name")
                or ""
            ).strip()
            t_id = str(t_obj.get("id") or "").strip()
            if c_dict.get("homeAway") == "home":
                home_name, home_id = t_name, t_id
            elif c_dict.get("homeAway") == "away":
                away_name, away_id = t_name, t_id

        lg_obj = _as_dict(ev_dict.get("league"))
        lg_slug = str(lg_obj.get("slug") or fallback_slug or "all").strip()
        if home_name and away_name:
            index.append(
                {
                    "event_id": ev_id,
                    "home": home_name,
                    "away": away_name,
                    "home_id": home_id,
                    "away_id": away_id,
                    "league_slug": lg_slug,
                }
            )
    return index


def _extract_event_meta_from_summary(summary: dict[str, Any]) -> dict[str, str]:
    header = _as_dict(summary.get("header"))
    hdr_league = _as_dict(header.get("league"))
    league_slug = str(hdr_league.get("slug") or "all").strip()

    home_id = away_id = ""
    for r_block in _as_list(summary.get("rosters")):
        r_dict = _as_dict(r_block)
        side = str(r_dict.get("homeAway") or "").strip().lower()
        t_id = str(_as_dict(r_dict.get("team")).get("id") or "").strip()
        if side == "home" and t_id:
            home_id = t_id
        elif side == "away" and t_id:
            away_id = t_id

    if not home_id or not away_id:
        comps = _as_list(header.get("competitions"))
        comp0 = _as_dict(comps[0]) if comps else {}
        for c in _as_list(comp0.get("competitors")):
            c_dict = _as_dict(c)
            side = str(c_dict.get("homeAway") or "").strip().lower()
            t_id = str(_as_dict(c_dict.get("team")).get("id") or "").strip()
            if side == "home" and t_id and not home_id:
                home_id = t_id
            elif side == "away" and t_id and not away_id:
                away_id = t_id

    return {"home_id": home_id, "away_id": away_id, "league_slug": league_slug}


def _extract_espn_starter_names(summary: dict[str, Any]) -> tuple[list[str], list[str]]:
    home_xi: list[str] = []
    away_xi: list[str] = []
    for r_block in _as_list(summary.get("rosters")):
        r_dict = _as_dict(r_block)
        side = str(r_dict.get("homeAway") or "").strip().lower()
        names: list[str] = []
        for p in _as_list(r_dict.get("roster")):
            pd = _as_dict(p)
            if pd.get("starter") is not True:
                continue
            athlete = _as_dict(pd.get("athlete"))
            name = str(
                athlete.get("displayName")
                or athlete.get("fullName")
                or athlete.get("name")
                or athlete.get("shortName")
                or pd.get("displayName")
                or pd.get("name")
                or ""
            ).strip()
            if name:
                names.append(name)
        if len(names) >= 11:
            if side == "home":
                home_xi = names[:11]
            elif side == "away":
                away_xi = names[:11]
    return home_xi, away_xi


class AvailabilityClient:
    """
    Fetches structured pre-match injury/suspension lists and T-60m confirmed starting XIs
    from ESPN's public Soccer API (with cached espn:<id> fast-path & OS-DNS fallback)
    and Sportradar Gismo fallback.
    """

    def __init__(self, fotmob_client: Optional[Any] = None) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {"Accept": "application/json"}
        self.fotmob_client = fotmob_client
        self._espn_slate_cache: dict[str, list[dict[str, str]]] = {}
        self._espn_summary_cache: dict[str, dict[str, Any]] = {}
        self._espn_team_inj_cache: dict[str, list[PlayerAbsence]] = {}
        self._scoreboard_net_failures: int = 0
        self._last_team_inj_error: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_status: str = "Not run"

    def _get_json(
        self,
        url: str,
        params: Optional[dict[str, Any]] = None,
        timeout: int = 6,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Tries curl_cffi (with 1 retry), then falls back to stdlib urllib (OS DNS resolver)."""
        last_exc: Optional[str] = None
        for attempt in range(2):
            try:
                resp = self.session.get(
                    url,
                    params=params,
                    headers=self.headers,
                    timeout=timeout,
                )
                if resp.status_code != 200:
                    return None, f"HTTP {resp.status_code}"
                return _as_dict(resp.json()), None
            except Exception as exc:
                last_exc = _short_err(str(exc))
                if attempt == 0:
                    time.sleep(0.3)

        # Fallback to OS DNS via stdlib urllib when curl_cffi fails DNS resolution
        try:
            full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
            req = urllib.request.Request(
                full_url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as u_resp:
                if u_resp.status != 200:
                    return None, f"HTTP {u_resp.status}"
                raw_bytes = u_resp.read()
                if str(u_resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                    raw_bytes = gzip.decompress(raw_bytes)
                return _as_dict(json.loads(raw_bytes.decode("utf-8"))), None
        except Exception as exc:
            return None, _short_err(f"{exc} (after {last_exc})" if last_exc else str(exc))

    def _load_shared_fx_cache(self, date_str: str) -> list[dict[str, str]]:
        """Reuses raw scoreboard caches written by ESPNFixtureClient to avoid extra DNS lookups."""
        compact = date_str.replace("-", "")
        merged: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for slug in _SHARED_FX_CACHE_SLUGS:
            raw_cached = get_cached(date_str, f"espn_fx_sb_{slug}_{compact}")
            if not isinstance(raw_cached, list) or not raw_cached:
                continue
            for item in _parse_espn_events_index(raw_cached, fallback_slug=slug):
                eid = item["event_id"]
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    merged.append(item)
        return merged

    def fetch_espn_scoreboard(self, date_str: str) -> list[dict[str, str]]:
        self.last_error = None
        if date_str in self._espn_slate_cache:
            return self._espn_slate_cache[date_str]

        compact = date_str.replace("-", "")
        cache_key = f"espn_soccer_slate_{compact}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list) and cached:
            cleaned = [m for m in cached if isinstance(m, dict)]
            self._espn_slate_cache[date_str] = cleaned
            return cleaned

        shared = self._load_shared_fx_cache(date_str)
        if shared:
            self._espn_slate_cache[date_str] = shared
            return shared

        if self._scoreboard_net_failures >= 2:
            self.last_error = "ESPN scoreboard skipped after repeated network/DNS failures"
            return []

        payload, err = self._get_json(ESPN_SCOREBOARD_URL, params={"dates": compact}, timeout=6)
        if err or payload is None:
            self._scoreboard_net_failures += 1
            self.last_error = f"ESPN scoreboard error: {err or 'empty response'}"
            return []

        index = _parse_espn_events_index(_as_list(payload.get("events")))
        if index:
            self._scoreboard_net_failures = 0
            set_cached(date_str, cache_key, index)
            self._espn_slate_cache[date_str] = index
        return index

    def resolve_espn_event(self, home: str, away: str, date_str: str) -> Optional[dict[str, str]]:
        index = self.fetch_espn_scoreboard(date_str)
        if not index:
            return None

        target_h = _clean_team_name(home)
        target_a = _clean_team_name(away)
        best_match: Optional[dict[str, str]] = None
        best_score = 0.0

        for item in index:
            cand_h = _clean_team_name(item.get("home", ""))
            cand_a = _clean_team_name(item.get("away", ""))
            h_sim = _team_similarity(target_h, cand_h)
            a_sim = _team_similarity(target_a, cand_a)
            if h_sim < 0.55 or a_sim < 0.55:
                continue
            score = (h_sim + a_sim) / 2.0
            if score > best_score:
                best_score = score
                best_match = item

        return best_match if best_score >= 0.65 else None

    def fetch_espn_summary(
        self,
        event_id: str,
        league_slug: str,
        date_str: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        if not force_refresh and event_id in self._espn_summary_cache:
            return self._espn_summary_cache[event_id]

        cache_key = f"espn_summary_{event_id}"
        cached = get_cached(date_str, cache_key)
        stale_cached = cached if isinstance(cached, dict) and cached else {}
        if not force_refresh and stale_cached:
            self._espn_summary_cache[event_id] = stale_cached
            return stale_cached

        slug = league_slug if league_slug and league_slug != "None" else "all"
        payload, err = self._get_json(
            f"{ESPN_SUMMARY_BASE}/{slug}/summary",
            params={"event": event_id},
            timeout=6,
        )
        if payload:
            set_cached(date_str, cache_key, payload)
            self._espn_summary_cache[event_id] = payload
            return payload

        if err:
            self.last_error = f"ESPN summary error: {err}"
        if stale_cached:
            self._espn_summary_cache[event_id] = stale_cached
            return stale_cached
        return {}

    def _fetch_espn_team_injuries(
        self,
        team_id: str,
        league_slug: str,
        date_str: str,
    ) -> list[PlayerAbsence]:
        if not team_id or not league_slug or league_slug in ("all", "None"):
            return []
        cache_key = f"espn_team_inj_{league_slug}_{team_id}"
        if cache_key in self._espn_team_inj_cache:
            return self._espn_team_inj_cache[cache_key]

        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list):
            parsed_cached = [PlayerAbsence.model_validate(x) for x in cached if isinstance(x, dict)]
            self._espn_team_inj_cache[cache_key] = parsed_cached
            return parsed_cached

        data, err = self._get_json(
            f"{ESPN_SUMMARY_BASE}/{league_slug}/teams/{team_id}/injuries",
            timeout=5,
        )
        if err or data is None:
            # Do not cache empty lists on network/DNS errors
            if err and err != "HTTP 404":
                self._last_team_inj_error = err
            return []

        absences = self._parse_espn_injury_items(_as_list(data.get("injuries")))
        set_cached(date_str, cache_key, [a.model_dump() for a in absences])
        self._espn_team_inj_cache[cache_key] = absences
        return absences

    @staticmethod
    def _parse_espn_injury_items(items: list[Any]) -> list[PlayerAbsence]:
        absences: list[PlayerAbsence] = []
        for entry in items:
            entry_dict = _as_dict(entry)
            if not entry_dict:
                continue
            athlete = _as_dict(entry_dict.get("athlete"))
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            if not name:
                continue
            pos_obj = _as_dict(athlete.get("position"))
            pos = _map_position(pos_obj.get("abbreviation") or pos_obj.get("name"))
            raw_status = str(entry_dict.get("status") or "").strip()
            details = _as_dict(entry_dict.get("details"))
            reason = str(
                details.get("type")
                or entry_dict.get("longComment")
                or entry_dict.get("shortComment")
                or raw_status
                or "Unavailable"
            ).strip()
            status = _map_absence_status(raw_status, reason)
            absences.append(
                PlayerAbsence(
                    name=name,
                    position=pos,
                    status=status,
                    reason=reason[:80],
                    minutes_share=0.20,  # conservative default when feed omits minutes
                    goal_involvement_share=0.05 if pos in ("FWD", "MID") else 0.01,
                    replacement_quality=0.65,
                )
            )
        return absences

    def parse_espn_summary(
        self,
        summary: dict[str, Any],
        home_id: str,
        away_id: str,
        league_slug: str,
        date_str: str,
    ) -> tuple[
        list[PlayerAbsence],
        LineupStatus,
        Optional[int],
        list[PlayerAbsence],
        LineupStatus,
        Optional[int],
    ]:
        h_abs: list[PlayerAbsence] = []
        a_abs: list[PlayerAbsence] = []

        header = _as_dict(summary.get("header"))
        hdr_league = _as_dict(header.get("league"))
        resolved_slug = str(hdr_league.get("slug") or league_slug or "all").strip()

        for grp in _as_list(summary.get("injuries")):
            grp_dict = _as_dict(grp)
            if not grp_dict:
                continue
            t_obj = _as_dict(grp_dict.get("team"))
            tid = str(t_obj.get("id") or "").strip()
            inj_list = _as_list(grp_dict.get("injuries"))
            parsed = self._parse_espn_injury_items(inj_list)
            if tid and tid == home_id:
                h_abs.extend(parsed)
            elif tid and tid == away_id:
                a_abs.extend(parsed)

        if not h_abs and home_id:
            h_abs = self._fetch_espn_team_injuries(home_id, resolved_slug, date_str)
        if not a_abs and away_id:
            a_abs = self._fetch_espn_team_injuries(away_id, resolved_slug, date_str)

        h_status: LineupStatus = "UNCONFIRMED"
        a_status: LineupStatus = "UNCONFIRMED"
        h_starters: Optional[int] = None
        a_starters: Optional[int] = None

        for r_block in _as_list(summary.get("rosters")):
            r_dict = _as_dict(r_block)
            if not r_dict:
                continue
            side = str(r_dict.get("homeAway") or "").strip().lower()
            roster_list = _as_list(r_dict.get("roster"))
            if not roster_list:
                continue
            starters = [p for p in roster_list if _as_dict(p).get("starter") is True]
            if len(starters) >= 11:
                if side == "home":
                    h_status = "CONFIRMED"
                    h_starters = 11
                elif side == "away":
                    a_status = "CONFIRMED"
                    a_starters = 11

        return h_abs, h_status, h_starters, a_abs, a_status, a_starters

    def _fetch_sportradar_availability(
        self,
        fixture: Fixture,
        date_str: str,
    ) -> Optional[Fixture]:
        if not fixture.fixture_id.startswith("sr:match:"):
            return None
        numeric_id = fixture.fixture_id.split(":")[-1]
        cache_key = f"sr_lineup_{numeric_id}"
        mins_to_ko = (fixture.kickoff - datetime.now(timezone.utc)).total_seconds() / 60.0
        force_refresh = 0 <= mins_to_ko <= 75

        payload: dict[str, Any] = {}
        if not force_refresh:
            cached = get_cached(date_str, cache_key)
            if isinstance(cached, dict) and cached:
                payload = cached

        if not payload:
            token = os.getenv("SPORTRADAR_TOKEN", "")
            params = {"T": token} if token else {}
            try:
                resp = self.session.get(
                    f"{SPORTRADAR_TIMELINE_URL}/{numeric_id}",
                    params=params,
                    headers={"Accept": "application/json", "Referer": "https://www.football.com/"},
                    timeout=5,
                )
                if resp.status_code != 200:
                    return None
                payload = _as_dict(resp.json())
                if payload:
                    set_cached(date_str, cache_key, payload)
            except Exception:
                return None

        docs = _as_list(payload.get("doc"))
        if not docs:
            return None
        doc0 = _as_dict(docs[0])
        data = _as_dict(doc0.get("data"))
        if not data:
            return None

        lineup = _as_dict(data.get("lineup"))
        if not lineup:
            return None

        is_confirmed = lineup.get("confirmed") is not False

        def _parse_sr_side(
            side_key: str,
        ) -> tuple[list[PlayerAbsence], LineupStatus, Optional[int]]:
            side_obj = _as_dict(lineup.get(side_key))
            absences: list[PlayerAbsence] = []
            missing = _as_list(side_obj.get("missing_players") or side_obj.get("sidelined"))
            for m in missing:
                m_dict = _as_dict(m)
                if not m_dict:
                    continue
                raw_player = m_dict.get("player")
                p_obj = _as_dict(raw_player) if isinstance(raw_player, dict) else m_dict
                p_name = str(p_obj.get("name") or "").strip()
                if not p_name:
                    continue
                reason = str(m_dict.get("reason") or m_dict.get("type") or "Unavailable").strip()
                pos = _map_position(p_obj.get("position") or p_obj.get("type"))
                status = _map_absence_status(reason, reason)
                absences.append(
                    PlayerAbsence(
                        name=p_name,
                        position=pos,
                        status=status,
                        reason=reason,
                        minutes_share=0.75,
                        goal_involvement_share=0.18 if pos in ("FWD", "MID") else 0.03,
                        replacement_quality=0.55,
                    )
                )

            starters = _as_list(side_obj.get("starting_lineup"))
            if len(starters) >= 11:
                status_val: LineupStatus = "CONFIRMED" if is_confirmed else "PREDICTED"
                return absences, status_val, 11
            return absences, "UNCONFIRMED", None

        h_abs, h_status, h_count = _parse_sr_side("home")
        a_abs, a_status, a_count = _parse_sr_side("away")
        if (
            not h_abs
            and not a_abs
            and h_status == "UNCONFIRMED"
            and a_status == "UNCONFIRMED"
        ):
            return None

        self.last_status = (
            f"SR Gismo #{numeric_id}: {len(h_abs) + len(a_abs)} out ({h_status}/{a_status})"
        )
        updated_home = TeamMetrics.model_validate(
            {
                **fixture.home.model_dump(),
                "absences": [p.model_dump() for p in h_abs],
                "lineup_status": h_status,
                "confirmed_starters_count": h_count,
            }
        )
        updated_away = TeamMetrics.model_validate(
            {
                **fixture.away.model_dump(),
                "absences": [p.model_dump() for p in a_abs],
                "lineup_status": a_status,
                "confirmed_starters_count": a_count,
            }
        )
        return fixture.model_copy(update={"home": updated_home, "away": updated_away})

    def _apply_fotmob_overlay(
        self,
        fixture: Fixture,
        date_str: str,
        base_status: str,
    ) -> Fixture:
        if self.fotmob_client is None:
            self.last_status = base_status
            return fixture

        need_fm = (
            fixture.home.lineup_status != "CONFIRMED"
            or fixture.away.lineup_status != "CONFIRMED"
            or (len(fixture.home.absences) + len(fixture.away.absences)) == 0
        )
        if not need_fm:
            self.last_status = base_status
            return fixture

        try:
            fm = self.fotmob_client.fetch_fixture_lineup(fixture, date_str)
        except Exception as exc:
            self.last_status = f"{base_status} | FotMob err: {type(exc).__name__}: {exc}"
            return fixture

        if fm is None:
            fm_err = getattr(self.fotmob_client, "last_error", None) or "no match/lineup data"
            self.last_status = f"{base_status} | FotMob: {fm_err}"
            return fixture

        h_abs = _merge_absences(fixture.home.absences, fm.home_absences)
        a_abs = _merge_absences(fixture.away.absences, fm.away_absences)
        h_status = _upgrade_lineup_status(fixture.home.lineup_status, fm.home_status)
        a_status = _upgrade_lineup_status(fixture.away.lineup_status, fm.away_status)
        h_count = 11 if h_status == "CONFIRMED" else None
        a_count = 11 if a_status == "CONFIRMED" else None

        forms = (
            f" {fm.home_formation}/{fm.away_formation}"
            if fm.home_formation or fm.away_formation
            else ""
        )
        self.last_status = (
            f"FotMob #{fm.match_id} [{fm.lineup_type}{forms}]: "
            f"{len(h_abs) + len(a_abs)} out ({h_status}/{a_status}) | {base_status}"
        )

        h_xi = (
            fixture.home.lineup_xi
            if fixture.home.lineup_status == "CONFIRMED" and fixture.home.lineup_xi
            else (list(fm.home_starters[:11]) if fm.home_starters else list(fixture.home.lineup_xi))
        )
        a_xi = (
            fixture.away.lineup_xi
            if fixture.away.lineup_status == "CONFIRMED" and fixture.away.lineup_xi
            else (list(fm.away_starters[:11]) if fm.away_starters else list(fixture.away.lineup_xi))
        )
        
        updated_home = TeamMetrics.model_validate(
            {
                **fixture.home.model_dump(),
                "absences": [p.model_dump() for p in h_abs],
                "lineup_status": h_status,
                "confirmed_starters_count": h_count,
                "lineup_xi": h_xi,
            }
        )
        updated_away = TeamMetrics.model_validate(
            {
                **fixture.away.model_dump(),
                "absences": [p.model_dump() for p in a_abs],
                "lineup_status": a_status,
                "confirmed_starters_count": a_count,
                "lineup_xi": a_xi,
            }
        )
        return fixture.model_copy(update={"home": updated_home, "away": updated_away})

    def enrich_fixture_availability(self, fixture: Fixture, date_str: str) -> Fixture:
        self.last_error = None
        self._last_team_inj_error = None
        mins_to_ko = (fixture.kickoff - datetime.now(timezone.utc)).total_seconds() / 60.0
        force_refresh = 0 <= mins_to_ko <= 75

        ev_id = ""
        lg_slug = "all"
        home_id = ""
        away_id = ""
        summary: dict[str, Any] = {}

        if fixture.fixture_id.startswith("espn:"):
            ev_id = fixture.fixture_id.split(":", 1)[1].strip()
            summary = self.fetch_espn_summary(ev_id, "all", date_str, force_refresh=force_refresh)
            if summary:
                meta = _extract_event_meta_from_summary(summary)
                home_id = meta["home_id"]
                away_id = meta["away_id"]
                lg_slug = meta["league_slug"]
        else:
            matched_event = self.resolve_espn_event(fixture.home.name, fixture.away.name, date_str)
            if matched_event:
                ev_id = matched_event["event_id"]
                lg_slug = matched_event.get("league_slug", "all")
                home_id = matched_event.get("home_id", "")
                away_id = matched_event.get("away_id", "")
                summary = self.fetch_espn_summary(
                    ev_id, lg_slug, date_str, force_refresh=force_refresh
                )

        if summary and ev_id:
            h_xi_espn, a_xi_espn = _extract_espn_starter_names(summary)
            h_abs, h_status, h_count, a_abs, a_status, a_count = self.parse_espn_summary(
                summary,
                home_id,
                away_id,
                lg_slug,
                date_str,
            )
            total_out = len(h_abs) + len(a_abs)
            inj_suffix = (
                f" [team injuries error: {self._last_team_inj_error}]"
                if self._last_team_inj_error and total_out == 0
                else ""
            )
            base_status = f"ESPN #{ev_id}: {total_out} out ({h_status}/{a_status}){inj_suffix}"

            if h_abs or a_abs or h_status != "UNCONFIRMED" or a_status != "UNCONFIRMED":
                updated_home = TeamMetrics.model_validate(
                    {
                        **fixture.home.model_dump(),
                        "absences": [p.model_dump() for p in h_abs],
                        "lineup_status": h_status,
                        "confirmed_starters_count": h_count,
                        "lineup_xi": h_xi_espn or list(fixture.home.lineup_xi)
                    }
                )
                updated_away = TeamMetrics.model_validate(
                    {
                        **fixture.away.model_dump(),
                        "absences": [p.model_dump() for p in a_abs],
                        "lineup_status": a_status,
                        "confirmed_starters_count": a_count,
                        "lineup_xi": a_xi_espn or list(fixture.away.lineup_xi)
                    }
                )
                fixture = fixture.model_copy(update={"home": updated_home, "away": updated_away})
            return self._apply_fotmob_overlay(fixture, date_str, base_status)

        sr_fallback = self._fetch_sportradar_availability(fixture, date_str)
        if sr_fallback is not None:
            return self._apply_fotmob_overlay(sr_fallback, date_str, self.last_status)

        base_status = (
            self.last_error
            or f"ESPN Unmatched ({fixture.home.name} vs {fixture.away.name})"
        )
        return self._apply_fotmob_overlay(fixture, date_str, base_status)

    
# Backwards-compatible alias for existing imports
FotMobAvailabilityClient = AvailabilityClient