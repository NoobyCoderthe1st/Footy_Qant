import os
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Optional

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

_NOISE_TOKENS = re.compile(
    r"\b(fc|cf|sc|ac|afc|bfc|sfc|fk|sk|bk|if|ik|cd|ca|ud|sd|rc|rcd|as|us|ss|vfl|vfb|tsv|fsv|sv|kv|krc|club|united|city|sporting|athletic|atletico|women|w)\b",
    re.IGNORECASE,
)


def _clean_team_name(name: str) -> str:
    deaccented = "".join(
        ch for ch in unicodedata.normalize("NFKD", name) if not unicodedata.combining(ch)
    )
    cleaned = re.sub(r"[^a-z0-9\s]", " ", deaccented.lower())
    cleaned = _NOISE_TOKENS.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _team_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.90

    toks_a = a.split()
    toks_b = b.split()
    # Handle initial-abbreviated prefixes like "g osaka" <-> "gamba osaka"
    if len(toks_a) >= 2 and len(toks_b) >= 2 and toks_a[-1] == toks_b[-1]:
        if toks_a[0][0] == toks_b[0][0] and (len(toks_a[0]) == 1 or len(toks_b[0]) == 1):
            return 0.92

    return SequenceMatcher(None, a, b).ratio()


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


class AvailabilityClient:
    """
    Fetches structured pre-match injury/suspension lists and T-60m confirmed starting XIs
    from ESPN's public Soccer API with Sportradar Gismo fallback.
    """

    def __init__(self) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {"Accept": "application/json"}
        self._espn_slate_cache: dict[str, list[dict[str, str]]] = {}
        self._espn_summary_cache: dict[str, dict[str, Any]] = {}
        self._espn_team_inj_cache: dict[str, list[PlayerAbsence]] = {}
        self.last_error: Optional[str] = None
        self.last_status: str = "Not run"

    def fetch_espn_scoreboard(self, date_str: str) -> list[dict[str, str]]:
        if date_str in self._espn_slate_cache:
            return self._espn_slate_cache[date_str]

        compact = date_str.replace("-", "")
        cache_key = f"espn_soccer_slate_{compact}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list) and cached:
            cleaned = [m for m in cached if isinstance(m, dict)]
            self._espn_slate_cache[date_str] = cleaned
            return cleaned

        try:
            resp = self.session.get(
                ESPN_SCOREBOARD_URL,
                params={"dates": compact},
                headers=self.headers,
                timeout=6,
            )
            if resp.status_code != 200:
                self.last_error = f"ESPN scoreboard HTTP {resp.status_code}"
                self._espn_slate_cache[date_str] = []
                return []
            payload: dict[str, Any] = resp.json()
        except Exception as exc:
            self.last_error = f"ESPN scoreboard error: {exc}"
            self._espn_slate_cache[date_str] = []
            return []

        index: list[dict[str, str]] = []
        events = payload.get("events")
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ev_id = str(ev.get("id") or "").strip()
                comps = ev.get("competitions")
                if not ev_id or not isinstance(comps, list) or not comps:
                    continue
                comp0 = comps[0] if isinstance(comps[0], dict) else {}
                competitors = comp0.get("competitors")
                if not isinstance(competitors, list) or len(competitors) < 2:
                    continue

                home_name = away_name = home_id = away_id = ""
                for c in competitors:
                    if not isinstance(c, dict):
                        continue
                    t_obj = c.get("team") if isinstance(c.get("team"), dict) else {}
                    t_name = str(
                        t_obj.get("displayName") or t_obj.get("shortDisplayName") or t_obj.get("name") or ""
                    ).strip()
                    t_id = str(t_obj.get("id") or "").strip()
                    if c.get("homeAway") == "home":
                        home_name, home_id = t_name, t_id
                    elif c.get("homeAway") == "away":
                        away_name, away_id = t_name, t_id

                lg_obj = ev.get("league") if isinstance(ev.get("league"), dict) else {}
                lg_slug = str(lg_obj.get("slug") or "all").strip()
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

        if index:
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
        if not force_refresh:
            cached = get_cached(date_str, cache_key)
            if isinstance(cached, dict) and cached:
                self._espn_summary_cache[event_id] = cached
                return cached

        slug = league_slug if league_slug and league_slug != "None" else "all"
        try:
            resp = self.session.get(
                f"{ESPN_SUMMARY_BASE}/{slug}/summary",
                params={"event": event_id},
                headers=self.headers,
                timeout=6,
            )
            if resp.status_code != 200:
                self.last_error = f"ESPN summary HTTP {resp.status_code}"
                return {}
            payload: dict[str, Any] = resp.json()
            if isinstance(payload, dict) and payload:
                set_cached(date_str, cache_key, payload)
                self._espn_summary_cache[event_id] = payload
                return payload
        except Exception as exc:
            self.last_error = f"ESPN summary error: {exc}"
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

        absences: list[PlayerAbsence] = []
        try:
            resp = self.session.get(
                f"{ESPN_SUMMARY_BASE}/{league_slug}/teams/{team_id}/injuries",
                headers=self.headers,
                timeout=5,
            )
            if resp.status_code == 200:
                data: dict[str, Any] = resp.json()
                raw_inj = data.get("injuries") if isinstance(data.get("injuries"), list) else []
                absences = self._parse_espn_injury_items(raw_inj)
        except Exception:
            pass

        set_cached(date_str, cache_key, [a.model_dump() for a in absences])
        self._espn_team_inj_cache[cache_key] = absences
        return absences

    @staticmethod
    def _parse_espn_injury_items(items: list[Any]) -> list[PlayerAbsence]:
        absences: list[PlayerAbsence] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            athlete = entry.get("athlete") if isinstance(entry.get("athlete"), dict) else {}
            name = str(athlete.get("displayName") or athlete.get("shortName") or "").strip()
            if not name:
                continue
            pos_obj = athlete.get("position") if isinstance(athlete.get("position"), dict) else {}
            pos = _map_position(pos_obj.get("abbreviation") or pos_obj.get("name"))
            raw_status = str(entry.get("status") or "").strip()
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
            reason = str(
                details.get("type") or entry.get("longComment") or entry.get("shortComment") or raw_status or "Unavailable"
            ).strip()
            status = _map_absence_status(raw_status, reason)
            absences.append(
                PlayerAbsence(
                    name=name,
                    position=pos,
                    status=status,
                    reason=reason[:80],
                    minutes_share=0.75,
                    goal_involvement_share=0.18 if pos in ("FWD", "MID") else 0.03,
                    replacement_quality=0.55,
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

        # 1. Extract league slug from header if scoreboard omitted it
        header = summary.get("header") if isinstance(summary.get("header"), dict) else {}
        hdr_league = header.get("league") if isinstance(header.get("league"), dict) else {}
        resolved_slug = str(hdr_league.get("slug") or league_slug or "all").strip()

        # 2. Extract injuries from summary['injuries']
        raw_inj_groups = summary.get("injuries") if isinstance(summary.get("injuries"), list) else []
        for grp in raw_inj_groups:
            if not isinstance(grp, dict):
                continue
            t_obj = grp.get("team") if isinstance(grp.get("team"), dict) else {}
            tid = str(t_obj.get("id") or "").strip()
            inj_list = grp.get("injuries") if isinstance(grp.get("injuries"), list) else []
            parsed = self._parse_espn_injury_items(inj_list)
            if tid and tid == home_id:
                h_abs.extend(parsed)
            elif tid and tid == away_id:
                a_abs.extend(parsed)

        # 3. Supplement from team-level injuries endpoint if summary had none
        if not h_abs and home_id:
            h_abs = self._fetch_espn_team_injuries(home_id, resolved_slug, date_str)
        if not a_abs and away_id:
            a_abs = self._fetch_espn_team_injuries(away_id, resolved_slug, date_str)

        # 4. Extract T-60m confirmed starting XI from summary['rosters']
        h_status: LineupStatus = "UNCONFIRMED"
        a_status: LineupStatus = "UNCONFIRMED"
        h_starters: Optional[int] = None
        a_starters: Optional[int] = None

        rosters = summary.get("rosters") if isinstance(summary.get("rosters"), list) else []
        for r_block in rosters:
            if not isinstance(r_block, dict):
                continue
            side = str(r_block.get("homeAway") or "").strip().lower()
            roster_list = r_block.get("roster")
            if not isinstance(roster_list, list) or not roster_list:
                continue
            starters = [p for p in roster_list if isinstance(p, dict) and p.get("starter") is True]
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
                raw = resp.json()
                if isinstance(raw, dict):
                    payload = raw
                    set_cached(date_str, cache_key, payload)
            except Exception:
                return None

        docs = payload.get("doc")
        if not isinstance(docs, list) or not docs or not isinstance(docs[0], dict):
            return None
        data = docs[0].get("data")
        if not isinstance(data, dict):
            return None

        lineup = data.get("lineup") if isinstance(data.get("lineup"), dict) else {}
        if not lineup:
            return None

        is_confirmed = lineup.get("confirmed") is not False

        def _parse_sr_side(
            side_key: str,
        ) -> tuple[list[PlayerAbsence], LineupStatus, Optional[int]]:
            side_obj = lineup.get(side_key) if isinstance(lineup.get(side_key), dict) else {}
            absences: list[PlayerAbsence] = []
            missing = side_obj.get("missing_players") or side_obj.get("sidelined")
            if isinstance(missing, list):
                for m in missing:
                    if not isinstance(m, dict):
                        continue
                    p_obj = m.get("player") if isinstance(m.get("player"), dict) else m
                    p_name = str(p_obj.get("name") or "").strip()
                    if not p_name:
                        continue
                    reason = str(m.get("reason") or m.get("type") or "Unavailable").strip()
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

            starters = side_obj.get("starting_lineup")
            if isinstance(starters, list) and len(starters) >= 11:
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

    def enrich_fixture_availability(self, fixture: Fixture, date_str: str) -> Fixture:
        mins_to_ko = (fixture.kickoff - datetime.now(timezone.utc)).total_seconds() / 60.0
        force_refresh = 0 <= mins_to_ko <= 75

        matched_event = self.resolve_espn_event(fixture.home.name, fixture.away.name, date_str)
        if matched_event:
            ev_id = matched_event["event_id"]
            lg_slug = matched_event.get("league_slug", "all")
            summary = self.fetch_espn_summary(ev_id, lg_slug, date_str, force_refresh=force_refresh)
            if summary:
                h_abs, h_status, h_count, a_abs, a_status, a_count = self.parse_espn_summary(
                    summary,
                    matched_event.get("home_id", ""),
                    matched_event.get("away_id", ""),
                    lg_slug,
                    date_str,
                )
                total_out = len(h_abs) + len(a_abs)
                self.last_status = f"ESPN #{ev_id}: {total_out} out ({h_status}/{a_status})"

                if h_abs or a_abs or h_status != "UNCONFIRMED" or a_status != "UNCONFIRMED":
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

        # Fallback to Sportradar Gismo for leagues not covered by ESPN
        sr_fallback = self._fetch_sportradar_availability(fixture, date_str)
        if sr_fallback is not None:
            return sr_fallback

        if not matched_event:
            self.last_status = (
                self.last_error
                or f"ESPN Unmatched ({fixture.home.name} vs {fixture.away.name})"
            )
        return fixture


# Backwards-compatible alias for existing imports
FotMobAvailabilityClient = AvailabilityClient