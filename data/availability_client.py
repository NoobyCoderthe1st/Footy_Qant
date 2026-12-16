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

FOTMOB_HOME_URL = "https://www.fotmob.com/"
FOTMOB_MATCHES_URL = "https://www.fotmob.com/api/matches"
FOTMOB_DETAILS_URL = "https://www.fotmob.com/api/matchDetails"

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
    if any(k in text for k in ("keeper", "gk", "goalkeeper")):
        return "GK"
    if any(k in text for k in ("def", "back", "cb", "lb", "rb", "wb")):
        return "DEF"
    if any(k in text for k in ("att", "fwd", "forward", "strik", "wing", "cf", "st", "lw", "rw")):
        return "FWD"
    return "MID"


def _map_absence_status(raw_type: Any, reason_text: str) -> AbsenceStatus:
    combined = f"{raw_type or ''} {reason_text}".lower()
    if any(k in combined for k in ("susp", "red card", "yellow card", "ban")):
        return "SUSPENDED"
    if any(k in combined for k in ("doubt", "questionable", "fitness test", "knock")):
        return "DOUBTFUL"
    return "OUT"


def _estimate_production_shares(
    entry: dict[str, Any],
    position: PlayerPosition,
) -> tuple[float, float, Optional[float], float]:
    perf = entry.get("performance") if isinstance(entry.get("performance"), dict) else {}
    raw_rating = entry.get("rating") or perf.get("seasonRating")
    rating: Optional[float] = None
    if isinstance(raw_rating, (int, float)) and 0.0 < float(raw_rating) <= 10.0:
        rating = round(float(raw_rating), 2)

    stats = entry.get("stats") if isinstance(entry.get("stats"), dict) else {}
    goals = int(stats.get("goals") or 0)
    assists = int(stats.get("assists") or 0)
    minutes = int(stats.get("minutesPlayed") or 0)

    if minutes > 0:
        min_share = min(1.0, round(minutes / 1350.0, 3))
    elif rating is not None and rating >= 7.25:
        min_share = 0.82
    elif rating is not None and rating >= 6.85:
        min_share = 0.68
    else:
        min_share = 0.45

    if goals + assists > 0:
        gi_share = min(0.45, round((goals + assists) / 28.0, 3))
    elif position in ("FWD", "MID"):
        if rating is not None and rating >= 7.35:
            gi_share = 0.25
        elif rating is not None and rating >= 7.00:
            gi_share = 0.16
        elif rating is not None and rating >= 6.75:
            gi_share = 0.10
        else:
            gi_share = 0.06
    else:
        gi_share = 0.03

    if rating is not None and rating >= 7.40:
        rep_quality = 0.45
    elif rating is not None and rating >= 7.05:
        rep_quality = 0.55
    else:
        rep_quality = 0.65

    return min_share, gi_share, rating, rep_quality


class FotMobAvailabilityClient:
    """Fetches structured pre-match injury/suspension lists and T-60m confirmed lineups."""

    def __init__(self) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {
            "Accept": "application/json, text/plain, */*",
            "Referer": FOTMOB_HOME_URL,
        }
        self._primed = False
        self._slate_cache: dict[str, list[dict[str, Any]]] = {}
        self._slate_errors: dict[str, Optional[str]] = {}
        self._details_cache: dict[str, dict[str, Any]] = {}
        self.last_error: Optional[str] = None
        self.last_status: str = "Not run"

    def _prime_session(self) -> None:
        if self._primed:
            return
        self._primed = True
        try:
            self.session.get(FOTMOB_HOME_URL, timeout=4)
        except Exception:
            pass

    def fetch_daily_index(self, date_str: str) -> list[dict[str, Any]]:
        if date_str in self._slate_cache:
            self.last_error = self._slate_errors.get(date_str)
            return self._slate_cache[date_str]

        self.last_error = None
        compact = date_str.replace("-", "")
        cache_key = f"fotmob_slate_v2_{compact}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list) and cached:
            cleaned = [m for m in cached if isinstance(m, dict)]
            self._slate_cache[date_str] = cleaned
            self._slate_errors[date_str] = None
            return cleaned

        self._prime_session()
        try:
            resp = self.session.get(
                FOTMOB_MATCHES_URL,
                params={"date": compact},
                headers=self.headers,
                timeout=4,
            )
            if resp.status_code != 200:
                self.last_error = f"HTTP {resp.status_code}"
                self._slate_cache[date_str] = []
                self._slate_errors[date_str] = self.last_error
                return []
            payload: dict[str, Any] = resp.json()
        except Exception as exc:
            self.last_error = str(exc)
            self._slate_cache[date_str] = []
            self._slate_errors[date_str] = self.last_error
            return []

        index: list[dict[str, Any]] = []
        leagues = payload.get("leagues")
        if isinstance(leagues, list):
            for lg in leagues:
                if not isinstance(lg, dict):
                    continue
                matches = lg.get("matches")
                if not isinstance(matches, list):
                    continue
                for m in matches:
                    if not isinstance(m, dict):
                        continue
                    mid = m.get("id")
                    h_obj = m.get("home") if isinstance(m.get("home"), dict) else {}
                    a_obj = m.get("away") if isinstance(m.get("away"), dict) else {}
                    h_name = str(h_obj.get("name") or h_obj.get("longName") or "").strip()
                    a_name = str(a_obj.get("name") or a_obj.get("longName") or "").strip()
                    if mid and h_name and a_name:
                        index.append({"id": str(mid), "home": h_name, "away": a_name})

        if index:
            set_cached(date_str, cache_key, index)
        else:
            self.last_error = "Empty daily index"

        self._slate_cache[date_str] = index
        self._slate_errors[date_str] = self.last_error
        return index

    def resolve_match_id(self, home: str, away: str, date_str: str) -> Optional[str]:
        index = self.fetch_daily_index(date_str)
        if not index:
            return None

        target_h = _clean_team_name(home)
        target_a = _clean_team_name(away)
        best_id: Optional[str] = None
        best_score = 0.0

        for item in index:
            cand_h = _clean_team_name(str(item.get("home") or ""))
            cand_a = _clean_team_name(str(item.get("away") or ""))
            if not cand_h or not cand_a:
                continue
            h_sim = _team_similarity(target_h, cand_h)
            a_sim = _team_similarity(target_a, cand_a)
            if h_sim < 0.55 or a_sim < 0.55:
                continue
            score = (h_sim + a_sim) / 2.0
            if score > best_score:
                best_score = score
                best_id = str(item["id"])

        return best_id if best_score >= 0.65 else None

    def fetch_match_details(
        self,
        match_id: str,
        date_str: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        if not force_refresh and match_id in self._details_cache:
            return self._details_cache[match_id]

        cache_key = f"fotmob_details_{match_id}"
        if not force_refresh:
            cached = get_cached(date_str, cache_key)
            if isinstance(cached, dict) and cached:
                self._details_cache[match_id] = cached
                return cached

        self._prime_session()
        try:
            resp = self.session.get(
                FOTMOB_DETAILS_URL,
                params={"matchId": match_id},
                headers=self.headers,
                timeout=4,
            )
            if resp.status_code != 200:
                self.last_error = f"matchDetails HTTP {resp.status_code}"
                self._details_cache[match_id] = {}
                return {}
            payload: dict[str, Any] = resp.json()
            if isinstance(payload, dict) and payload:
                set_cached(date_str, cache_key, payload)
                self._details_cache[match_id] = payload
                return payload
        except Exception as exc:
            self.last_error = str(exc)

        self._details_cache[match_id] = {}
        return {}

    @staticmethod
    def _parse_team_lineup_block(
        team_block: dict[str, Any],
        lineup_status: LineupStatus,
    ) -> tuple[list[PlayerAbsence], Optional[int]]:
        absences: list[PlayerAbsence] = []
        raw_unavail = team_block.get("unavailable") or team_block.get("sidelined")
        if isinstance(raw_unavail, list):
            for entry in raw_unavail:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or entry.get("playerName") or "").strip()
                if not name:
                    continue
                unavail_meta = (
                    entry.get("unavailability")
                    if isinstance(entry.get("unavailability"), dict)
                    else {}
                )
                raw_type = unavail_meta.get("type") or entry.get("injuryType") or ""
                reason = str(
                    unavail_meta.get("expectedReturn")
                    or unavail_meta.get("reason")
                    or raw_type
                    or "Unavailable"
                ).strip()
                pos = _map_position(entry.get("position") or entry.get("role"))
                status = _map_absence_status(raw_type, reason)
                min_share, gi_share, rating, rep_q = _estimate_production_shares(entry, pos)

                absences.append(
                    PlayerAbsence(
                        name=name,
                        position=pos,
                        status=status,
                        reason=reason,
                        minutes_share=min_share,
                        goal_involvement_share=gi_share,
                        player_rating=rating,
                        replacement_quality=rep_q,
                    )
                )

        confirmed_starters: Optional[int] = None
        if lineup_status == "CONFIRMED":
            starters_raw = team_block.get("starters") or team_block.get("xi")
            if isinstance(starters_raw, list) and len(starters_raw) >= 11:
                regular_count = 0
                for p in starters_raw[:11]:
                    if not isinstance(p, dict):
                        continue
                    perf = p.get("performance") if isinstance(p.get("performance"), dict) else {}
                    r = p.get("rating") or perf.get("seasonRating")
                    if isinstance(r, (int, float)) and float(r) >= 6.55:
                        regular_count += 1
                    elif r is None:
                        regular_count += 1
                confirmed_starters = min(11, regular_count)

        return absences, confirmed_starters

    def parse_availability_payload(
        self,
        details: dict[str, Any],
    ) -> tuple[
        LineupStatus,
        list[PlayerAbsence],
        Optional[int],
        list[PlayerAbsence],
        Optional[int],
    ]:
        content = details.get("content") if isinstance(details.get("content"), dict) else {}
        lineup = content.get("lineup") if isinstance(content.get("lineup"), dict) else {}
        if not lineup:
            return "UNCONFIRMED", [], None, [], None

        raw_ltype = str(lineup.get("lineupType") or "").strip().lower()
        if raw_ltype in ("standard", "confirmed"):
            l_status: LineupStatus = "CONFIRMED"
        elif raw_ltype == "predicted":
            l_status = "PREDICTED"
        else:
            l_status = "UNCONFIRMED"

        h_block = lineup.get("homeTeam") if isinstance(lineup.get("homeTeam"), dict) else {}
        a_block = lineup.get("awayTeam") if isinstance(lineup.get("awayTeam"), dict) else {}

        h_abs, h_starters = self._parse_team_lineup_block(h_block, l_status)
        a_abs, a_starters = self._parse_team_lineup_block(a_block, l_status)
        return l_status, h_abs, h_starters, a_abs, a_starters

    def enrich_fixture_availability(self, fixture: Fixture, date_str: str) -> Fixture:
        match_id = self.resolve_match_id(fixture.home.name, fixture.away.name, date_str)
        if not match_id:
            self.last_status = (
                f"Blocked ({self.last_error})"
                if self.last_error
                else f"Unmatched ({fixture.home.name} vs {fixture.away.name})"
            )
            return fixture

        mins_to_ko = (fixture.kickoff - datetime.now(timezone.utc)).total_seconds() / 60.0
        force_refresh = 0 <= mins_to_ko <= 75

        details = self.fetch_match_details(match_id, date_str, force_refresh=force_refresh)
        if not details:
            self.last_status = f"#{match_id} empty ({self.last_error or 'no payload'})"
            return fixture

        l_status, h_abs, h_starters, a_abs, a_starters = self.parse_availability_payload(details)
        total_out = len(h_abs) + len(a_abs)
        self.last_status = f"#{match_id}: {total_out} out ({l_status})"

        if not h_abs and not a_abs and l_status == "UNCONFIRMED":
            return fixture

        updated_home = TeamMetrics.model_validate(
            {
                **fixture.home.model_dump(),
                "absences": [p.model_dump() for p in h_abs],
                "lineup_status": l_status,
                "confirmed_starters_count": h_starters,
            }
        )
        updated_away = TeamMetrics.model_validate(
            {
                **fixture.away.model_dump(),
                "absences": [p.model_dump() for p in a_abs],
                "lineup_status": l_status,
                "confirmed_starters_count": a_starters,
            }
        )

        return fixture.model_copy(update={"home": updated_home, "away": updated_away})