import gzip
import json
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from curl_cffi import requests as cffi_requests

from data.cache import get_cached, set_cached
from models.domain import (
    AbsenceStatus,
    Fixture,
    LineupStatus,
    PlayerAbsence,
    PlayerPosition,
)
from utils.team_registry import team_similarity

FOTMOB_BASE = "https://www.fotmob.com"
_NEXT_DATA_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)
FOTMOB_SEARCH_URL = "https://apigw.fotmob.com/searchapi/suggest"

_CHAR_MAP = str.maketrans(
    {
        "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss",
        "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D",
        "þ": "th", "Þ": "TH", "ı": "i",
    }
)
_DROP_SEARCH_TOKENS = {
    "fc", "cf", "sc", "ac", "as", "ss", "sv", "us", "fk",
    "kv", "kvc", "rsc", "afc", "rc", "sk", "bk", "ik", "rb", "vfb", "vfl", "tsg",
    "calcio", "ssc", "ssd", "acf", "uc", "sp", "spv", "fsv", "bsc", "hsc", "ksv",
    "tsv", "sg", "bv", "svw", "ogc", "rcd", "cd", "ud", "ad", "sd", "ca", "sad",
    "sl", "gd", "clube", "club", "football", "futbol", "futebol", "voetbal",
    "fussball", "balompie", "de", "da", "do", "del", "di",
}


def _clean_search_term(name: str) -> str:
    translit = name.translate(_CHAR_MAP)
    deaccented = "".join(
        ch for ch in unicodedata.normalize("NFKD", translit) if not unicodedata.combining(ch)
    )
    tokens = re.sub(r"[^a-zA-Z0-9\s]", " ", deaccented).split()
    kept = [t for t in tokens if t.lower() not in _DROP_SEARCH_TOKENS and not t.isdigit()]
    return " ".join(kept[:2] or tokens[:2])


_SEARCH_TOKEN_ALIASES: dict[str, str] = {
    "internazionale": "Inter",
    "wolverhampton": "Wolves",
}


def _pick_core_token(cleaned: str) -> str:
    toks = cleaned.split()
    if not toks:
        return ""
    long_toks = [t for t in toks if len(t) >= 4]
    return long_toks[0] if long_toks else toks[0]


def _pick_longest_token(cleaned: str) -> str:
    toks = cleaned.split()
    return max(toks, key=len) if toks else ""


def _build_search_terms(home_name: str, away_name: str) -> list[str]:
    h_clean = _clean_search_term(home_name)
    a_clean = _clean_search_term(away_name)
    h_core = _pick_core_token(h_clean)
    a_core = _pick_core_token(a_clean)
    h_long = _pick_longest_token(h_clean)
    a_long = _pick_longest_token(a_clean)
    h_alias = next(
        (_SEARCH_TOKEN_ALIASES[t.lower()] for t in h_clean.split() if t.lower() in _SEARCH_TOKEN_ALIASES),
        "",
    )
    a_alias = next(
        (_SEARCH_TOKEN_ALIASES[t.lower()] for t in a_clean.split() if t.lower() in _SEARCH_TOKEN_ALIASES),
        "",
    )

    candidates = [
        f"{h_clean} {a_clean}".strip(),
        f"{h_alias or h_core} {a_alias or a_core}".strip(),
        f"{h_core} {a_core}".strip(),
        f"{h_long} {a_long}".strip(),
        f"{h_core} {a_clean}".strip(),
        f"{h_clean} {a_core}".strip(),
        h_alias or h_long or h_core,
        a_alias or a_long or a_core,
    ]
    terms: list[str] = []
    seen: set[str] = set()
    for term in candidates:
        key = term.lower().strip()
        if key and key not in seen:
            seen.add(key)
            terms.append(term.strip())
    return terms[:6]


# Only verified league URLs live here; add more after testing in data/fotmob_leagues.json.
VERIFIED_LEAGUE_PAGES: dict[str, str] = {
    "premier league": f"{FOTMOB_BASE}/leagues/47/table/premier-league",
}

_USUAL_POS_INT_MAP: dict[int, PlayerPosition] = {
    0: "GK",
    1: "DEF",
    2: "MID",
    3: "FWD",
}


@dataclass
class FotMobLineupResult:
    match_id: str
    url: str
    lineup_type: str
    home_status: LineupStatus
    away_status: LineupStatus
    home_formation: str = ""
    away_formation: str = ""
    home_starters: list[str] = field(default_factory=list)
    away_starters: list[str] = field(default_factory=list)
    home_absences: list[PlayerAbsence] = field(default_factory=list)
    away_absences: list[PlayerAbsence] = field(default_factory=list)


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _short_err(err: str, limit: int = 100) -> str:
    cleaned = err.split(" See https://curl.se/")[0].strip()
    return cleaned if len(cleaned) <= limit else f"{cleaned[:limit]}..."


def _extract_next_data(html: str) -> dict[str, Any]:
    match = _NEXT_DATA_RE.search(html or "")
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(1))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_player_name(entry: dict[str, Any]) -> str:
    raw_name = entry.get("name")
    if isinstance(raw_name, dict):
        for k in ("fullName", "name", "shortName"):
            val = str(raw_name.get(k) or "").strip()
            if val:
                return val
    elif isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()

    first = str(entry.get("firstName") or "").strip()
    last = str(entry.get("lastName") or "").strip()
    return f"{first} {last}".strip()


def _map_fotmob_position(entry: dict[str, Any]) -> PlayerPosition:
    for key in (
        "positionStringShort",
        "localizedPosition",
        "position",
        "role",
        "positionDescription",
    ):
        val = entry.get(key)
        if isinstance(val, dict):
            val = val.get("label") or val.get("short") or val.get("name") or val.get("key")
        text = str(val or "").strip().lower()
        if not text:
            continue
        if text in ("g", "gk", "keeper") or "goalkeeper" in text:
            return "GK"
        if text in ("d", "cb", "lb", "rb", "wb", "lwb", "rwb") or any(
            k in text for k in ("defend", "defender", "back")
        ):
            return "DEF"
        if text in ("f", "cf", "st", "lw", "rw", "ss") or any(
            k in text for k in ("attack", "forward", "striker", "wing")
        ):
            return "FWD"
        if text in ("m", "cm", "dm", "cdm", "cam", "am", "lm", "rm") or "mid" in text:
            return "MID"

    usual = entry.get("usualPlayingPositionId")
    if isinstance(usual, int) and not isinstance(usual, bool) and usual in _USUAL_POS_INT_MAP:
        return _USUAL_POS_INT_MAP[usual]
    return "MID"

_POS_FIELDS = (
    "positionStringShort",
    "localizedPosition",
    "position",
    "role",
    "positionDescription",
)


def _has_explicit_position(entry: dict[str, Any]) -> bool:
    for key in _POS_FIELDS:
        val = entry.get(key)
        if isinstance(val, dict):
            val = val.get("label") or val.get("short") or val.get("name") or val.get("key")
        if str(val or "").strip():
            return True
    usual = entry.get("usualPlayingPositionId")
    return isinstance(usual, int) and not isinstance(usual, bool) and usual in _USUAL_POS_INT_MAP

    
def _map_fotmob_status(raw_type: str, reason_text: str) -> AbsenceStatus:
    combined = f"{raw_type} {reason_text}".lower()
    if any(k in combined for k in ("susp", "red card", "yellow card", "ban")):
        return "SUSPENDED"
    if any(
        k in combined
        for k in ("doubt", "questionable", "knock", "fitness", "day-to-day", "day to day")
    ):
        return "DOUBTFUL"
    return "OUT"


def _build_position_lookup(*raw_groups: list[Any]) -> dict[str, PlayerPosition]:
    """Maps normalized player name -> explicit position from starters/subs/squad lists."""
    lookup: dict[str, PlayerPosition] = {}
    for group in raw_groups:
        for item in group:
            d = _as_dict(item)
            if not _has_explicit_position(d):
                continue
            name = _extract_player_name(d).lower().strip()
            if name:
                lookup[name] = _map_fotmob_position(d)
    return lookup



def _extract_player_season_stats(next_data: dict[str, Any]) -> dict[str, float]:
    """Pulls current-season minutes, matches, starts, goals, assists from FotMob player page."""
    data = _as_dict(_as_dict(_as_dict(next_data.get("props")).get("pageProps")).get("data"))
    main_league = _as_dict(data.get("mainLeague"))
    stats_out: dict[str, float] = {}

    for item in _as_list(main_league.get("stats")):
        d = _as_dict(item)
        key_id = str(d.get("localizedTitleId") or d.get("title") or "").strip().lower()
        raw_val = d.get("value")
        try:
            num = float(str(raw_val).replace(",", "").strip())
        except (TypeError, ValueError):
            continue
        if key_id in ("minutes_played", "minutes played"):
            stats_out["minutes"] = num
        elif key_id in ("matches_uppercase", "matches"):
            stats_out["matches"] = num
        elif key_id in ("player_started_matches", "started"):
            stats_out["started"] = num
        elif key_id == "goals":
            stats_out["goals"] = num
        elif key_id == "assists":
            stats_out["assists"] = num
        elif key_id == "rating" and 0.0 <= num <= 10.0:
            stats_out["rating"] = num

    recent = _as_list(data.get("recentMatches"))
    if recent:
        stats_out["recent_mins_last_5"] = sum(
            float(_as_dict(m).get("minutesPlayed") or 0.0) for m in recent[:5]
        )
        latest_match = _as_dict(recent[0])
        latest_raw = str(
            _as_dict(latest_match.get("matchDate")).get("utcTime")
            or latest_match.get("matchDate")
            or ""
        ).strip()
        if latest_raw:
            try:
                latest_dt = datetime.fromisoformat(latest_raw.replace("Z", "+00:00"))
                if latest_dt.tzinfo is None:
                    latest_dt = latest_dt.replace(tzinfo=timezone.utc)
                days_ago = (datetime.now(timezone.utc) - latest_dt).days
                stats_out["days_since_last_match"] = float(max(0, days_ago))
            except ValueError:
                pass
    return stats_out


def _parse_unavailable_list(
    raw_items: list[Any],
    position_lookup: Optional[dict[str, PlayerPosition]] = None,
    player_stats_fn: Optional[Any] = None,
) -> list[PlayerAbsence]:
    absences: list[PlayerAbsence] = []
    seen: set[str] = set()
    for item in raw_items:
        d = _as_dict(item)
        name = _extract_player_name(d)
        if not name:
            continue
        dedupe = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", name).lower())
        if dedupe and dedupe in seen:
            continue
        if dedupe:
            seen.add(dedupe)

        unavail = _as_dict(d.get("unavailability"))
        injury = _as_dict(d.get("injury"))
        raw_type = str(
            unavail.get("type")
            or injury.get("type")
            or d.get("unavailabilityType")
            or d.get("status")
            or d.get("type")
            or ""
        ).strip()
        expected = str(
            unavail.get("expectedReturn")
            or injury.get("expectedReturn")
            or d.get("expectedReturn")
            or ""
        ).strip()
        reason_text = str(
            unavail.get("reason")
            or injury.get("reason")
            or d.get("reason")
            or d.get("shortReason")
            or raw_type
            or "Unavailable"
        ).strip()
        if expected and expected.lower() not in reason_text.lower():
            reason_text = f"{reason_text} (ret: {expected})"

        perf = _as_dict(d.get("performance"))
        raw_rating = perf.get("seasonRating")
        player_rating: Optional[float] = None
        if isinstance(raw_rating, (int, float)) and not isinstance(raw_rating, bool):
            rv = float(raw_rating)
            if 0.0 <= rv <= 10.0:
                player_rating = round(rv, 2)

        def _num(val: Any) -> Optional[float]:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            return None

        player_id = d.get("id")
        season_goals = _num(perf.get("seasonGoals")) or 0.0
        season_assists = _num(perf.get("seasonAssists")) or 0.0
        raw_mins = _num(perf.get("minutesPlayed") or d.get("minutesPlayed"))
        raw_apps = _num(perf.get("matches") or perf.get("seasonMatches") or d.get("matches"))

        if player_stats_fn is not None and player_id and (player_rating is not None or raw_mins is None):
            p_stats = player_stats_fn(player_id) or {}
            if p_stats:
                raw_mins = p_stats.get("minutes", raw_mins)
                raw_apps = p_stats.get("matches", raw_apps)
                season_goals = p_stats.get("goals", season_goals)
                season_assists = p_stats.get("assists", season_assists)
                if player_rating is None and "rating" in p_stats:
                    player_rating = round(float(p_stats["rating"]), 2)

        gi = season_goals + season_assists

        days_since_last: Optional[float] = None
        if player_stats_fn is not None and player_id and (player_rating is not None or raw_mins is None):
            p_stats = player_stats_fn(player_id) or {}
            if p_stats:
                raw_mins = p_stats.get("minutes", raw_mins)
                raw_apps = p_stats.get("matches", raw_apps)
                season_goals = p_stats.get("goals", season_goals)
                season_assists = p_stats.get("assists", season_assists)
                days_since_last = p_stats.get("days_since_last_match")
                if player_rating is None and "rating" in p_stats:
                    player_rating = round(float(p_stats["rating"]), 2)

        pos = _map_fotmob_position(d)
        pos_known = _has_explicit_position(d)
        if not pos_known and position_lookup:
            looked_up = position_lookup.get(name.lower().strip())
            if looked_up is not None:
                pos = looked_up
                pos_known = True

        status = _map_fotmob_status(raw_type, reason_text)

        if days_since_last is not None and days_since_last > 45:
            # Long-term absentee (e.g. last played May 2026): already baked into
            # recent team form/xG, so do not double-count.
            minutes_share = 0.05
            goal_share = 0.01
            repl_q = 0.95
        elif (
            "performance" in d
            and player_rating is None
            and gi == 0.0
            and raw_mins in (None, 0.0)
            and raw_apps in (None, 0.0)
        ):

            # No recorded season rating, goals/assists, minutes, or appearances -> fringe player
            # or long-term absentee already baked into recent team form.
            minutes_share = 0.15
            goal_share = 0.01
            repl_q = 0.85
        elif player_rating is not None and raw_mins is None and raw_apps is None:
            # FotMob omits minutes/apps in unavailable[]; scale lightly by seasonRating and G+A
            if player_rating >= 7.15:
                minutes_share = 0.78
                repl_q = 0.45
            elif player_rating >= 6.75:
                minutes_share = 0.58
                repl_q = 0.60
            else:
                minutes_share = 0.35
                repl_q = 0.75

            if gi > 0:
                goal_share = round(max(0.03, min(0.45, gi / 22.0)), 2)
            else:
                goal_share = 0.04 if pos in ("FWD", "MID") else 0.02
        elif raw_mins is not None or raw_apps is not None:
            # If FotMob ever includes minutes/apps, use them directly
            if raw_mins is not None:
                minutes_share = round(max(0.05, min(1.0, raw_mins / 1440.0)), 2)
            else:
                minutes_share = round(max(0.05, min(1.0, (raw_apps or 0.0) / 16.0)), 2)

            if gi > 0:
                goal_share = round(max(0.02, min(0.45, gi / 22.0)), 2)
            else:
                goal_share = 0.05 if pos in ("FWD", "MID") else 0.02

            repl_q = 0.80 if minutes_share < 0.25 else (0.50 if minutes_share >= 0.65 else 0.65)
        elif not pos_known:
            minutes_share = 0.40
            goal_share = 0.04
            repl_q = 0.70
        else:
            minutes_share = 0.65
            goal_share = 0.14 if pos in ("FWD", "MID") else 0.03
            repl_q = 0.55

        absences.append(
            PlayerAbsence(
                name=name,
                position=pos,
                status=status,
                reason=reason_text[:80],
                minutes_share=minutes_share,
                goal_involvement_share=goal_share,
                player_rating=player_rating,
                replacement_quality=repl_q,
            )
        )
    return absences
    


def _parse_starter_names(raw_items: list[Any]) -> list[str]:
    names: list[str] = []
    for item in raw_items:
        d = _as_dict(item)
        name = _extract_player_name(d)
        if name:
            names.append(name)
    return names


def _extract_match_index(node: Any, date_str: str) -> list[dict[str, str]]:
    """Recursively collects FotMob match entries containing /matches/ pageUrl + home/away names."""
    target_date: Optional[date] = None
    try:
        target_date = date.fromisoformat(date_str[:10])
    except ValueError:
        target_date = None

    found: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _walk(curr: Any) -> None:
        if isinstance(curr, dict):
            page_url = str(curr.get("pageUrl") or "").strip()
            home_obj = _as_dict(curr.get("home"))
            away_obj = _as_dict(curr.get("away"))
            if "/matches/" in page_url and home_obj and away_obj:
                h_name = str(
                    home_obj.get("longName") or home_obj.get("name") or home_obj.get("shortName") or ""
                ).strip()
                a_name = str(
                    away_obj.get("longName") or away_obj.get("name") or away_obj.get("shortName") or ""
                ).strip()
                clean_path = page_url.split("#", 1)[0].strip()
                if h_name and a_name and clean_path not in seen_urls:
                    date_ok = True
                    utc_raw = str(_as_dict(curr.get("status")).get("utcTime") or "").strip()
                    if target_date and utc_raw:
                        try:
                            m_dt = datetime.fromisoformat(utc_raw.replace("Z", "+00:00")).date()
                            if abs((m_dt - target_date).days) > 1:
                                date_ok = False
                        except ValueError:
                            pass
                    if date_ok:
                        seen_urls.add(clean_path)
                        full_url = (
                            clean_path if clean_path.startswith("http") else f"{FOTMOB_BASE}{clean_path}"
                        )
                        found.append(
                            {
                                "match_id": str(curr.get("id") or clean_path.rstrip("/").split("/")[-1]),
                                "home": h_name,
                                "away": a_name,
                                "url": full_url,
                                "utc_time": utc_raw,
                            }
                        )
            for val in curr.values():
                _walk(val)
        elif isinstance(curr, list):
            for item in curr:
                _walk(item)

    _walk(node)
    return found


def _resolve_lineup_status(
    lineup_type: str,
    starter_count: int,
    kickoff: Optional[datetime],
    now_utc: Optional[datetime],
    started: bool = False,
) -> LineupStatus:
    if starter_count < 11:
        return "UNCONFIRMED"
    lt = lineup_type.strip().lower()
    if "laststarting" in lt or lt in ("last_starting_11", "last11", "lastxi"):
        return "UNCONFIRMED"
    if any(tok in lt for tok in ("pred", "expect", "prob")):
        return "PREDICTED"
    if lt in ("standard", "confirmed", "official", "lineup"):
        if started or kickoff is None or now_utc is None:
            return "CONFIRMED"
        mins_to_ko = (kickoff - now_utc).total_seconds() / 60.0
        return "CONFIRMED" if mins_to_ko <= 95 else "PREDICTED"
    return "PREDICTED"


def _parse_lineup_payload(
    next_data: dict[str, Any],
    home_name: str,
    away_name: str,
    url: str,
    kickoff: Optional[datetime] = None,
    now_utc: Optional[datetime] = None,
    player_stats_fn: Optional[Any] = None,
) -> Optional[FotMobLineupResult]:
    page_props = _as_dict(_as_dict(next_data.get("props")).get("pageProps"))
    content = _as_dict(page_props.get("content"))
    lineup = _as_dict(content.get("lineup"))
    if not lineup:
        return None

    h_block = _as_dict(lineup.get("homeTeam"))
    a_block = _as_dict(lineup.get("awayTeam"))
    if not h_block and not a_block:
        return None

    # Guard against rare swapped homeTeam/awayTeam ordering
    h_fm_name = str(h_block.get("name") or "")
    a_fm_name = str(a_block.get("name") or "")
    if h_fm_name and a_fm_name:
        straight = team_similarity(home_name, h_fm_name) + team_similarity(away_name, a_fm_name)
        flipped = team_similarity(home_name, a_fm_name) + team_similarity(away_name, h_fm_name)
        if flipped > straight + 0.35:
            h_block, a_block = a_block, h_block

    header_status = _as_dict(_as_dict(page_props.get("header")).get("status"))
    started = bool(header_status.get("started"))
    lineup_type = str(lineup.get("lineupType") or lineup.get("lineup_type") or "").strip()

    h_starters = _parse_starter_names(_as_list(h_block.get("starters")))
    a_starters = _parse_starter_names(_as_list(a_block.get("starters")))
    is_last_xi = "laststarting" in lineup_type.lower() or lineup_type.lower() in (
        "last_starting_11",
        "last11",
        "lastxi",
    )
    if is_last_xi:
        h_starters = []
        a_starters = []

    h_pos_lookup = _build_position_lookup(
        _as_list(h_block.get("starters")),
        _as_list(h_block.get("subs")),
    )
    a_pos_lookup = _build_position_lookup(
        _as_list(a_block.get("starters")),
        _as_list(a_block.get("subs")),
    )
    h_abs = _parse_unavailable_list(_as_list(h_block.get("unavailable")), h_pos_lookup, player_stats_fn)
    a_abs = _parse_unavailable_list(_as_list(a_block.get("unavailable")), a_pos_lookup, player_stats_fn)

    match_id = str(lineup.get("matchId") or url.rstrip("/").split("/")[-1])
    return FotMobLineupResult(
        match_id=match_id,
        url=url,
        lineup_type=lineup_type or "unknown",
        home_status=_resolve_lineup_status(lineup_type, len(h_starters), kickoff, now_utc, started),
        away_status=_resolve_lineup_status(lineup_type, len(a_starters), kickoff, now_utc, started),
        home_formation=str(h_block.get("formation") or "").strip(),
        away_formation=str(a_block.get("formation") or "").strip(),
        home_starters=h_starters,
        away_starters=a_starters,
        home_absences=h_abs,
        away_absences=a_abs,
    )


class FotMobLineupClient:
    """
    Fetches predicted (pre-T-60m) and confirmed lineups + unavailable lists
    from FotMob SSR __NEXT_DATA__ HTML pages.
    """
    
    def __init__(self) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self._daily_index_cache: dict[str, list[dict[str, str]]] = {}
        self._league_index_cache: dict[str, list[dict[str, str]]] = {}
        self._match_cache: dict[str, FotMobLineupResult] = {}
        self._daily_failures: int = 0
        self.last_error: Optional[str] = None
        self._league_urls = self._load_league_urls()
        self._search_cache: dict[str, dict[str, str]] = {}


    @staticmethod
    def _load_league_urls() -> dict[str, str]:
        urls = dict(VERIFIED_LEAGUE_PAGES)
        cfg_path = Path(__file__).resolve().parent / "fotmob_leagues.json"
        if cfg_path.exists():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(k, str) and isinstance(v, str) and v.startswith("https://"):
                            urls[k.lower().strip()] = v.strip()
            except Exception:
                pass
        return urls

    def _get_html(self, url: str, timeout: int = 10) -> tuple[str, Optional[str]]:
        last_err: Optional[str] = None
        for attempt in range(2):
            try:
                resp = self.session.get(url, timeout=timeout, allow_redirects=True)
                if resp.status_code != 200:
                    return "", f"HTTP {resp.status_code}"
                return resp.text or "", None
            except Exception as exc:
                last_err = _short_err(str(exc))
                if attempt == 0:
                    time.sleep(0.3)

        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0",
                    "Accept": "text/html,application/xhtml+xml",
                    "Accept-Encoding": "gzip",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as u_resp:
                if u_resp.status != 200:
                    return "", f"HTTP {u_resp.status}"
                raw = u_resp.read()
                if str(u_resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", errors="replace"), None
        except Exception as exc:
            return "", _short_err(f"{exc} (after {last_err})" if last_err else str(exc))


    def _get_daily_index(self, date_str: str) -> list[dict[str, str]]:
        if date_str in self._daily_index_cache:
            return self._daily_index_cache[date_str]

        compact = date_str.replace("-", "")
        cache_key = f"fotmob_slate_{compact}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, list) and cached:
            cleaned = [x for x in cached if isinstance(x, dict) and x.get("url")]
            self._daily_index_cache[date_str] = cleaned
            return cleaned

        if self._daily_failures >= 2:
            return []

        html, err = self._get_html(f"{FOTMOB_BASE}/?date={compact}", timeout=10)
        if err or not html:
            self._daily_failures += 1
            self.last_error = f"FotMob daily index: {err or 'empty HTML'}"
            return []

        index = _extract_match_index(_extract_next_data(html), date_str)
        if index:
            self._daily_failures = 0
            set_cached(date_str, cache_key, index)
            self._daily_index_cache[date_str] = index
        return index

    def _get_league_index(self, league_name: str, date_str: str) -> list[dict[str, str]]:
        target = league_name.lower().strip()
        matched_url = next(
            (url for key, url in self._league_urls.items() if key in target),
            None,
        )
        if not matched_url:
            return []

        cache_id = f"{matched_url}:{date_str}"
        if cache_id in self._league_index_cache:
            return self._league_index_cache[cache_id]

        slug_key = re.sub(r"[^a-z0-9]+", "_", matched_url.lower()).strip("_")[-40:]
        disk_key = f"fotmob_lg_{slug_key}_{date_str.replace('-', '')}"
        cached = get_cached(date_str, disk_key)
        if isinstance(cached, list) and cached:
            cleaned = [x for x in cached if isinstance(x, dict) and x.get("url")]
            self._league_index_cache[cache_id] = cleaned
            return cleaned

        html, err = self._get_html(matched_url, timeout=10)
        if err or not html:
            self.last_error = f"FotMob league page: {err or 'empty HTML'}"
            return []

        index = _extract_match_index(_extract_next_data(html), date_str)
        if index:
            set_cached(date_str, disk_key, index)
            self._league_index_cache[cache_id] = index
        return index

    @staticmethod
    def _match_from_index(
        index: list[dict[str, str]],
        home: str,
        away: str,
    ) -> Optional[dict[str, str]]:
        best: Optional[dict[str, str]] = None
        best_score = 0.0
        for item in index:
            h_sim = team_similarity(home, item.get("home", ""))
            a_sim = team_similarity(away, item.get("away", ""))
            if h_sim < 0.55 or a_sim < 0.55:
                continue
            avg = (h_sim + a_sim) / 2.0
            if avg > best_score:
                best_score = avg
                best = item
        return best if best_score >= 0.65 else None

    def _search_match_url(self, fixture: Fixture, date_str: str) -> Optional[dict[str, str]]:
        try:
            target_date = date.fromisoformat(date_str[:10])
        except ValueError:
            target_date = None

        h_q = _clean_search_term(fixture.home.name)
        a_q = _clean_search_term(fixture.away.name)
        cache_id = f"{h_q.lower()}__{a_q.lower()}__{date_str[:10]}"
        if cache_id in self._search_cache:
            return self._search_cache[cache_id]

        slug_key = re.sub(r"[^a-z0-9]+", "_", cache_id).strip("_")[-55:]
        disk_key = f"fotmob_srch_{slug_key}"
        cached = get_cached(date_str, disk_key)
        if isinstance(cached, dict) and cached.get("url"):
            hit = {k: str(v) for k, v in cached.items()}
            self._search_cache[cache_id] = hit
            return hit

        best: Optional[dict[str, str]] = None
        best_score = 0.0

        for term in _build_search_terms(fixture.home.name, fixture.away.name):
            if not term:
                continue
            try:
                resp = self.session.get(
                    FOTMOB_SEARCH_URL,
                    params={"term": term, "lang": "en"},
                    timeout=8,
                )
                if resp.status_code != 200:
                    self.last_error = f"searchapi HTTP {resp.status_code}"
                    continue
                payload = _as_dict(resp.json())
            except Exception as exc:
                self.last_error = f"searchapi error: {_short_err(str(exc))}"
                continue

            for grp in _as_list(payload.get("matchSuggest")):
                for opt in _as_list(_as_dict(grp).get("options")):
                    p = _as_dict(_as_dict(opt).get("payload"))
                    mid = str(p.get("id") or "").strip()
                    hn = str(p.get("homeName") or "").strip()
                    an = str(p.get("awayName") or "").strip()
                    if not (mid and hn and an):
                        continue

                    m_dt_raw = str(p.get("matchDate") or "").strip()
                    if target_date and m_dt_raw:
                        try:
                            m_date = datetime.fromisoformat(m_dt_raw.replace("Z", "+00:00")).date()
                            if abs((m_date - target_date).days) > 1:
                                continue
                        except ValueError:
                            pass

                    h_sim = team_similarity(fixture.home.name, hn)
                    a_sim = team_similarity(fixture.away.name, an)
                    if h_sim < 0.55 or a_sim < 0.55:
                        continue
                    avg = (h_sim + a_sim) / 2.0
                    if avg > best_score:
                        best_score = avg
                        best = {
                            "match_id": mid,
                            "home": hn,
                            "away": an,
                            "url": f"{FOTMOB_BASE}/match/{mid}",
                            "utc_time": m_dt_raw,
                        }
            if best is not None and best_score >= 0.65:
                set_cached(date_str, disk_key, best)
                self._search_cache[cache_id] = best
                return best
        return None

    def resolve_match_url(self, fixture: Fixture, date_str: str) -> Optional[dict[str, str]]:
        # 1. Unauthenticated search API (verified across non-EPL leagues)
        hit = self._search_match_url(fixture, date_str)
        if hit is not None:
            return hit
        # 2. Daily homepage index fallback
        daily = self._get_daily_index(date_str)
        hit = self._match_from_index(daily, fixture.home.name, fixture.away.name)
        if hit is not None:
            return hit
        # 3. Verified league table fallback (data/fotmob_leagues.json + EPL #47)
        lg_index = self._get_league_index(fixture.league, date_str)
        if lg_index:
            return self._match_from_index(lg_index, fixture.home.name, fixture.away.name)
        self.last_error = self.last_error or "no FotMob match URL found"
        return None
    

    def fetch_player_minutes(self, player_id: int | str, date_str: str) -> dict[str, float]:
        pid = str(player_id).strip()
        if not pid:
            return {}
        disk_key = f"fotmob_player_{pid}"
        cached = get_cached(date_str, disk_key)
        if isinstance(cached, dict):
            return {k: float(v) for k, v in cached.items() if isinstance(v, (int, float))}

        html, err = self._get_html(f"{FOTMOB_BASE}/players/{pid}", timeout=8)
        if err or not html:
            return {}
        stats = _extract_player_season_stats(_extract_next_data(html))
        if stats:
            set_cached(date_str, disk_key, stats)
        return stats


    def fetch_fixture_lineup(
        self,
        fixture: Fixture,
        date_str: str,
        force_refresh: bool = False,
    ) -> Optional[FotMobLineupResult]:
        self.last_error = None
        match_meta = self.resolve_match_url(fixture, date_str)
        if match_meta is None:
            return None

        url = match_meta["url"]
        slug_id = match_meta["match_id"]
        now_utc = datetime.now(timezone.utc)
        mins_to_ko = (fixture.kickoff - now_utc).total_seconds() / 60.0
        should_refresh = force_refresh

        disk_key = f"fotmob_lineup_{slug_id}"
        stale: Optional[FotMobLineupResult] = None
        if url in self._match_cache:
            stale = self._match_cache[url]
        else:
            cached = get_cached(date_str, disk_key)
            if isinstance(cached, dict) and cached.get("match_id"):
                try:
                    stale = FotMobLineupResult(
                        match_id=str(cached["match_id"]),
                        url=str(cached.get("url") or url),
                        lineup_type=str(cached.get("lineup_type") or "unknown"),
                        home_status=cached.get("home_status", "UNCONFIRMED"),
                        away_status=cached.get("away_status", "UNCONFIRMED"),
                        home_formation=str(cached.get("home_formation") or ""),
                        away_formation=str(cached.get("away_formation") or ""),
                        home_starters=list(cached.get("home_starters") or []),
                        away_starters=list(cached.get("away_starters") or []),
                        home_absences=[
                            PlayerAbsence.model_validate(x)
                            for x in _as_list(cached.get("home_absences"))
                            if isinstance(x, dict)
                        ],
                        away_absences=[
                            PlayerAbsence.model_validate(x)
                            for x in _as_list(cached.get("away_absences"))
                            if isinstance(x, dict)
                        ],
                    )
                except Exception:
                    stale = None

        if stale is not None and 0 <= mins_to_ko <= 75:
            if stale.home_status != "CONFIRMED" or stale.away_status != "CONFIRMED":
                should_refresh = True

        if stale is not None and not should_refresh:
            return stale

        html, err = self._get_html(url, timeout=10)
        if err or not html:
            self.last_error = f"FotMob match page: {err or 'empty HTML'}"
            return stale

        parsed = _parse_lineup_payload(
            _extract_next_data(html),
            fixture.home.name,
            fixture.away.name,
            url=url,
            kickoff=fixture.kickoff,
            now_utc=now_utc,
            player_stats_fn=lambda pid: self.fetch_player_minutes(pid, date_str),
        )

        if parsed is None:
            self.last_error = self.last_error or "match page lacked content.lineup"
            return stale

        set_cached(
            date_str,
            disk_key,
            {
                "match_id": parsed.match_id,
                "url": parsed.url,
                "lineup_type": parsed.lineup_type,
                "home_status": parsed.home_status,
                "away_status": parsed.away_status,
                "home_formation": parsed.home_formation,
                "away_formation": parsed.away_formation,
                "home_starters": parsed.home_starters,
                "away_starters": parsed.away_starters,
                "home_absences": [a.model_dump() for a in parsed.home_absences],
                "away_absences": [a.model_dump() for a in parsed.away_absences],
            },
        )
        self._match_cache[url] = parsed
        return parsed
