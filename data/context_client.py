import gzip
import json
import math
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

from curl_cffi import requests as cffi_requests

from data.availability_client import (
    ESPN_SCOREBOARD_URL,
    ESPN_SUMMARY_BASE,
    _as_dict,
    _as_list,
    _extract_event_meta_from_summary,
    _short_err,
)
from data.cache import get_cached, set_cached
from data.espn_fixture_client import ESPN_STANDINGS_BASE, _extract_standings_tables, _parse_stat_map
from models.domain import (
    Fixture,
    FixtureContext,
    StakesLabel,
    TeamMatchContext,
    TieFormat,
)
from utils.team_registry import team_similarity

_SHARED_FX_SLUGS: tuple[str, ...] = (
    "uefa.europa.conf",
    "uefa.europa",
    "uefa.champions",
    "uefa.wchampions",
    "all",
)

# Leagues with split seasons, playoffs, or Apertura/Clausura where (N-1)*2 misstates games left.
_SPLIT_FORMAT_PREFIXES: tuple[str, ...] = (
    "usa.",
    "mex.",
    "sco.",
    "bel.",
    "aut.",
    "den.",
    "sui.",
)

_CHAR_MAP = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "AE",
        "ß": "ss",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "TH",
        "ı": "i",
    }
)


def _norm_player_name(name: str) -> str:
    translit = name.translate(_CHAR_MAP)
    deaccented = "".join(
        ch for ch in unicodedata.normalize("NFKD", translit) if not unicodedata.combining(ch)
    )
    cleaned = re.sub(r"[^a-z0-9\s]", " ", deaccented.lower())
    return " ".join(cleaned.split())


def _player_in_pool(name: str, pool: list[str]) -> bool:
    """Matches exact normalized name, or unique (first_initial, surname) for abbreviated feeds."""
    target = _norm_player_name(name)
    if not target:
        return False
    norm_pool = [_norm_player_name(p) for p in pool if p]
    if target in norm_pool:
        return True

    t_toks = target.split()
    if len(t_toks) < 2:
        return False

    matches = 0
    for cand in norm_pool:
        c_toks = cand.split()
        if len(c_toks) < 2:
            continue
        if t_toks[-1] != c_toks[-1]:
            continue
        if (len(t_toks[0]) == 1 or len(c_toks[0]) == 1) and t_toks[0][0] == c_toks[0][0]:
            matches += 1
    return matches == 1


def _parse_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _competition_priority(slug: str, name: str) -> int:
    combined = f"{slug} {name}".lower()
    if "uefa.champions" in combined or "champions league" in combined or "cup final" in combined:
        return 3
    if (
        "uefa.europa" in combined
        or "europa league" in combined
        or "conference league" in combined
        or "semi-final" in combined
        or "semifinal" in combined
    ):
        return 2
    if "friendly" in combined or "club friendlies" in combined:
        return 0
    return 1


def _infer_tie_format(slug: str, name: str) -> TieFormat:
    combined = f"{slug} {name}".lower()
    if "friendly" in combined:
        return "FRIENDLY"
    if any(k in combined for k in ("1st leg", "first leg")):
        return "TWO_LEG_FIRST"
    if any(k in combined for k in ("2nd leg", "second leg")):
        return "TWO_LEG_SECOND"
    if any(k in combined for k in ("final", "cup", "copa", "coupe", "pokal", "coppa")) and (
        "league phase" not in combined
    ):
        return "CUP_SINGLE"
    return "LEAGUE"


def _extract_last_five_block(
    summary: dict[str, Any],
    team_id: str,
    team_name: str,
) -> list[dict[str, Any]]:
    for raw_blk in _as_list(summary.get("lastFiveGames")):
        blk = _as_dict(raw_blk)
        t_obj = _as_dict(blk.get("team"))
        bid = str(t_obj.get("id") or "").strip()
        b_name = str(t_obj.get("displayName") or t_obj.get("name") or "").strip()
        if (team_id and bid == team_id) or (
            team_name and b_name and team_similarity(team_name, b_name) >= 0.75
        ):
            evs = [_as_dict(e) for e in _as_list(blk.get("events")) if isinstance(e, dict)]
            return sorted(evs, key=lambda e: str(e.get("gameDate") or ""), reverse=True)
    return []


def _extract_starters_for_team(
    summary: dict[str, Any],
    team_id: str,
    team_name: str,
) -> list[str]:
    for r_block in _as_list(summary.get("rosters")):
        r_dict = _as_dict(r_block)
        t_obj = _as_dict(r_dict.get("team"))
        bid = str(t_obj.get("id") or "").strip()
        b_name = str(t_obj.get("displayName") or t_obj.get("name") or "").strip()
        if not (
            (team_id and bid == team_id)
            or (team_name and b_name and team_similarity(team_name, b_name) >= 0.75)
        ):
            continue
        starters: list[str] = []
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
                starters.append(name)
        return starters
    return []


def _compute_congestion(
    recent_events: list[dict[str, Any]],
    kickoff: datetime,
) -> tuple[Optional[int], Optional[int], Optional[int], list[dict[str, Any]]]:
    """Returns (games_last_14d, games_last_7d, rest_days, prior_events)."""
    prior: list[dict[str, Any]] = []
    g14 = 0
    g7 = 0
    rest_days: Optional[int] = None

    for ev in recent_events:
        g_dt = _parse_utc(ev.get("gameDate"))
        if g_dt is None:
            continue
        delta_sec = (kickoff - g_dt).total_seconds()
        if delta_sec <= 3600:
            continue
        prior.append(ev)
        if delta_sec <= 14 * 86400:
            g14 += 1
        if delta_sec <= 7 * 86400:
            g7 += 1
        if rest_days is None:
            diff_days = (kickoff.date() - g_dt.date()).days
            if diff_days >= 0:
                rest_days = diff_days

    if not prior:
        return None, None, None, []
    return g14, g7, rest_days, prior


def _compute_uefa_stakes(
    rows: list[dict[str, Any]],
    home_id: str,
    home_name: str,
    away_id: str,
    away_name: str,
    slug: str,
) -> tuple[StakesLabel, Optional[int], Optional[int], StakesLabel, Optional[int], Optional[int], bool]:
    """Conservative stakes + final-day mutual-draw calculation for 36-team UEFA league phase."""
    total_games = 6 if "conf" in slug.lower() else 8
    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(rows):
        t_obj = _as_dict(entry.get("team"))
        st = _parse_stat_map(entry)
        gp = int(st.get("gamesPlayed", 0))
        pts = int(st.get("points", 0))
        parsed.append(
            {
                "id": str(t_obj.get("id") or "").strip(),
                "name": str(t_obj.get("displayName") or t_obj.get("name") or "").strip(),
                "rank": int(st.get("rank", idx + 1)) or (idx + 1),
                "gp": gp,
                "pts": pts,
                "rem": max(0, total_games - gp),
            }
        )
    parsed.sort(key=lambda r: r["rank"])

    def _find(tid: str, tname: str) -> Optional[dict[str, Any]]:
        for r in parsed:
            if tid and r["id"] == tid:
                return r
        for r in parsed:
            if tname and r["name"] and team_similarity(tname, r["name"]) >= 0.78:
                return r
        return None

    h_row = _find(home_id, home_name)
    a_row = _find(away_id, away_name)
    pts_8 = parsed[7]["pts"] if len(parsed) >= 8 else None
    pts_24 = parsed[23]["pts"] if len(parsed) >= 24 else None

    def _side_stakes(row: Optional[dict[str, Any]]) -> tuple[StakesLabel, Optional[int], Optional[int]]:
        if row is None or row["rem"] == 0:
            return "UNKNOWN", (0 if row and row["rem"] == 0 else None), None
        rem = row["rem"]
        pts = row["pts"]
        max_pts = pts + rem * 3
        if pts_24 is not None and max_pts < pts_24:
            return "DEAD_RUBBER", rem, pts_24 - pts
        # Check mathematical clinch of Top 8 (guaranteed direct R16)
        if pts_8 is not None:
            can_catch_top8 = sum(
                1 for r in parsed if r["id"] != row["id"] and r["pts"] + r["rem"] * 3 >= pts
            )
            if can_catch_top8 < 8:
                return ("DEAD_RUBBER" if rem == 1 else "NORMAL"), rem, pts - pts_8

        nearest_gap: Optional[int] = None
        if pts_24 is not None and row["rank"] >= 19:
            nearest_gap = pts_24 - pts
        elif pts_8 is not None:
            nearest_gap = pts_8 - pts

        if rem <= 2 and nearest_gap is not None and abs(nearest_gap) <= 3:
            return ("MUST_WIN" if rem == 1 else "HIGH_STAKES"), rem, nearest_gap
        if rem <= 2:
            return "HIGH_STAKES", rem, nearest_gap
        return "NORMAL", rem, nearest_gap

    h_stakes, h_rem, h_gap = _side_stakes(h_row)
    a_stakes, a_rem, a_gap = _side_stakes(a_row)

    mutual_draw = False
    if h_row and a_row and h_row["rem"] == 1 and a_row["rem"] == 1:
        def _draw_locks_and_loss_risks(me: dict[str, Any], opp: dict[str, Any], cutoff: int) -> bool:
            others = [r for r in parsed if r["id"] not in (me["id"], opp["id"])]
            draw_pts = me["pts"] + 1
            loss_pts = me["pts"]
            ahead_on_draw = sum(1 for r in others if r["pts"] + r["rem"] * 3 >= draw_pts)
            if opp["pts"] + 1 >= draw_pts:
                ahead_on_draw += 1
            ahead_on_loss = sum(1 for r in others if r["pts"] + r["rem"] * 3 >= loss_pts)
            if opp["pts"] + 3 >= loss_pts:
                ahead_on_loss += 1
            return ahead_on_draw < cutoff and ahead_on_loss >= cutoff

        for cutoff in (8, 24):
            if len(parsed) > cutoff and _draw_locks_and_loss_risks(h_row, a_row, cutoff) and _draw_locks_and_loss_risks(a_row, h_row, cutoff):
                mutual_draw = True
                break

    return h_stakes, h_rem, h_gap, a_stakes, a_rem, a_gap, mutual_draw


def _compute_domestic_stakes(
    rows: list[dict[str, Any]],
    team_id: str,
    team_name: str,
    slug: str,
) -> tuple[StakesLabel, Optional[int], Optional[int]]:
    if any(slug.lower().startswith(pref) for pref in _SPLIT_FORMAT_PREFIXES):
        return "UNKNOWN", None, None

    size = len(rows)
    if size not in (16, 18, 20, 22, 24):
        return "UNKNOWN", None, None

    total_games = (size - 1) * 2
    parsed: list[dict[str, Any]] = []
    for idx, entry in enumerate(rows):
        t_obj = _as_dict(entry.get("team"))
        st = _parse_stat_map(entry)
        parsed.append(
            {
                "id": str(t_obj.get("id") or "").strip(),
                "name": str(t_obj.get("displayName") or t_obj.get("name") or "").strip(),
                "rank": int(st.get("rank", idx + 1)) or (idx + 1),
                "gp": int(st.get("gamesPlayed", 0)),
                "pts": int(st.get("points", 0)),
            }
        )
    parsed.sort(key=lambda r: r["rank"])

    row = next((r for r in parsed if team_id and r["id"] == team_id), None)
    if row is None:
        row = next(
            (r for r in parsed if team_name and r["name"] and team_similarity(team_name, r["name"]) >= 0.78),
            None,
        )
    if row is None or row["gp"] > total_games:
        return "UNKNOWN", None, None

    rem = max(0, total_games - row["gp"])
    if rem == 0 or rem > 10:
        return ("NORMAL" if rem > 10 else "UNKNOWN"), rem, None

    rel_slots = 2 if size == 18 else 3
    rel_pts = parsed[size - rel_slots]["pts"]
    safe_pts = parsed[size - rel_slots - 1]["pts"]
    euro_idx = min(6, size - 1)
    euro_pts = parsed[euro_idx]["pts"]
    top1_pts = parsed[0]["pts"]
    pts = row["pts"]

    safe_from_drop = pts > rel_pts + rem * 3
    out_of_europe = pts + rem * 3 < euro_pts
    relegated = pts + rem * 3 < safe_pts

    if relegated or (safe_from_drop and out_of_europe):
        return "DEAD_RUBBER", rem, (pts - safe_pts if relegated else euro_pts - pts)

    # Active title/Europe chase or survival fight
    gap_to_title = top1_pts - pts
    gap_to_euro = euro_pts - pts
    gap_above_drop = pts - rel_pts

    if gap_above_drop <= 3 or (0 <= gap_to_title <= 3) or (0 <= gap_to_euro <= 3):
        return ("MUST_WIN" if rem <= 3 else "HIGH_STAKES"), rem, (
            gap_above_drop if gap_above_drop <= 3 else min(abs(gap_to_title), abs(gap_to_euro))
        )
    return "NORMAL", rem, gap_to_euro if row["rank"] <= size // 2 else -gap_above_drop


def _compute_rotation_risk(ctx: TeamMatchContext) -> float:
    risk = 0.0
    if ctx.next_match_days is not None and ctx.next_match_days <= 4:
        if (ctx.games_last_7d or 0) >= 2:
            risk += 0.30
        else:
            risk += 0.15
        if ctx.next_match_higher_priority:
            risk += 0.15
    if (ctx.games_last_14d or 0) >= 4:
        risk += 0.20
    if ctx.stakes == "DEAD_RUBBER":
        risk += 0.35
    if ctx.unexplained_drops is not None:
        if ctx.unexplained_drops >= 4:
            risk += 0.35
        elif ctx.unexplained_drops >= 2:
            risk += 0.15
    return round(min(1.0, max(0.0, risk)), 2)


def format_context_badge(ctx: FixtureContext) -> str:
    """Compact human-readable badge for Proof-of-Work table & diagnostics."""
    def _side(label: str, tc: TeamMatchContext) -> str:
        parts: list[str] = []
        if tc.games_last_14d is not None:
            parts.append(f"{tc.games_last_14d}g/14d")
        if tc.next_match_days is not None and tc.next_match_days <= 4:
            tag = f"nxt:{tc.next_match_days}d"
            if tc.next_match_higher_priority:
                tag += "!"
            parts.append(tag)
        if tc.stakes not in ("UNKNOWN", "NORMAL"):
            parts.append(tc.stakes)
        if tc.regular_starters_dropped is not None and tc.regular_starters_dropped > 0:
            drop_txt = f"{tc.regular_starters_dropped}drp"
            if tc.unexplained_drops:
                drop_txt += f"({tc.unexplained_drops}u)"
            parts.append(drop_txt)
        if tc.rotation_risk >= 0.45:
            parts.append(f"rot:{int(tc.rotation_risk * 100)}%")
        return f"{label}: {', '.join(parts) or 'normal'}"

    text = f"{_side('H', ctx.home)} | {_side('A', ctx.away)}"
    if ctx.mutual_draw_benefit:
        text += " [MUTUAL_DRAW]"
    return text


class MatchContextClient:
    """
    Extracts deterministic match-context signals (schedule congestion, forward sandwich risk,
    table stakes, and starter-overlap rotation diff) from cached ESPN/FotMob payloads.
    """

    def __init__(self) -> None:
        self.session = cffi_requests.Session(impersonate="chrome")
        self.headers = {"Accept": "application/json"}
        self._summary_cache: dict[str, dict[str, Any]] = {}
        self._fwd_index_cache: dict[str, list[dict[str, str]]] = {}
        self._standings_cache: dict[str, list[list[dict[str, Any]]]] = {}
        self._slate_cache: dict[str, list[dict[str, str]]] = {}
        self._net_failures: int = 0
        self.last_error: Optional[str] = None

    def _get_json(
        self,
        url: str,
        params: Optional[dict[str, Any]] = None,
        timeout: int = 6,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        if self._net_failures >= 3:
            return None, "paused after repeated network/DNS failures"
        last_exc: Optional[str] = None
        for attempt in range(2):
            try:
                resp = self.session.get(url, params=params, headers=self.headers, timeout=timeout)
                if resp.status_code != 200:
                    return None, f"HTTP {resp.status_code}"
                self._net_failures = 0
                return _as_dict(resp.json()), None
            except Exception as exc:
                last_exc = _short_err(str(exc))
                if attempt == 0:
                    time.sleep(0.25)

        try:
            full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
            req = urllib.request.Request(
                full_url,
                headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as u_resp:
                if u_resp.status != 200:
                    return None, f"HTTP {u_resp.status}"
                raw = u_resp.read()
                if str(u_resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                self._net_failures = 0
                return _as_dict(json.loads(raw.decode("utf-8"))), None
        except Exception as exc:
            self._net_failures += 1
            return None, _short_err(f"{exc} (after {last_exc})" if last_exc else str(exc))

    def _fetch_summary(self, event_id: str, league_slug: str, date_str: str) -> dict[str, Any]:
        if event_id in self._summary_cache:
            return self._summary_cache[event_id]

        cache_key = f"espn_summary_{event_id}"
        cached = get_cached(date_str, cache_key)
        if isinstance(cached, dict) and cached:
            self._summary_cache[event_id] = cached
            return cached

        slug = league_slug if league_slug and league_slug != "None" else "all"
        payload, err = self._get_json(
            f"{ESPN_SUMMARY_BASE}/{slug}/summary",
            params={"event": event_id},
            timeout=6,
        )
        if err:
            self.last_error = f"ESPN summary #{event_id}: {err}"
            return {}
        if payload:
            set_cached(date_str, cache_key, payload)
            self._summary_cache[event_id] = payload
            return payload
        return {}

    def _load_daily_match_index(self, date_str: str) -> list[dict[str, str]]:
        if date_str in self._slate_cache:
            return self._slate_cache[date_str]

        compact = date_str.replace("-", "")
        merged: list[dict[str, str]] = []
        seen: set[str] = set()

        def _ingest_events(raw_list: list[Any], fallback_slug: str) -> None:
            for ev in raw_list:
                ed = _as_dict(ev)
                eid = str(ed.get("id") or "").strip()
                if not eid or eid in seen:
                    continue
                comps = _as_list(ed.get("competitions"))
                comp0 = _as_dict(comps[0]) if comps else {}
                h_id = h_name = a_id = a_name = ""
                for c in _as_list(comp0.get("competitors")):
                    cd = _as_dict(c)
                    t_obj = _as_dict(cd.get("team"))
                    tid = str(t_obj.get("id") or "").strip()
                    tname = str(t_obj.get("displayName") or t_obj.get("name") or "").strip()
                    if cd.get("homeAway") == "home":
                        h_id, h_name = tid, tname
                    elif cd.get("homeAway") == "away":
                        a_id, a_name = tid, tname
                if h_name and a_name:
                    seen.add(eid)
                    lg_slug = str(_as_dict(ed.get("league")).get("slug") or fallback_slug).strip()
                    merged.append(
                        {
                            "event_id": eid,
                            "home": h_name,
                            "away": a_name,
                            "home_id": h_id,
                            "away_id": a_id,
                            "league_slug": lg_slug,
                        }
                    )

        cached_idx = get_cached(date_str, f"espn_soccer_slate_{compact}")
        if isinstance(cached_idx, list):
            for x in cached_idx:
                if isinstance(x, dict) and x.get("event_id") and x["event_id"] not in seen:
                    seen.add(str(x["event_id"]))
                    merged.append({k: str(v) for k, v in x.items()})

        for slug in _SHARED_FX_SLUGS:
            raw_cached = get_cached(date_str, f"espn_fx_sb_{slug}_{compact}")
            if isinstance(raw_cached, list):
                _ingest_events(raw_cached, slug)

        self._slate_cache[date_str] = merged
        return merged

    def _get_forward_index(self, day_str: str, cache_date_str: str) -> list[dict[str, str]]:
        if day_str in self._fwd_index_cache:
            return self._fwd_index_cache[day_str]

        compact = day_str.replace("-", "")
        cache_key = f"espn_fwd_idx_{compact}"
        cached = get_cached(cache_date_str, cache_key)
        if isinstance(cached, list) and cached:
            cleaned = [x for x in cached if isinstance(x, dict)]
            self._fwd_index_cache[day_str] = cleaned
            return cleaned

        payload, _ = self._get_json(ESPN_SCOREBOARD_URL, params={"dates": compact}, timeout=6)
        if payload is None:
            return []

        rows: list[dict[str, str]] = []
        for ev in _as_list(payload.get("events")):
            ed = _as_dict(ev)
            eid = str(ed.get("id") or "").strip()
            ev_dt = str(ed.get("date") or "").strip()
            lg_obj = _as_dict(ed.get("league"))
            lg_slug = str(lg_obj.get("slug") or "all").strip()
            lg_name = str(lg_obj.get("name") or lg_slug).strip()
            comps = _as_list(ed.get("competitions"))
            comp0 = _as_dict(comps[0]) if comps else {}
            for c in _as_list(comp0.get("competitors")):
                t_obj = _as_dict(_as_dict(c).get("team"))
                tid = str(t_obj.get("id") or "").strip()
                tname = str(t_obj.get("displayName") or t_obj.get("name") or "").strip()
                if tname:
                    rows.append(
                        {
                            "event_id": eid,
                            "team_id": tid,
                            "team_name": tname,
                            "date": ev_dt,
                            "league_slug": lg_slug,
                            "league_name": lg_name,
                        }
                    )
        if rows:
            set_cached(cache_date_str, cache_key, rows)
        self._fwd_index_cache[day_str] = rows
        return rows

    def _find_next_match(
        self,
        team_id: str,
        team_name: str,
        current_event_id: str,
        kickoff: datetime,
        current_priority: int,
        date_str: str,
        days_ahead: int = 4,
    ) -> tuple[Optional[int], bool, str]:
        base_day = date.fromisoformat(date_str[:10])
        for offset in range(1, days_ahead + 1):
            next_day = (base_day + timedelta(days=offset)).isoformat()
            entries = self._get_forward_index(next_day, cache_date_str=date_str)
            for row in entries:
                if current_event_id and row.get("event_id") == current_event_id:
                    continue
                m_dt = _parse_utc(row.get("date"))
                if m_dt is not None and m_dt <= kickoff + timedelta(hours=6):
                    continue
                matched = bool(team_id and row.get("team_id") == team_id) or (
                    team_similarity(team_name, row.get("team_name", "")) >= 0.78
                )
                if matched:
                    diff_days = (m_dt.date() - kickoff.date()).days if m_dt else offset
                    n_prio = _competition_priority(
                        row.get("league_slug", ""), row.get("league_name", "")
                    )
                    lbl = row.get("league_name") or row.get("league_slug") or ""
                    return max(1, diff_days), n_prio > current_priority, lbl
        return None, False, ""

    def _get_standings_tables(self, slug: str, date_str: str) -> list[list[dict[str, Any]]]:
        if not slug or slug in ("all", "None"):
            return []
        if slug in self._standings_cache:
            return self._standings_cache[slug]

        cached = get_cached(date_str, f"espn_standings_v1_{slug}")
        if isinstance(cached, dict) and "tables" in cached:
            tables = _as_list(cached.get("tables"))
            self._standings_cache[slug] = tables
            return tables

        payload, _ = self._get_json(f"{ESPN_STANDINGS_BASE}/{slug}/standings", timeout=7)
        if not payload:
            return []
        tables = _extract_standings_tables(payload)
        if tables:
            lg_name = str(payload.get("name") or slug)
            set_cached(date_str, f"espn_standings_v1_{slug}", {"name": lg_name, "tables": tables})
            self._standings_cache[slug] = tables
        return tables

    def _compute_rotation_diff(
        self,
        current_xi: list[str],
        absences_names: list[str],
        prior_events: list[dict[str, Any]],
        team_id: str,
        team_name: str,
        date_str: str,
        max_history: int = 4,
    ) -> tuple[Optional[int], Optional[int], int]:
        """Returns (regular_starters_dropped, unexplained_drops, history_matches_checked)."""
        if len(current_xi) < 11 or not prior_events:
            return None, None, 0

        starts_counter: Counter[str] = Counter()
        display_by_norm: dict[str, str] = {}
        checked = 0

        for ev in prior_events[:max_history]:
            ev_id = str(ev.get("id") or "").strip()
            if not ev_id:
                continue
            hist_summary = self._fetch_summary(ev_id, "all", date_str)
            if not hist_summary:
                continue
            starters = _extract_starters_for_team(hist_summary, team_id, team_name)
            if len(starters) < 11:
                continue
            checked += 1
            seen_this_game: set[str] = set()
            for p_name in starters[:11]:
                norm = _norm_player_name(p_name)
                if not norm or norm in seen_this_game:
                    continue
                seen_this_game.add(norm)
                starts_counter[norm] += 1
                display_by_norm.setdefault(norm, p_name)

        if checked < 2:
            return None, None, checked

        reg_threshold = math.ceil(checked * 0.6)
        regulars = [display_by_norm[k] for k, count in starts_counter.items() if count >= reg_threshold]
        dropped = [p for p in regulars if not _player_in_pool(p, current_xi)]
        unexplained = [p for p in dropped if not _player_in_pool(p, absences_names)]
        return min(11, len(dropped)), min(11, len(unexplained)), checked

    def _resolve_espn_meta(
        self, fixture: Fixture, date_str: str
    ) -> tuple[str, str, str, str]:
        if fixture.fixture_id.startswith("espn:"):
            ev_id = fixture.fixture_id.split(":", 1)[1].strip()
            return ev_id, "all", "", ""
        index = self._load_daily_match_index(date_str)
        best: Optional[dict[str, str]] = None
        best_score = 0.0
        for item in index:
            h_sim = team_similarity(fixture.home.name, item.get("home", ""))
            a_sim = team_similarity(fixture.away.name, item.get("away", ""))
            if h_sim < 0.55 or a_sim < 0.55:
                continue
            avg = (h_sim + a_sim) / 2.0
            if avg > best_score:
                best_score = avg
                best = item
        if best and best_score >= 0.65:
            return (
                best.get("event_id", ""),
                best.get("league_slug", "all"),
                best.get("home_id", ""),
                best.get("away_id", ""),
            )
        return "", "all", "", ""

    def enrich_fixture_context(
        self,
        fixture: Fixture,
        date_str: str,
        fetch_recent_rosters: bool = False,
        check_forward_schedule: bool = True,
    ) -> Fixture:
        """Populates Fixture.context without overwriting any existing AI/manual evidence notes."""
        self.last_error = None
        ev_id, lg_slug, home_id, away_id = self._resolve_espn_meta(fixture, date_str)
        summary: dict[str, Any] = {}
        if ev_id:
            summary = self._fetch_summary(ev_id, lg_slug, date_str)
            if summary:
                meta = _extract_event_meta_from_summary(summary)
                home_id = meta["home_id"] or home_id
                away_id = meta["away_id"] or away_id
                lg_slug = meta["league_slug"] if meta["league_slug"] != "all" else lg_slug

        hdr_lg = _as_dict(_as_dict(summary.get("header")).get("league"))
        lg_name = str(hdr_lg.get("name") or fixture.league or "").strip()
        cur_priority = _competition_priority(lg_slug, lg_name)
        tie_format = _infer_tie_format(lg_slug, lg_name)

        h_recent_all = _extract_last_five_block(summary, home_id, fixture.home.name) if summary else []
        a_recent_all = _extract_last_five_block(summary, away_id, fixture.away.name) if summary else []
        h_g14, h_g7, h_rest, h_prior = _compute_congestion(h_recent_all, fixture.kickoff)
        a_g14, a_g7, a_rest, a_prior = _compute_congestion(a_recent_all, fixture.kickoff)

        h_next_d, h_next_hi, h_next_lbl = (None, False, "")
        a_next_d, a_next_hi, a_next_lbl = (None, False, "")
        if check_forward_schedule and (home_id or fixture.home.name):
            h_next_d, h_next_hi, h_next_lbl = self._find_next_match(
                home_id, fixture.home.name, ev_id, fixture.kickoff, cur_priority, date_str
            )
            a_next_d, a_next_hi, a_next_lbl = self._find_next_match(
                away_id, fixture.away.name, ev_id, fixture.kickoff, cur_priority, date_str
            )

        # Table stakes
        h_stakes: StakesLabel = "UNKNOWN"
        a_stakes: StakesLabel = "UNKNOWN"
        h_rem: Optional[int] = None
        a_rem: Optional[int] = None
        h_gap: Optional[int] = None
        a_gap: Optional[int] = None
        mutual_draw = False

        tables = self._get_standings_tables(lg_slug, date_str)
        if tables:
            chosen_rows = tables[0]
            if len(chosen_rows) == 36 or lg_slug in (
                "uefa.champions",
                "uefa.europa",
                "uefa.europa.conf",
            ):
                (
                    h_stakes,
                    h_rem,
                    h_gap,
                    a_stakes,
                    a_rem,
                    a_gap,
                    mutual_draw,
                ) = _compute_uefa_stakes(
                    chosen_rows, home_id, fixture.home.name, away_id, fixture.away.name, lg_slug
                )
            else:
                h_stakes, h_rem, h_gap = _compute_domestic_stakes(
                    chosen_rows, home_id, fixture.home.name, lg_slug
                )
                a_stakes, a_rem, a_gap = _compute_domestic_stakes(
                    chosen_rows, away_id, fixture.away.name, lg_slug
                )

        # Starter-overlap rotation diff (typically enabled on shortlisted candidates only)
        h_drop = h_unexp = a_drop = a_unexp = None
        h_checked = a_checked = 0
        if fetch_recent_rosters:
            h_drop, h_unexp, h_checked = self._compute_rotation_diff(
                fixture.home.lineup_xi,
                [p.name for p in fixture.home.absences],
                h_prior,
                home_id,
                fixture.home.name,
                date_str,
            )
            a_drop, a_unexp, a_checked = self._compute_rotation_diff(
                fixture.away.lineup_xi,
                [p.name for p in fixture.away.absences],
                a_prior,
                away_id,
                fixture.away.name,
                date_str,
            )

        existing = fixture.context
        h_ctx = TeamMatchContext(
            games_last_14d=h_g14,
            games_last_7d=h_g7,
            next_match_days=h_next_d,
            next_match_higher_priority=h_next_hi,
            next_match_label=h_next_lbl,
            stakes=h_stakes,
            games_remaining=h_rem,
            points_to_target=h_gap,
            regular_starters_dropped=h_drop if h_drop is not None else existing.home.regular_starters_dropped,
            unexplained_drops=h_unexp if h_unexp is not None else existing.home.unexplained_drops,
            history_matches_checked=max(h_checked, existing.home.history_matches_checked),
            new_manager_games=existing.home.new_manager_games,
            long_travel_flag=existing.home.long_travel_flag,
        )
        a_ctx = TeamMatchContext(
            games_last_14d=a_g14,
            games_last_7d=a_g7,
            next_match_days=a_next_d,
            next_match_higher_priority=a_next_hi,
            next_match_label=a_next_lbl,
            stakes=a_stakes,
            games_remaining=a_rem,
            points_to_target=a_gap,
            regular_starters_dropped=a_drop if a_drop is not None else existing.away.regular_starters_dropped,
            unexplained_drops=a_unexp if a_unexp is not None else existing.away.unexplained_drops,
            history_matches_checked=max(a_checked, existing.away.history_matches_checked),
            new_manager_games=existing.away.new_manager_games,
            long_travel_flag=existing.away.long_travel_flag,
        )
        h_ctx = h_ctx.model_copy(update={"rotation_risk": _compute_rotation_risk(h_ctx)})
        a_ctx = a_ctx.model_copy(update={"rotation_risk": _compute_rotation_risk(a_ctx)})

        conf = 0.0
        if h_g14 is not None or a_g14 is not None:
            conf += 0.25
        if h_next_d is not None or a_next_d is not None:
            conf += 0.15
        if h_stakes != "UNKNOWN" or a_stakes != "UNKNOWN":
            conf += 0.25
        if h_ctx.regular_starters_dropped is not None or a_ctx.regular_starters_dropped is not None:
            conf += 0.35

        new_ctx = FixtureContext(
            tie_format=tie_format,
            aggregate_diff_home=existing.aggregate_diff_home,
            mutual_draw_benefit=mutual_draw,
            weather_or_pitch_risk=existing.weather_or_pitch_risk,
            context_confidence=round(min(1.0, conf), 2),
            home=h_ctx,
            away=a_ctx,
            evidence_notes=list(existing.evidence_notes),
        )

        updated_home = fixture.home
        updated_away = fixture.away
        if updated_home.rest_days is None and h_rest is not None:
            updated_home = updated_home.model_copy(update={"rest_days": h_rest})
        if updated_away.rest_days is None and a_rest is not None:
            updated_away = updated_away.model_copy(update={"rest_days": a_rest})

        return fixture.model_copy(
            update={"home": updated_home, "away": updated_away, "context": new_ctx}
        )