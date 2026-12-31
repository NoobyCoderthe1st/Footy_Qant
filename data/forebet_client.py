import re
import json
import re

from typing import Any
from dataclasses import dataclass
from typing import Optional

from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

FOREBET_BASE = "https://www.forebet.com/en"

from dataclasses import dataclass
from typing import Optional
import re
from bs4 import BeautifulSoup


@dataclass
class ForebetTeamStats:
    played: Optional[int] = None
    scored_total: Optional[int] = None
    conceded_total: Optional[int] = None
    gf_per_game: Optional[float] = None
    ga_per_game: Optional[float] = None
    total_shots: Optional[int] = None
    shots_per_game: Optional[float] = None
    on_target_pct: Optional[float] = None
    possession_pct: Optional[float] = None


def _num(text: str) -> Optional[float]:
    m = re.search(r"\d+(?:\.\d+)?", text or "")
    return float(m.group(0)) if m else None


def parse_forebet_match_html(html: str) -> tuple[ForebetTeamStats, ForebetTeamStats]:
    """Extracts Home and Away team stats from a Forebet match detail HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    home, away = ForebetTeamStats(), ForebetTeamStats()

    # 1. Goals Scored & Conceded (home pair first, away pair second)
    scored_vals, conceded_vals = [], []
    for el in soup.select("div.os_goals_section1_child"):
        txt = el.get_text(" ", strip=True).lower()
        val = _num(txt)
        if "scored" in txt and val is not None:
            scored_vals.append(int(val))
        elif "conceded" in txt and val is not None:
            conceded_vals.append(int(val))

    if len(scored_vals) >= 2:
        home.scored_total, away.scored_total = scored_vals[0], scored_vals[1]
    if len(conceded_vals) >= 2:
        home.conceded_total, away.conceded_total = conceded_vals[0], conceded_vals[1]

    # 2. Played games
    heading = soup.select_one("div.os_goals_section2_heading")
    if heading:
        nums = [int(x) for x in re.findall(r"\b(\d+)\b", heading.get_text(" ", strip=True))]
        if len(nums) >= 2:
            home.played, away.played = nums[0], nums[1]

    # Compute GF / GA per game
    for team in (home, away):
        if team.played and team.played > 0:
            if team.scored_total is not None:
                team.gf_per_game = round(team.scored_total / team.played, 2)
            if team.conceded_total is not None:
                team.ga_per_game = round(team.conceded_total / team.played, 2)

    # 3. Shots & ON target %
    shot_rows = [
        el.get_text(" ", strip=True)
        for el in soup.select("div.os_shots_stats_section")
        if "total shots" in el.get_text(" ", strip=True).lower()
    ]
    for team, row_txt in zip((home, away), shot_rows[:2]):
        vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", row_txt)]
        if len(vals) >= 2:
            team.total_shots, team.shots_per_game = int(vals[0]), vals[1]

    ot_els = [
        el.get_text(" ", strip=True)
        for el in soup.select("p.os_shots_percent_value")
        if "on target" in el.get_text(" ", strip=True).lower()
    ]
    for team, txt in zip((home, away), ot_els[:2]):
        team.on_target_pct = _num(txt)

   # 4. Ball Possession (home first, away second inside div.os_passes_section)
    poss_vals = []
    for el in soup.select("div.os_passes_section"):
        txt = el.get_text(" ", strip=True)
        if "ball possession" in txt.lower():
            m = re.search(r"(\d+(?:\.\d+)?)\s*%", txt)
            if m:
                poss_vals.append(float(m.group(1)))
    if len(poss_vals) >= 2:
        home.possession_pct, away.possession_pct = poss_vals[0], poss_vals[1]
    elif len(poss_vals) == 1:
        home.possession_pct = poss_vals[0]

    return home, away


import json
import re
from typing import Any


def parse_forebet_rich_html(html: str) -> dict[str, Any]:
    """
    Extracts the embedded `get_ovd()` JSON payloads (home & away) plus
    Forebet's multi-market probability tables from a saved match HTML page.
    """
    result: dict[str, Any] = {"home": {}, "away": {}, "markets": {}}

    # 1. Extract get_ovd('h') and get_ovd('a') JSON objects
    ovd_matches = re.findall(r"return\s+(\{\"all\":\{.*?\}\});", html, flags=re.S)
    if len(ovd_matches) >= 2:
        try:
            result["home"] = json.loads(ovd_matches[0]).get("all", {})
            result["away"] = json.loads(ovd_matches[1]).get("all", {})
        except json.JSONDecodeError:
            pass

    # 2. Extract multi-market probs & odds from Forebet's hidden prediction tables
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")

    def _table_fprc(table_id: str) -> list[str]:
        tbl = soup.select_one(f"#{table_id}")
        if not tbl:
            return []
        return [el.get_text(" ", strip=True) for el in tbl.select(".fprc span")]

    def _table_odds(table_id: str) -> list[str]:
        tbl = soup.select_one(f"#{table_id}")
        if not tbl:
            return []
        return [
            el.get_text(" ", strip=True)
            for el in tbl.select(".haodd span")
            if el.get_text(" ", strip=True) not in ("", "no", "-")
        ]

    for tid in ("m1x2_table", "uo_table", "ht_table", "bts_table", "dbc_table", "ah_table"):
        probs = _table_fprc(tid)
        odds = _table_odds(tid)
        if probs or odds:
            result["markets"][tid.replace("_table", "")] = {
                "probs": probs,
                "odds": odds,
            }

    return result

@dataclass
class ForebetRow:
    match_id: str
    home: str
    away: str
    kickoff_raw: str
    league_tag: str
    prob_1: Optional[float]
    prob_x: Optional[float]
    prob_2: Optional[float]
    predicted_pick: str
    predicted_score: str
    avg_goals: Optional[float]
    actual_score: str
    match_url: str
    ht_score: str = ""
    odds_1: Optional[float] = None
    odds_x: Optional[float] = None
    odds_2: Optional[float] = None


def _parse_prob(text: str) -> Optional[float]:
    m = re.search(r"\d+(?:\.\d+)?", text or "")
    return round(float(m.group(0)) / 100.0, 4) if m else None


def _parse_float(text: str) -> Optional[float]:
    m = re.search(r"\d+(?:\.\d+)?", text or "")
    return float(m.group(0)) if m else None


def fetch_forebet_rows(url: str) -> list[ForebetRow]:
    with cffi_requests.Session(impersonate="chrome") as s:
        resp = s.get(url, timeout=15)
        if resp.status_code != 200:
            raise RuntimeError(f"Forebet HTTP {resp.status_code} for {url}")
        html = resp.text or ""

    soup = BeautifulSoup(html, "html.parser")
    results: list[ForebetRow] = []

    for row in soup.select("div.rcnt"):
        home_el = row.select_one("span.homeTeam")
        away_el = row.select_one("span.awayTeam")
        if not home_el or not away_el:
            continue

        link_el = row.select_one("a.tnmscn")
        href = str(link_el.get("href") or "") if link_el else ""
        mid_match = re.search(r"-(\d+)$", href.rstrip("/"))
        match_id = mid_match.group(1) if mid_match else ""
        match_url = f"https://www.forebet.com{href}" if href.startswith("/") else href

        ko_el = row.select_one("span.date_bah")
        league_el = row.select_one("span.shortTag")
        prob_els = row.select("div.fprc span")
        pick_el = row.select_one("span.forepr")
        ex_sc_el = row.select_one("div.ex_sc")
        avg_el = row.select_one("div.avg_sc")
        l_scr_el = row.select_one("b.l_scr, div.l_scr, span.l_scr")
        ht_scr_el = row.select_one("span.ht_scr")
        haodd_spans = row.select("div.bigOnly.prmod div.haodd span")

        results.append(
            ForebetRow(
                match_id=match_id,
                home=home_el.get_text(strip=True),
                away=away_el.get_text(strip=True),
                kickoff_raw=ko_el.get_text(strip=True) if ko_el else "",
                league_tag=league_el.get_text(strip=True) if league_el else "",
                prob_1=_parse_prob(prob_els[0].get_text()) if len(prob_els) > 0 else None,
                prob_x=_parse_prob(prob_els[1].get_text()) if len(prob_els) > 1 else None,
                prob_2=_parse_prob(prob_els[2].get_text()) if len(prob_els) > 2 else None,
                predicted_pick=pick_el.get_text(strip=True) if pick_el else "",
                predicted_score=ex_sc_el.get_text(strip=True) if ex_sc_el else "",
                avg_goals=_parse_float(avg_el.get_text()) if avg_el else None,
                actual_score=l_scr_el.get_text(strip=True) if l_scr_el else "",
                match_url=match_url,
                ht_score=ht_scr_el.get_text(strip=True).strip("()") if ht_scr_el else "",
                odds_1=_parse_float(haodd_spans[0].get_text()) if len(haodd_spans) > 0 else None,
                odds_x=_parse_float(haodd_spans[1].get_text()) if len(haodd_spans) > 1 else None,
                odds_2=_parse_float(haodd_spans[2].get_text()) if len(haodd_spans) > 2 else None,
            )
        )
    return results

def _derive_pick(p1: Optional[float], px: Optional[float], p2: Optional[float]) -> str:
    pairs = [("1", p1), ("X", px), ("2", p2)]
    valid = [(k, v) for k, v in pairs if v is not None]
    return max(valid, key=lambda item: item[1])[0] if valid else ""


def fetch_forebet_all(date_str: str) -> list[ForebetRow]:
    """Fetches the full daily slate from Forebet's JSON endpoint (bypasses the 44-row HTML cap)."""
    url = (
        f"https://www.forebet.com/scripts/getrs.php"
        f"?ln=en&tp=1x2&in={date_str}&ord=0&tz=+60&tzs=0&tze=0"
    )
    headers = {
        "referer": f"https://www.forebet.com/en/football-predictions/predictions-1x2/{date_str}",
        "accept": "*/*",
    }
    with cffi_requests.Session(impersonate="chrome") as s:
        resp = s.get(url, headers=headers, timeout=20)
        if resp.status_code != 200:
            raise RuntimeError(f"Forebet getrs HTTP {resp.status_code} for {date_str}")
        payload = resp.json()

    items = payload[0] if isinstance(payload, list) and payload and isinstance(payload[0], list) else []
    results: list[ForebetRow] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        match_id = str(item.get("id") or "").strip()
        home = str(item.get("HOST_NAME") or "").strip()
        away = str(item.get("GUEST_NAME") or "").strip()
        if not match_id or not home or not away:
            continue

        p1 = _parse_prob(str(item.get("Pred_1") or ""))
        px = _parse_prob(str(item.get("Pred_X") or ""))
        p2 = _parse_prob(str(item.get("Pred_2") or ""))

        h_pr = item.get("host_sc_pr")
        a_pr = item.get("guest_sc_pr")
        pred_score = f"{h_pr} - {a_pr}" if h_pr is not None and a_pr is not None else ""

        h_sc = item.get("Host_SC")
        a_sc = item.get("Guest_SC")
        actual_score = f"{h_sc} - {a_sc}" if h_sc is not None and a_sc is not None else ""

        h_ht = item.get("Host_SC_HT")
        a_ht = item.get("Guest_SC_HT")
        ht_score = f"{h_ht} - {a_ht}" if h_ht is not None and a_ht is not None else ""

        results.append(
            ForebetRow(
                match_id=match_id,
                home=home,
                away=away,
                kickoff_raw=str(item.get("DATE_BAH") or item.get("DATE") or ""),
                league_tag=str(item.get("short_tag") or ""),
                prob_1=p1,
                prob_x=px,
                prob_2=p2,
                predicted_pick=_derive_pick(p1, px, p2),
                predicted_score=pred_score,
                avg_goals=_parse_float(str(item.get("goalsavg") or "")),
                actual_score=actual_score,
                match_url=f"https://www.forebet.com/en/football/matches/{match_id}",
                ht_score=ht_score,
                odds_1=_parse_float(str(item.get("best_odd_1") or "")),
                odds_x=_parse_float(str(item.get("best_odd_X") or "")),
                odds_2=_parse_float(str(item.get("best_odd_2") or "")),
            )
        )
    return results