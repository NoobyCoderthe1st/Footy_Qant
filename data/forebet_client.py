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
from datetime import date, timedelta


@dataclass(frozen=True)
class ForebetOURow:
    match_id: str
    match_date: str
    league_tag: str
    home: str
    away: str
    kickoff_raw: str
    prob_under_25: float
    prob_over_25: float
    pred: str              # "Under" or "Over"
    avg_goals: Optional[float]
    odds: Optional[float]  # Coef. for the predicted side
    ft_score: Optional[str]


@dataclass(frozen=True)
class ForebetOURow:
    match_id: str
    match_date: str
    league_tag: str
    home: str
    away: str
    kickoff_raw: str
    prob_under_25: float
    prob_over_25: float
    pred: str                      # "Under" or "Over"
    avg_goals: Optional[float]
    odds: Optional[float]          # Coef. for predicted side
    odds_under_25: Optional[float] # Under 2.5 odds (from haodd)
    odds_over_25: Optional[float]  # Over 2.5 odds (from haodd)
    ft_score: Optional[str]


def parse_forebet_ou_html(html: str, match_date: str) -> list[ForebetOURow]:
    """Parses Forebet's Under/Over 2.5 predictions HTML table."""
    soup = BeautifulSoup(html, "html.parser")
    rows: list[ForebetOURow] = []

    for rcnt in soup.select("div.rcnt"):
        # 1. League tag & match_id from shortagDiv img onclick="getstag(this,2478468,...)"
        match_id = ""
        league_tag = ""
        img = rcnt.select_one("div.shortagDiv img")
        if img and img.get("onclick"):
            m = re.search(r"getstag\([^,]+,\s*(\d+)", str(img["onclick"]))
            if m:
                match_id = m.group(1)
        st_span = rcnt.select_one("div.shortagDiv span.shortTag")
        if st_span:
            league_tag = st_span.get_text(strip=True)

        # 2. Teams & kickoff
        home_el = rcnt.select_one("span.homeTeam")
        away_el = rcnt.select_one("span.awayTeam")
        if not home_el or not away_el:
            continue
        home = home_el.get_text(strip=True)
        away = away_el.get_text(strip=True)
        ko_el = rcnt.select_one("span.date_bah")
        kickoff_raw = ko_el.get_text(strip=True) if ko_el else match_date

        # 3. Under / Over 2.5 probabilities
        fprc = rcnt.select_one("div.fprc")
        if not fprc:
            continue
        spans = [
            s.get_text(strip=True)
            for s in fprc.find_all("span")
            if s.get_text(strip=True).isdigit()
        ]
        if len(spans) < 2:
            continue
        p_under = float(spans[0]) / 100.0
        p_over = float(spans[1]) / 100.0

        # 4. Predicted pick ("Under" / "Over")
        pred_el = rcnt.select_one("div.predict span.forepr")
        raw_pred = pred_el.get_text(strip=True) if pred_el else ""
        m_pred = re.search(r"(Over|Under)", raw_pred, re.I)
        if m_pred:
            pred = m_pred.group(1).capitalize()
        else:
            pred = "Under" if p_under >= p_over else "Over"

        # 5. Avg goals
        avg_el = rcnt.select_one("div.avg_sc")
        avg_goals = None
        if avg_el:
            try:
                avg_goals = float(avg_el.get_text(strip=True))
            except ValueError:
                pass

        # 6. Coef. (predicted side odds + hidden Under/Over pair)
        odds = None
        odds_under_25 = None
        odds_over_25 = None
        prmod = rcnt.select_one("div.prmod")
        if prmod:
            lscr = prmod.select_one("span.lscrsp")
            if lscr:
                txt = lscr.get_text(strip=True)
                if txt not in ("", "-"):
                    try:
                        odds = float(txt)
                    except ValueError:
                        pass
            ha_spans = [
                s.get_text(strip=True)
                for s in prmod.select("div.haodd span")
                if s.get_text(strip=True) not in ("", "-")
            ]
            if len(ha_spans) >= 2:
                try:
                    odds_under_25 = float(ha_spans[0])
                    odds_over_25 = float(ha_spans[1])
                except ValueError:
                    pass

        # 7. Full-time score (if settled)
        score_el = rcnt.select_one("div.lscr_td b, div.lscr_td")
        ft_score = None
        if score_el:
            m_sc = re.search(r"(\d+\s*-\s*\d+)", score_el.get_text(" ", strip=True))
            if m_sc:
                ft_score = m_sc.group(1).replace(" ", "")

        if not match_id:
            match_id = f"ou:{match_date}:{home.lower()}:{away.lower()}"

        rows.append(
            ForebetOURow(
                match_id=match_id,
                match_date=match_date,
                league_tag=league_tag,
                home=home,
                away=away,
                kickoff_raw=kickoff_raw,
                prob_under_25=p_under,
                prob_over_25=p_over,
                pred=pred,
                avg_goals=avg_goals,
                odds=odds,
                odds_under_25=odds_under_25,
                odds_over_25=odds_over_25,
                ft_score=ft_score,
            )
        )
    return rows


def _to_float(val: object) -> Optional[float]:
    if val in (None, "", "-"):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def fetch_forebet_ou(match_date: str) -> list[ForebetOURow]:
    """Fetches all Forebet Under/Over 2.5 predictions for a date (YYYY-MM-DD) via getrs.php JSON."""
    from curl_cffi import requests

    url = (
        f"https://www.forebet.com/scripts/getrs.php"
        f"?ln=en&tp=uo&in={match_date}&ord=0&tz=+60&tzs=0&tze=0"
    )
    r = requests.get(url, impersonate="chrome", timeout=20)
    r.raise_for_status()
    payload = r.json()

    # getrs.php wraps rows in a nested list [[row, ...]]
    if isinstance(payload, list) and payload and isinstance(payload[0], list):
        raw_rows = payload[0]
    elif isinstance(payload, list):
        raw_rows = payload
    else:
        raw_rows = []

    rows: list[ForebetOURow] = []
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        p_u_raw = _to_float(item.get("pr_under"))
        p_o_raw = _to_float(item.get("pr_over"))
        if p_u_raw is None or p_o_raw is None:
            continue

        p_under = p_u_raw / 100.0
        p_over = p_o_raw / 100.0
        pred = "Under" if p_under >= p_over else "Over"

        h_sc = item.get("Host_SC")
        g_sc = item.get("Guest_SC")
        ft_score = (
            f"{h_sc}-{g_sc}"
            if str(h_sc).isdigit() and str(g_sc).isdigit()
            else None
        )

        rows.append(
            ForebetOURow(
                match_id=str(item.get("id") or ""),
                match_date=str(item.get("DATE") or match_date),
                league_tag=str(item.get("short_tag") or ""),
                home=str(item.get("HOST_NAME") or ""),
                away=str(item.get("GUEST_NAME") or ""),
                kickoff_raw=str(item.get("DATE_BAH") or match_date),
                prob_under_25=p_under,
                prob_over_25=p_over,
                pred=pred,
                avg_goals=_to_float(item.get("goalsavg")),
                odds=_to_float(item.get("odds_under_over")),
                odds_under_25=_to_float(item.get("best_under")),
                odds_over_25=_to_float(item.get("best_over")),
                ft_score=ft_score,
            )
        )
    return rows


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


def parse_forebet_h2h(html_text: str, home_name: str = "", away_name: str = "") -> dict[str, Any]:
    """
    Parser for Forebet's Head-to-Head section:
      div.moduletable > div.mptlt ("Head to head") + div.st_scrblock > div.st_rmain
    Includes match date (DD/MM/YYYY) alongside each score.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return {"games": 0, "summary": "", "warnings": [], "meetings": []}

    soup = BeautifulSoup(html_text, "html.parser")
    score_re = re.compile(r"\b(\d{1,2})\s*[-:]\s*(\d{1,2})\b")
    date_re = re.compile(r"\b(\d{2}/\d{2})\s*/?\s*(\d{4})\b")

    h2h_container = None
    for title_div in soup.find_all("div", class_="mptlt"):
        if "head to head" in title_div.get_text(" ", strip=True).lower():
            module = title_div.find_parent("div", class_="moduletable")
            if module is not None:
                h2h_container = module.find("div", class_="st_rmain") or module.find(
                    "div", class_="st_scrblock"
                )
            break

    if h2h_container is None:
        return {"games": 0, "summary": "", "warnings": [], "meetings": []}

    candidate_rows = h2h_container.find_all("div", recursive=False)
    if not candidate_rows:
        candidate_rows = h2h_container.find_all(["div", "tr"])

    h_wins = draws = a_wins = total_goals = btts_cnt = over25_cnt = 0
    recent_scores: list[str] = []
    meetings: list[dict[str, str]] = []
    h_tok = home_name.lower().split()[0] if home_name.strip() else ""
    a_tok = away_name.lower().split()[0] if away_name.strip() else ""

    for row in candidate_rows:
        row_txt = row.get_text(" ", strip=True)
        # Strip parenthesized halftime scores like "(0 - 0)" so we only read FT score
        ft_txt = re.sub(r"\([^)]*\)", "", row_txt)
        m = score_re.search(ft_txt)
        if not m:
            continue

        g1, g2 = int(m.group(1)), int(m.group(2))
        if g1 > 12 or g2 > 12:
            continue

        dm = date_re.search(ft_txt)
        match_date = f"{dm.group(1)}/{dm.group(2)}" if dm else ""

        row_l = ft_txt.lower()
        h_pos = row_l.find(h_tok) if h_tok else -1
        a_pos = row_l.find(a_tok) if a_tok else -1
        if h_pos != -1 and a_pos != -1 and h_pos > a_pos:
            hg, ag = g2, g1
        else:
            hg, ag = g1, g2

        if hg > ag:
            h_wins += 1
        elif hg == ag:
            draws += 1
        else:
            a_wins += 1

        tot = hg + ag
        total_goals += tot
        if tot >= 3:
            over25_cnt += 1
        if hg >= 1 and ag >= 1:
            btts_cnt += 1

        score_str = f"{hg}-{ag}"
        recent_scores.append(f"{score_str} ({match_date})" if match_date else score_str)
        meetings.append({"date": match_date, "score": score_str})
        if len(recent_scores) >= 6:
            break

    n = len(recent_scores)
    if n == 0:
        return {"games": 0, "summary": "", "warnings": [], "meetings": []}

    avg_goals = round(total_goals / n, 2)
    over25_pct = round((over25_cnt / n) * 100)
    btts_pct = round((btts_cnt / n) * 100)
    scores_only = [mt["score"] for mt in meetings]

    warnings: list[str] = []
    if n >= 3 and a_wins >= 3 and (a_wins / n) >= 0.60:
        warnings.append(
            f"BOGEY_TEAM (Away): Visitor won {a_wins} of last {n} H2H meetings ({', '.join(scores_only)})."
        )
    elif n >= 3 and h_wins >= 3 and (h_wins / n) >= 0.60:
        warnings.append(
            f"H2H_DOMINANCE (Home): Host won {h_wins} of last {n} H2H meetings ({', '.join(scores_only)})."
        )

    if n >= 4 and avg_goals <= 1.75:
        warnings.append(f"H2H_LOW_SCORING: Avg {avg_goals} goals across last {n} H2H games.")
    elif n >= 4 and avg_goals >= 3.25:
        warnings.append(f"H2H_HIGH_SCORING: Avg {avg_goals} goals across last {n} H2H games.")

    return {
        "games": n,
        "home_wins": h_wins,
        "draws": draws,
        "away_wins": a_wins,
        "avg_goals": avg_goals,
        "over25_pct": over25_pct,
        "btts_pct": btts_pct,
        "recent_scores": recent_scores,
        "meetings": meetings,
        "summary": (
            f"Last {n} H2H: {h_wins}W–{draws}D–{a_wins}L (Home POV) | "
            f"Avg {avg_goals} goals | O2.5 {over25_pct}% | BTTS {btts_pct}% | "
            f"{', '.join(recent_scores)}"
        ),
        "warnings": warnings,
    }

