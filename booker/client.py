import json
import re
import socket
import sys
import time
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

from utils.team_registry import normalize_team_name, team_similarity
from curl_cffi import requests
from curl_cffi.const import CurlOpt
from curl_cffi.requests.exceptions import RequestException
from utils.team_registry import normalize_team_name, team_similarity


BASE_URL = "https://www.football.com/api/ng"
HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "Origin": "https://www.football.com",
    "Referer": "https://www.football.com/ng/",
}

_DNS_CACHE: dict[str, str] = {}


def _resolve_host_via_doh(host: str) -> Optional[str]:
    """Resolves a hostname via system DNS first, falling back to 8.8.8.8 / 1.1.1.1 DoH."""
    if host in _DNS_CACHE:
        return _DNS_CACHE[host]

    try:
        ip = socket.gethostbyname(host)
        if ip:
            _DNS_CACHE[host] = ip
            return ip
    except OSError:
        pass

    for doh_url in (
        "https://8.8.8.8/resolve",
        "https://1.1.1.1/dns-query",
    ):
        try:
            res = requests.get(
                doh_url,
                params={"name": host, "type": "A"},
                headers={"Accept": "application/dns-json"},
                timeout=5,
            )
            if res.status_code != 200:
                continue
            answers = res.json().get("Answer") or []
            for ans in answers:
                if ans.get("type") == 1 and ans.get("data"):
                    ip = str(ans["data"]).strip()
                    _DNS_CACHE[host] = ip
                    return ip
        except Exception:
            continue

    return None


def _request_with_retry(
    method: str, url: str, retries: int = 3, backoff: float = 1.0, **kwargs
):
    """Calls requests.get/post with DoH DNS fallback and retries on transient network errors."""
    request_fn = requests.get if method.upper() == "GET" else requests.post
    kwargs.setdefault("timeout", 10)

    if "www.football.com" in url:
        resolved_ip = _resolve_host_via_doh("www.football.com")
        if resolved_ip:
            curl_opts = dict(kwargs.get("curl_options") or {})
            curl_opts[CurlOpt.RESOLVE] = [f"www.football.com:443:{resolved_ip}"]
            kwargs["curl_options"] = curl_opts

    for attempt in range(1, retries + 1):
        try:
            res = request_fn(url, headers=HEADERS, impersonate="chrome", **kwargs)
            res.raise_for_status()
            return res
        except RequestException:
            if attempt == retries:
                raise
            time.sleep(backoff * attempt)

    raise RuntimeError("Request failed without a response.")

def fetch_event_markets(event_id: str) -> list[dict]:
    """Fetches the raw list of markets for a single Football.com match."""
    res = _request_with_retry("GET", f"{BASE_URL}/factsCenter/event", params={"eventId": event_id})
    res.raise_for_status()
    payload = res.json()

    if payload.get("bizCode") != 10000:
        raise RuntimeError(f"API error for {event_id}: {payload.get('message')}")

    return payload.get("data", {}).get("markets", [])


def extract_selection(
    event_id: str,
    markets: list[dict],
    market_name: str,
    outcome_desc: str,
    specifier: str | None = None,
) -> dict:
    """Finds a specific market + outcome and returns the /orders/share selection dict."""
    target_market = market_name.strip().lower()
    target_outcome = outcome_desc.strip().lower()

    for market in markets:
        m_name = (market.get("desc") or market.get("name") or "").strip().lower()
        m_spec = market.get("specifier")  # e.g., "total=2.5" or None

        if m_name != target_market:
            continue
        if specifier is not None and m_spec != specifier:
            continue

        for outcome in market.get("outcomes", []):
            o_desc = (outcome.get("desc") or "").strip().lower()
            if o_desc == target_outcome:
                return {
                    "eventId": event_id,
                    "marketId": str(market["id"]),
                    "specifier": m_spec,
                    "outcomeId": str(outcome["id"]),
                }

    raise ValueError(
        f"Selection not found: market='{market_name}', "
        f"specifier='{specifier}', outcome='{outcome_desc}' for {event_id}"
    )


def _to_decimal(val) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val))
        return d if d.is_finite() and d > Decimal("1.00") else None
    except (InvalidOperation, ValueError):
        return None

    
def extract_selection_with_odds(
    event_id: str,
    markets: list[dict],
    market_name: str,
    outcome_desc: str,
    specifier: str | None = None,
) -> tuple[dict, Decimal | None]:
    """Returns (order_selection_dict, live_decimal_odds) in a single pass."""
    target_market = market_name.strip().lower()
    target_outcome = outcome_desc.strip().lower()

    for market in markets:
        m_name = (market.get("desc") or market.get("name") or "").strip().lower()
        m_spec = market.get("specifier")

        if m_name != target_market:
            continue
        if specifier is not None and m_spec != specifier:
            continue

        for outcome in market.get("outcomes", []):
            o_desc = (outcome.get("desc") or "").strip().lower()
            if o_desc == target_outcome:
                order_dict = {
                    "eventId": event_id,
                    "marketId": str(market["id"]),
                    "specifier": m_spec,
                    "outcomeId": str(outcome["id"]),
                }
                return order_dict, _to_decimal(outcome.get("odds"))

    raise ValueError(
        f"Selection not found: market='{market_name}', "
        f"specifier='{specifier}', outcome='{outcome_desc}' for {event_id}"
    )


def extract_1x2_full_odds(
    markets: list[dict],
) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
    """Pulls (home_win_odds, draw_odds, away_win_odds) from the base 1X2 market."""
    for market in markets:
        m_name = (market.get("desc") or market.get("name") or "").strip().lower()
        if m_name == "1x2" and not market.get("specifier"):
            home_odds = draw_odds = away_odds = None
            for outcome in market.get("outcomes", []):
                o_desc = (outcome.get("desc") or "").strip().lower()
                if o_desc in ("home", "1"):
                    home_odds = _to_decimal(outcome.get("odds"))
                elif o_desc in ("draw", "x"):
                    draw_odds = _to_decimal(outcome.get("odds"))
                elif o_desc in ("away", "2"):
                    away_odds = _to_decimal(outcome.get("odds"))
            if any(o is not None for o in (home_odds, draw_odds, away_odds)):
                return home_odds, draw_odds, away_odds
    return None, None, None


def extract_1x2_odds(markets: list[dict]) -> tuple[Decimal | None, Decimal | None]:
    """Pulls (home_win_odds, away_win_odds) from the base 1X2 market for Rules 1 & 12."""
    home_odds, _, away_odds = extract_1x2_full_odds(markets)
    return home_odds, away_odds


def extract_opposite_odds(
    markets: list[dict],
    order_payload: dict,
) -> Decimal | None:
    """
    Returns the opposing outcome's decimal odds for true 2-way markets
    (e.g. Over/Under, Draw No Bet) using the exact market matched by order_payload.
    Returns None for 3-way markets (1X2, 1X2 - 2UP, Double Chance) or inactive books.
    """
    target_market_id = str(order_payload.get("marketId") or "")
    target_specifier = order_payload.get("specifier")
    target_outcome_id = str(order_payload.get("outcomeId") or "")
    if not target_market_id or not target_outcome_id:
        return None

    for market in markets:
        if str(market.get("id") or "") != target_market_id:
            continue
        if market.get("specifier") != target_specifier:
            continue

        m_name = (market.get("desc") or market.get("name") or "").strip().lower()
        if "1x2" in m_name or m_name == "double chance":
            return None

        outcomes = market.get("outcomes") or []
        if len(outcomes) != 2:
            return None

        others = [o for o in outcomes if str(o.get("id") or "") != target_outcome_id]
        if len(others) != 1:
            return None
        if others[0].get("isActive") in (0, "0", False):
            return None
        return _to_decimal(others[0].get("odds"))

    return None


# Bottom of booker.py — append these two functions
def create_booking_code(selections: list[dict]) -> str:
    """POSTs a list of selection dicts to /orders/share and returns the booking code."""
    if not selections:
        raise ValueError("Cannot generate a booking code for an empty selections list.")

    res = _request_with_retry("POST", f"{BASE_URL}/orders/share", json={"selections": selections})
    res.raise_for_status()
    payload = res.json()

    if payload.get("bizCode") != 10000:
        raise RuntimeError(f"Booking failed: {payload}")

    share_code = payload.get("data", {}).get("shareCode")
    if not share_code:
        raise RuntimeError(f"Missing shareCode in response: {payload}")

    return share_code


def search_events(keyword: str) -> list[dict]:
    """Searches Football.com and returns pre-match events for a keyword."""
    res = _request_with_retry("GET", f"{BASE_URL}/search", params={"keyword": keyword})
    res.raise_for_status()
    payload = res.json()

    if payload.get("bizCode") != 10000:
        raise RuntimeError(f"Search error for '{keyword}': {payload.get('message')}")

    groups = payload.get("data", {}).get("groups", [])
    event_group = next((g for g in groups if g.get("searchType") == "EVENT"), None)
    if not event_group:
        return []

    events = event_group.get("payload", {}).get("preMatch", [])
    return [ev for ev in events if ev.get("sportId", "sr:sport:1") == "sr:sport:1"]

BLOCKED_TAGS = ("srl", "u19", "u21", "u23", "women", "esports")


def _normalize_team(name: str) -> str:
    """Delegates to the canonical team registry."""
    return normalize_team_name(name)


def _is_blocked_variant(event: dict, home: str, away: str) -> bool:
    """Rejects virtual (SRL), youth, or women's matches unless explicitly requested."""
    requested = f"{home} {away}".lower()
    candidate = f"{event.get('homeTeamName', '')} {event.get('awayTeamName', '')}".lower()
    return any(
        re.search(rf"\b{tag}\b", candidate) and tag not in requested
        for tag in BLOCKED_TAGS
    )

def match_event_id(
    events: list[dict], home: str, away: str, threshold: float = 0.6
) -> str:
    """Finds the best-matching eventId by scoring both home and away team names."""
    best_id, best_score = None, 0.0
    for ev in events:
        if _is_blocked_variant(ev, home, away):
            continue

        home_score = team_similarity(home, ev.get("homeTeamName") or "")
        away_score = team_similarity(away, ev.get("awayTeamName") or "")
        if home_score < 0.55 or away_score < 0.55:
            continue
        avg_score = (home_score + away_score) / 2

        if avg_score > best_score:
            best_score, best_id = avg_score, ev.get("eventId")

    if not best_id or best_score < threshold:
        raise ValueError(
            f"No match found for '{home} vs {away}' (best score: {best_score:.2f})"
        )

    return best_id


def _search_keywords(team_name: str) -> list[str]:
    """Builds deduplicated clean-first search terms for Football.com's /search endpoint."""
    raw = team_name.strip()
    norm = normalize_team_name(raw)
    alpha_toks = [t for t in norm.split() if not t.isdigit() and len(t) >= 3]
    clean_no_num = " ".join(alpha_toks)
    longest = max(alpha_toks, key=len) if alpha_toks else ""

    out: list[str] = []
    seen: set[str] = set()
    for cand in (clean_no_num, norm, raw, longest):
        key = cand.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(cand.strip())
    return out


def resolve_event_id(home: str, away: str) -> str:
    """Resolves a fixture's eventId using sanitized team keywords with home/away fallback."""
    candidates: list[str] = []
    seen: set[str] = set()
    for kw in _search_keywords(home) + _search_keywords(away):
        key = kw.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(kw)

    last_err: Exception | None = None
    for kw in candidates:
        try:
            return match_event_id(search_events(kw), home, away)
        except (ValueError, RuntimeError) as exc:
            last_err = exc

    if last_err is not None:
        raise last_err
    raise ValueError(f"No match found for '{home} vs {away}'")   

def book_picks(picks: list[dict], delay: float = 0.5) -> str:
    """Resolves each pick's market/outcome IDs and returns a live Football.com booking code."""
    selections = []
    for i, pick in enumerate(picks):
        try:
            event_id = pick.get("event_id")
            if not event_id:
                event_id = resolve_event_id(pick["home"], pick["away"])

            markets = fetch_event_markets(event_id)
            sel = extract_selection(
                event_id=event_id,
                markets=markets,
                market_name=pick["market"],
                outcome_desc=pick["outcome"],
                specifier=pick.get("specifier"),
            )
            selections.append(sel)
            print(f"OK [{i + 1}/{len(picks)}]: {pick.get('home')} vs {pick.get('away')} ({pick['market']} -> {pick['outcome']})")
        except (ValueError, RuntimeError) as e:
            print(f"SKIPPED {pick.get('home')} vs {pick.get('away')}: {e}")

        if delay and i < len(picks) - 1:
            time.sleep(delay)

    return create_booking_code(selections)

def load_picks(filepath: str | Path) -> list[dict]:
    """Loads and validates a list of picks from a JSON file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Picks file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("picks.json must contain a non-empty JSON array of picks.")
    return data


if __name__ == "__main__":
    picks_file = sys.argv[1] if len(sys.argv) > 1 else "picks.json"
    picks = load_picks(picks_file)
    code = book_picks(picks)
    print(f"Booking Code: {code}")