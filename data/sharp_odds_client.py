import os
from typing import Any, Optional

import requests

LEAGUE_TO_ODDS_API_KEY: dict[str, str] = {
    "Premier League": "soccer_epl",
    "EPL": "soccer_epl",
    "La Liga": "soccer_spain_la_liga",
    "LaLiga": "soccer_spain_la_liga",
    "Serie A": "soccer_italy_serie_a",
    "Bundesliga": "soccer_germany_bundesliga",
    "Ligue 1": "soccer_france_ligue_one",
    "Eredivisie": "soccer_netherlands_eredivisie",
    "Primeira Liga": "soccer_portugal_primeira_liga",
    "Championship": "soccer_efl_champ",
    "Champions League": "soccer_uefa_champs_league",
    "UEFA Champions League": "soccer_uefa_champs_league",
    "Europa League": "soccer_uefa_europa_league",
    "UEFA Europa League": "soccer_uefa_europa_league",
    "Scottish Premiership": "soccer_spl",
    "Super Lig": "soccer_turkey_super_league",
    "Süper Lig": "soccer_turkey_super_league",
    "Super League": "soccer_greece_super_league",
}


def power_devig(odds: list[float], tol: float = 1e-8, max_iter: int = 80) -> list[float]:
    """
    Removes bookmaker overround using the power method:
    finds k > 0 such that sum((1 / odd_i) ** k) = 1.
    """
    if not odds or any(o <= 1.0 for o in odds):
        return []

    raw = [1.0 / o for o in odds]
    overround = sum(raw)
    if overround <= 0:
        return []
    if abs(overround - 1.0) < 1e-9:
        return raw

    # Bisection on k: if overround > 1, we need k > 1 to shrink implied probs
    lo, hi = (1.0, 4.0) if overround > 1.0 else (0.25, 1.0)
    k = 1.0
    for _ in range(max_iter):
        k = (lo + hi) / 2.0
        s = sum(p**k for p in raw)
        if abs(s - 1.0) < tol:
            break
        if s > 1.0:
            lo = k
        else:
            hi = k

    probs = [p**k for p in raw]
    total = sum(probs)
    return [p / total for p in probs]


class SharpOddsClient:
    BASE_URL = "https://api.the-odds-api.com/v4/sports"

    def __init__(self, api_key: Optional[str] = None, timeout: int = 12) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("ODDS_API_KEY", "")).strip()
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def fetch_league_1x2_sharp(self, league: str) -> list[dict[str, Any]]:
        """
        Fetches Pinnacle 1X2 (h2h) and Over/Under (totals) odds for a league in one call.
        Returns a list of dicts containing power-devigged fair probabilities.
        """
        if not self.enabled:
            return []

        sport_key = LEAGUE_TO_ODDS_API_KEY.get(league)
        if not sport_key:
            return []

        try:
            resp = requests.get(
                f"{self.BASE_URL}/{sport_key}/odds",
                params={
                    "apiKey": self.api_key,
                    "regions": "eu",
                    "markets": "h2h,totals",
                    "bookmakers": "pinnacle",
                    "oddsFormat": "decimal",
                },
                timeout=self.timeout,
            )
        except requests.RequestException:
            return []

        if resp.status_code != 200:
            return []

        try:
            events = resp.json()
        except ValueError:
            return []

        results: list[dict[str, Any]] = []
        for ev in events:
            home = ev.get("home_team")
            away = ev.get("away_team")
            kickoff = ev.get("commence_time")
            if not home or not away:
                continue

            bookmakers = ev.get("bookmakers") or []
            pinnacle = next((b for b in bookmakers if b.get("key") == "pinnacle"), None)
            if not pinnacle:
                continue

            markets = pinnacle.get("markets") or []
            h2h_mkt = next((m for m in markets if m.get("key") == "h2h"), None)
            if not h2h_mkt:
                continue

            price_map: dict[str, float] = {}
            for o in h2h_mkt.get("outcomes") or []:
                name = o.get("name")
                price = o.get("price")
                if name and price is not None:
                    price_map[name] = float(price)

            h_odd = price_map.get(home)
            d_odd = price_map.get("Draw")
            a_odd = price_map.get(away)
            if not (h_odd and d_odd and a_odd):
                continue

            devig_1x2 = power_devig([h_odd, d_odd, a_odd])
            if len(devig_1x2) != 3:
                continue
            fair_h, fair_d, fair_a = devig_1x2

            # Parse and power-devig Over/Under totals (e.g. 1.5, 2.5, 3.5)
            totals_fair: dict[str, dict[str, float]] = {}
            totals_mkt = next((m for m in markets if m.get("key") == "totals"), None)
            if totals_mkt:
                by_point: dict[float, dict[str, float]] = {}
                for o in totals_mkt.get("outcomes") or []:
                    pt = o.get("point")
                    name = o.get("name")
                    price = o.get("price")
                    if pt is not None and name in ("Over", "Under") and price is not None:
                        by_point.setdefault(float(pt), {})[name] = float(price)

                for pt, sides in sorted(by_point.items()):
                    over_odd = sides.get("Over")
                    under_odd = sides.get("Under")
                    if not (over_odd and under_odd):
                        continue
                    devig_ou = power_devig([over_odd, under_odd])
                    if len(devig_ou) != 2:
                        continue
                    pt_str = f"{pt:g}"
                    totals_fair[pt_str] = {
                        "over_odds": over_odd,
                        "under_odds": under_odd,
                        "fair_over": round(devig_ou[0], 4),
                        "fair_under": round(devig_ou[1], 4),
                    }

            results.append(
                {
                    "home": home,
                    "away": away,
                    "kickoff": kickoff,
                    "home_odds": h_odd,
                    "draw_odds": d_odd,
                    "away_odds": a_odd,
                    "fair_home": round(fair_h, 4),
                    "fair_draw": round(fair_d, 4),
                    "fair_away": round(fair_a, 4),
                    "totals": totals_fair,
                }
            )

        return results