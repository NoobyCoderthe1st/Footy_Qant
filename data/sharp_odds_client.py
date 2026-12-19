import os
from typing import Any, Optional

import requests
from dotenv import load_dotenv

from engine.match_analyzer import power_devig

# Map your internal league names to The Odds API sport keys
ODDS_API_SPORT_KEYS: dict[str, str] = {
    "premier league": "soccer_epl",
    "championship": "soccer_efl_champ",
    "la liga": "soccer_spain_la_liga",
    "primera division": "soccer_spain_la_liga",
    "bundesliga": "soccer_germany_bundesliga",
    "serie a": "soccer_italy_serie_a",
    "ligue 1": "soccer_france_ligue_one",
    "eredivisie": "soccer_netherlands_eredivisie",
    "primeira liga": "soccer_portugal_primeira_liga",
    "uefa champions league": "soccer_uefa_champs_league",
}


class SharpOddsClient:
    """Fetches Pinnacle sharp odds via The Odds API for true CLV benchmarking."""

    BASE_URL = "https://api.the-odds-api.com/v4/sports"

    def __init__(self, api_key: Optional[str] = None) -> None:
        load_dotenv(override=True)
        self.api_key = api_key or os.getenv("ODDS_API_KEY", "").strip()
        self.enabled = bool(self.api_key)

    def fetch_league_1x2_sharp(self, league_name: str) -> list[dict[str, Any]]:
        """
        Returns de-vigged Pinnacle 1X2 probabilities for all upcoming matches in `league_name`.
        Costs 1 API credit per league call.
        """
        if not self.enabled:
            return []
        sport_key = ODDS_API_SPORT_KEYS.get(league_name.strip().lower())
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
                timeout=12,
            )
        except requests.RequestException:
            return []

        if resp.status_code != 200:
            return []

        results: list[dict[str, Any]] = []
        for event in resp.json():
            home = event.get("home_team", "")
            away = event.get("away_team", "")
            kickoff = event.get("commence_time", "")
            bookmakers = event.get("bookmakers") or []
            if not bookmakers:
                continue

            markets = bookmakers[0].get("markets") or []
            h2h = next((m for m in markets if m.get("key") == "h2h"), None)
            if not h2h:
                continue
            
            outcomes = {o["name"]: float(o["price"]) for o in h2h.get("outcomes", [])}
            if home in outcomes and away in outcomes and "Draw" in outcomes:
                o_h, o_d, o_a = outcomes[home], outcomes["Draw"], outcomes[away]
                p_h, p_d, p_a = power_devig([o_h, o_d, o_a])
                results.append(
                    {
                        "home": home,
                        "away": away,
                        "kickoff": kickoff,
                        "home_odds": o_h,
                        "draw_odds": o_d,
                        "away_odds": o_a,
                        "fair_home": round(p_h, 4),
                        "fair_draw": round(p_d, 4),
                        "fair_away": round(p_a, 4),
                    }
                )

            totals_fair: dict[str, dict[str, float]] = {}
            totals_mkt = next((m for m in markets if m.get("key") == "totals"), None)
            if totals_mkt:
                by_point: dict[float, dict[str, float]] = {}
                for o in totals_mkt.get("outcomes", []):
                    pt = o.get("point")
                    name = o.get("name")
                    if pt is not None and name in ("Over", "Under"):
                        by_point.setdefault(float(pt), {})[name] = float(o["price"])
                for pt, sides in by_point.items():
                    if "Over" in sides and "Under" in sides:
                        p_over, p_under = power_devig([sides["Over"], sides["Under"]])
                        totals_fair[f"{pt:g}"] = {
                            "over_odds": sides["Over"],
                            "under_odds": sides["Under"],
                            "fair_over": round(p_over, 4),
                            "fair_under": round(p_under, 4),
                        }
        return results