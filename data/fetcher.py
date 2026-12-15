import os
import time
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Any, Optional

import requests
from dotenv import load_dotenv

from data.cache import get_cached, set_cached
from models.domain import Fixture, FormChar, TeamMetrics

BASE_URL = "https://api.football-data.org/v4"

# Complete Table 2 league-code -> tier mapping (Tier 1 = top flight, Tier 2-4 = lower tiers)
COMPETITION_TIERS: dict[str, int] = {
    # Tier 1 leagues
    "PL": 1, "PD": 1, "BL1": 1, "SA": 1, "FL1": 1, "DED": 1, "PPL": 1,
    "BSA": 1, "ABL": 1, "BJL": 1, "DSU": 1, "PRVA": 1, "GSL": 1, "HNB": 1,
    "ILH": 1, "RL1": 1, "RFPL": 1, "SPL": 1, "ALL": 1, "SSL": 1, "TSL": 1,
    "UPL": 1, "VEI": 1, "TIP": 1, "ASL": 1, "CPD": 1, "CLP": 1, "PPD": 1,
    "LMX": 1, "MLS": 1, "AAL": 1, "CSL": 1, "JJL": 1,
    # Tier 2 leagues (Rule 3 & Rule 13)
    "ELC": 2, "BL2": 2, "FL2": 2, "SB": 2, "SD": 2, "DJL": 2, "BSB": 2,
    # Tier 3 leagues (Rule 5: 1.25 floor)
    "EL1": 3, "BL3": 3, "ISC": 3,
    # Tier 4 / Regional leagues (Rule 5: 1.25 floor)
    "EL2": 4, "ENL": 4, "REG": 4,
}


class FootballDataFetcher:
    def __init__(self, api_key: Optional[str] = None) -> None:
        load_dotenv(override=True)
        self.api_key = (
            api_key
            or os.getenv("FOOTBALL_DATA_KEY")
            or os.getenv("FOOTBALL_DATA_API_TOKEN")
        )
        if not self.api_key:
            raise ValueError(
                "Missing FOOTBALL_DATA_KEY in .env or environment. "
                "Register free at https://www.football-data.org/client/register"
            )
        self.headers = {"X-Auth-Token": self.api_key}
        self._requests_available: Optional[int] = None
        self._reset_at: float = 0.0

    def _wait_if_throttled(self) -> None:
        """Sleeps only when the prior response reported 0 remaining requests in the window."""
        if self._requests_available is not None and self._requests_available <= 0:
            wait_sec = self._reset_at - time.monotonic()
            if wait_sec > 0:
                time.sleep(min(wait_sec + 0.5, 65.0))
            self._requests_available = None

    def _record_rate_headers(self, headers: Mapping[str, str]) -> None:
        """Reads v4 response headers for auth verification and automatic throttling."""
        client = headers.get("X-Authenticated-Client", "")
        if client.strip().lower() == "anonymous":
            raise RuntimeError(
                "football-data.org authenticated as 'anonymous'. "
                "Verify FOOTBALL_DATA_KEY in .env."
            )

        avail_raw = (
            headers.get("X-RequestsAvailable")
            or headers.get("X-Requests-Available-Minute")
        )
        reset_raw = headers.get("X-RequestCounter-Reset")

        if avail_raw is not None and avail_raw.strip().isdigit():
            self._requests_available = int(avail_raw.strip())
        if reset_raw is not None and reset_raw.strip().isdigit():
            self._reset_at = time.monotonic() + int(reset_raw.strip())

    def _get_json(
        self,
        endpoint: str,
        params: Optional[dict[str, Any]],
        date_str: str,
        cache_key: str,
        retries: int = 2,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        cached = get_cached(date_str, cache_key)
        if not force_refresh and cached is not None:
            return cached

        last_net_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            self._wait_if_throttled()

            try:
                resp = requests.get(
                    f"{BASE_URL}/{endpoint}",
                    headers=self.headers,
                    params=params or {},
                    timeout=15,
                )
            except requests.exceptions.RequestException as exc:
                last_net_err = exc
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if cached is not None:
                    return cached
                raise RuntimeError(
                    f"Network/DNS error reaching api.football-data.org ({exc}). "
                    "Check your internet connection and retry."
                ) from exc

            self._record_rate_headers(resp.headers)

            if resp.status_code == 429 and attempt < retries:
                reset_raw = resp.headers.get("X-RequestCounter-Reset", "60")
                wait_sec = int(reset_raw) + 1 if reset_raw.isdigit() else 61
                time.sleep(min(wait_sec, 65))
                self._requests_available = None
                continue

            if resp.status_code == 403:
                return {}

            if resp.status_code == 400:
                raise RuntimeError(
                    "football-data.org rejected the request/token (HTTP 400). "
                    "Check FOOTBALL_DATA_KEY in .env."
                )

            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()
            set_cached(date_str, cache_key, payload)
            return payload

        raise RuntimeError(f"Request failed for /{endpoint}: {last_net_err}")


    def fetch_raw_fixtures(self, date_str: str) -> list[dict[str, Any]]:
        """Fetches upcoming SCHEDULED/TIMED matches for YYYY-MM-DD."""
        next_day = (date.fromisoformat(date_str) + timedelta(days=1)).isoformat()
        payload = self._get_json(
            "matches",
            {
                "dateFrom": date_str,
                "dateTo": next_day,
                "status": "SCHEDULED,TIMED",
            },
            date_str,
            "fd_matches_upcoming",
        )
        return payload.get("matches", [])

    def fetch_standings(self, comp_code: str, date_str: str) -> dict[int, dict[str, Any]]:
        """Returns {team_id: standing_row} from the TOTAL table, cached per day."""
        payload = self._get_json(
            f"competitions/{comp_code}/standings",
            None,
            date_str,
            f"fd_standings_{comp_code}",
        )
        standings_list = payload.get("standings", [])
        total_block = next(
            (s for s in standings_list if s.get("type") == "TOTAL"),
            standings_list[0] if standings_list else None,
        )
        if not total_block:
            return {}

        table: dict[int, dict[str, Any]] = {}
        for row in total_block.get("table", []):
            team_id = row.get("team", {}).get("id")
            if team_id is not None:
                table[int(team_id)] = row
        return table

    def fetch_h2h(self, match_id: int, date_str: str, limit: int = 10) -> list[dict[str, Any]]:
        """Fetches recent H2H matches for a match ID, sorted newest-first."""
        payload = self._get_json(
            f"matches/{match_id}/head2head",
            {"limit": limit},
            date_str,
            f"fd_h2h_{match_id}",
        )
        matches = payload.get("matches", [])
        return sorted(matches, key=lambda m: m.get("utcDate", ""), reverse=True)

    @staticmethod
    def _parse_form(form_str: Optional[str]) -> list[FormChar]:
        """Parses football-data.org form (e.g. 'W,D,L,W,W') into newest-first list."""
        if not form_str:
            return ["D", "D", "D", "D", "D"]
        form_map: dict[str, FormChar] = {"W": "W", "D": "D", "L": "L"}
        valid: list[FormChar] = [
            form_map[ch] for ch in form_str.upper() if ch in form_map
        ]
        return list(reversed(valid))[:5] or ["D"]

    @staticmethod
    def _estimate_goals_last_5(row: dict[str, Any]) -> int:
        """Estimates 5-match goal output from seasonal Goals For / Played."""
        played = int(row.get("playedGames") or 0)
        gf = int(row.get("goalsFor") or 0)
        if played <= 0:
            return 5
        return max(0, round((gf / played) * 5))

    def build_fixture(self, raw_match: dict[str, Any], date_str: str) -> Optional[Fixture]:
        """Maps a football-data.org v4 league match + standings + H2H into a Fixture model."""
        comp = raw_match.get("competition", {})
        comp_code = comp.get("code")
        comp_type = comp.get("type")

        # Skip cups, league cups, and playoff ties (no standard league table)
        if comp_type and comp_type != "LEAGUE":
            return None
        if not comp_code or comp_code not in COMPETITION_TIERS:
            return None

        table = self.fetch_standings(comp_code, date_str)
        home_team = raw_match.get("homeTeam", {})
        away_team = raw_match.get("awayTeam", {})
        home_id = home_team.get("id")
        away_id = away_team.get("id")

        if home_id not in table or away_id not in table:
            return None

        h_row = table[int(home_id)]
        a_row = table[int(away_id)]
        home_rank = int(h_row["position"])
        away_rank = int(a_row["position"])
        league_size = max(8, min(len(table), 24))

        match_id = int(raw_match["id"])
        h2h_games = [
            m for m in self.fetch_h2h(match_id, date_str)
            if m.get("score", {}).get("fullTime", {}).get("home") is not None
            and m.get("score", {}).get("fullTime", {}).get("away") is not None
        ]

        h2h_played = len(h2h_games)
        h2h_draws = sum(
            1 for m in h2h_games
            if m["score"]["fullTime"]["home"] == m["score"]["fullTime"]["away"]
        )

        no_draws = 0
        for m in h2h_games:
            ft = m["score"]["fullTime"]
            if ft["home"] != ft["away"]:
                no_draws += 1
            else:
                break

        underdog_id = home_id if home_rank > away_rank else away_id
        underdog_wins_last_3 = 0
        for m in h2h_games[:3]:
            ft = m["score"]["fullTime"]
            m_home_id = m.get("homeTeam", {}).get("id")
            m_away_id = m.get("awayTeam", {}).get("id")
            if m_home_id == underdog_id and ft["home"] > ft["away"]:
                underdog_wins_last_3 += 1
            elif m_away_id == underdog_id and ft["away"] > ft["home"]:
                underdog_wins_last_3 += 1

        kickoff = datetime.fromisoformat(raw_match["utcDate"].replace("Z", "+00:00"))
        finished_matches = self.fetch_finished_matches(comp_code, date_str)
        home_goals_5 = self._estimate_goals_last_5(h_row)
        away_goals_5 = self._estimate_goals_last_5(a_row)
        
        h_form, h_goals_5, h_cs = self._compute_recent_metrics(finished_matches, int(home_id))
        a_form, a_goals_5, a_cs = self._compute_recent_metrics(finished_matches, int(away_id))
        h_ga_5, h_avg_tg, h_o15 = self._compute_goal_profile(finished_matches, int(home_id))
        a_ga_5, a_avg_tg, a_o15 = self._compute_goal_profile(finished_matches, int(away_id))

        if not h_form:
            h_form = self._parse_form(h_row.get("form"))
            h_goals_5 = self._estimate_goals_last_5(h_row)
        if not a_form:
            a_form = self._parse_form(a_row.get("form"))
            a_goals_5 = self._estimate_goals_last_5(a_row)

        return Fixture(
            fixture_id=str(match_id),
            league=comp.get("name", comp_code),
            league_tier=COMPETITION_TIERS[comp_code],
            league_size=league_size,
            kickoff=kickoff,
            home=TeamMetrics(
                name=home_team.get("shortName") or home_team["name"],
                rank=home_rank,
                last_5=h_form,
                last_match_clean_sheet=h_cs,
                goals_last_5=h_goals_5,
                xg_last_5=float(h_goals_5),
                goals_conceded_last_5=h_ga_5,
                avg_total_goals_last_5=h_avg_tg,
                over_15_rate_last_5=h_o15,
            ),
            away=TeamMetrics(
                name=away_team.get("shortName") or away_team["name"],
                rank=away_rank,
                last_5=a_form,
                last_match_clean_sheet=a_cs,
                goals_last_5=a_goals_5,
                xg_last_5=float(a_goals_5),
                goals_conceded_last_5=a_ga_5,
                avg_total_goals_last_5=a_avg_tg,
                over_15_rate_last_5=a_o15,
            ),
            h2h_played=h2h_played,
            h2h_draws=h2h_draws,
            h2h_underdog_wins_last_3=min(underdog_wins_last_3, 3),
            h2h_consecutive_no_draws=no_draws,
        )


    def fetch_finished_matches(self, comp_code: str, date_str: str) -> list[dict[str, Any]]:
        """Fetches all FINISHED league matches for the season (1 cached call per league/day)."""
        payload = self._get_json(
            f"competitions/{comp_code}/matches",
            {"status": "FINISHED"},
            date_str,
            f"fd_finished_{comp_code}",
        )
        return payload.get("matches", [])

    @staticmethod
    def _compute_recent_metrics(
        finished_matches: list[dict[str, Any]], team_id: int
    ) -> tuple[list[FormChar], int, bool]:
        """Returns (last_5_newest_first, goals_last_5, last_match_clean_sheet)."""
        team_games = [
            m for m in finished_matches
            if m.get("homeTeam", {}).get("id") == team_id
            or m.get("awayTeam", {}).get("id") == team_id
        ]
        team_games.sort(key=lambda m: m.get("utcDate", ""), reverse=True)

        form: list[FormChar] = []
        goals_scored = 0
        last_clean_sheet = False

        for m in team_games:
            ft = m.get("score", {}).get("fullTime", {})
            h_goals, a_goals = ft.get("home"), ft.get("away")
            if not isinstance(h_goals, int) or not isinstance(a_goals, int):
                continue

            is_home = m.get("homeTeam", {}).get("id") == team_id
            gf = h_goals if is_home else a_goals
            ga = a_goals if is_home else h_goals

            if len(form) == 0:
                last_clean_sheet = ga == 0

            if gf > ga:
                form.append("W")
            elif gf < ga:
                form.append("L")
            else:
                form.append("D")

            goals_scored += gf
            if len(form) == 5:
                break

        return form, goals_scored, last_clean_sheet


    def fetch_finished_matches_by_date_range(
        self, date_from: str, date_to: str, force_refresh: bool = True
    ) -> list[dict[str, Any]]:
        """Fetches FINISHED matches across a date window (max 10 days per v4 limit)."""
        payload = self._get_json(
            "matches",
            {
                "dateFrom": date_from,
                "dateTo": date_to,
                "status": "FINISHED",
            },
            date_from,
            f"fd_results_{date_from}_{date_to}",
            force_refresh=force_refresh,
        )
        return payload.get("matches", [])

    @staticmethod
    def _compute_goal_profile(
        finished_matches: list[dict[str, Any]], team_id: int
    ) -> tuple[int, Optional[float], Optional[float]]:
        """
        From a team's last 5 finished league matches, returns:
        (goals_conceded_last_5, avg_total_goals_last_5, over_15_rate_last_5).
        """
        team_games = [
            m for m in finished_matches
            if m.get("homeTeam", {}).get("id") == team_id
            or m.get("awayTeam", {}).get("id") == team_id
        ]
        team_games.sort(key=lambda m: m.get("utcDate", ""), reverse=True)

        games_counted = 0
        goals_conceded = 0
        total_match_goals = 0
        over_15_hits = 0

        for m in team_games:
            ft = m.get("score", {}).get("fullTime", {})
            h_goals, a_goals = ft.get("home"), ft.get("away")
            if not isinstance(h_goals, int) or not isinstance(a_goals, int):
                continue

            is_home = m.get("homeTeam", {}).get("id") == team_id
            ga = a_goals if is_home else h_goals
            match_total = h_goals + a_goals

            goals_conceded += ga
            total_match_goals += match_total
            if match_total >= 2:
                over_15_hits += 1

            games_counted += 1
            if games_counted == 5:
                break

        if games_counted == 0:
            return 5, None, None

        return (
            goals_conceded,
            round(total_match_goals / games_counted, 2),
            round(over_15_hits / games_counted, 2),
        )