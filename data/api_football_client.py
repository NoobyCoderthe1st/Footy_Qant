import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from curl_cffi import requests
from dotenv import load_dotenv

from models.domain import Fixture, TeamMetrics

DEFAULT_AF_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "api_football"
AF_BASE_URL = "https://v3.football.api-sports.io"

_TIER1_LEAGUES = (
    "premier league",
    "serie a",
    "bundesliga",
    "la liga",
    "laliga",
    "primera division",
    "ligue 1",
    "eredivisie",
    "primeira liga",
    "champions league",
    "europa league",
)


def _league_tier(league_name: str) -> int:
    low = league_name.lower()
    if any(name in low for name in _TIER1_LEAGUES):
        return 1
    return 2


def _is_skipped_event(league_name: str, home: str, away: str) -> bool:
    blob = f"{league_name} {home} {away}".lower()
    return any(
        tok in blob
        for tok in (
            "women",
            "femenino",
            "frauen",
            "u19",
            "u20",
            "u21",
            "u23",
            "reserve",
            "jong",
            "friendly",
            "friendlies",
            "esports",
        )
    )


class APIFootballClient:
    """Optional Stage-1 discovery plug-in backed by API-Football v3 (/fixtures?date=...)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        cache_ttl_hours: float = 6.0,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        load_dotenv(override=False)
        self.api_key = api_key or os.getenv("API_FOOTBALL_KEY", "").strip()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_AF_CACHE_DIR
        self.cache_ttl_sec = max(0.0, float(cache_ttl_hours)) * 3600.0
        self._clock = clock_fn
        self.last_discovery_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _cache_path(self, date_str: str) -> Path:
        return self.cache_dir / f"fixtures_{date_str}.json"

    def fetch_raw_date(self, date_str: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        cpath = self._cache_path(date_str)
        if self.cache_ttl_sec > 0 and cpath.exists():
            try:
                payload = json.loads(cpath.read_text(encoding="utf-8"))
                if 0 <= (self._clock() - float(payload["cached_at"])) <= self.cache_ttl_sec:
                    return list(payload.get("response") or [])
            except Exception:
                pass

        res = requests.get(
            f"{AF_BASE_URL}/fixtures",
            params={"date": date_str, "status": "NS"},
            headers={"x-apisports-key": self.api_key},
            timeout=15,
        )
        res.raise_for_status()
        data = res.json()
        errors = data.get("errors")
        if errors:
            raise RuntimeError(f"API-Football error: {errors}")

        rows = list(data.get("response") or [])
        if rows and self.cache_ttl_sec > 0:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(
                json.dumps({"cached_at": self._clock(), "response": rows}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, cpath)
        return rows

    def fetch_daily_fixtures(
        self,
        date_str: str,
        max_fixtures: int = 80,
        skip_youth_women_friendlies: bool = True,
    ) -> list[Fixture]:
        if not self.enabled:
            return []
        self.last_discovery_error = None
        try:
            raw_rows = self.fetch_raw_date(date_str)
        except Exception as exc:
            self.last_discovery_error = str(exc)
            return []

        fixtures: list[Fixture] = []
        for row in raw_rows:
            if len(fixtures) >= max_fixtures:
                break
            fx_obj = row.get("fixture") or {}
            lg_obj = row.get("league") or {}
            teams = row.get("teams") or {}
            h_name = str((teams.get("home") or {}).get("name") or "").strip()
            a_name = str((teams.get("away") or {}).get("name") or "").strip()
            lg_name = str(lg_obj.get("name") or "").strip()
            if not (h_name and a_name and lg_name):
                continue
            if skip_youth_women_friendlies and _is_skipped_event(lg_name, h_name, a_name):
                continue

            date_raw = fx_obj.get("date")
            if not isinstance(date_raw, str):
                continue
            try:
                ko = datetime.fromisoformat(date_raw.replace("Z", "+00:00"))
                if ko.tzinfo is None:
                    ko = ko.replace(tzinfo=timezone.utc)
            except ValueError:
                continue

            fid = str(fx_obj.get("id") or f"{h_name}_{a_name}_{date_str}")
            fixtures.append(
                Fixture(
                    fixture_id=f"af:{fid}",
                    league=lg_name,
                    league_tier=_league_tier(lg_name),
                    league_size=20,
                    kickoff=ko,
                    home=TeamMetrics(name=h_name, rank=10, last_5=["D", "D", "D", "D", "D"]),
                    away=TeamMetrics(name=a_name, rank=10, last_5=["D", "D", "D", "D", "D"]),
                )
            )
        return fixtures