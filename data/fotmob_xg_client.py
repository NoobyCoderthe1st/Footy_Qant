import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from curl_cffi import requests

from data.fotmob_lineup_client import _extract_next_data
from utils.team_registry import normalize_team_name

DEFAULT_XG_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "fotmob_xg"

# Verified FotMob league IDs for major competitions
FOTMOB_LEAGUE_IDS: dict[str, int] = {
    "premier league": 47,
    "serie a": 55,
    "bundesliga": 54,
    "laliga": 87,
    "la liga": 87,
    "primera division": 87,
    "ligue 1": 53,
    "eredivisie": 57,
    "championship": 48,
    "belgian pro league": 40,
    "first division a": 40,
    "super lig": 71,
    "champions league": 42,
}


def _resolve_league_id(league_name: str) -> Optional[int]:
    low = league_name.lower().strip()
    if low in FOTMOB_LEAGUE_IDS:
        return FOTMOB_LEAGUE_IDS[low]
    for key, lid in FOTMOB_LEAGUE_IDS.items():
        if key in low:
            return lid
    return None


def _parse_xg_rows_from_next_data(data: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Walks FotMob __NEXT_DATA__ to extract per-game xG / xGA table rows."""
    out: dict[str, dict[str, float]] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return

        # Typical FotMob table row exposes name/shortName, played, xg, xgConceded (or xga)
        name = node.get("name") or node.get("shortName")
        played = node.get("played")
        xg = node.get("xg") if "xg" in node else node.get("xG")
        xga = (
            node.get("xgConceded")
            if "xgConceded" in node
            else node.get("xga", node.get("xGA"))
        )
        if (
            isinstance(name, str)
            and isinstance(played, (int, float))
            and played >= 1
            and isinstance(xg, (int, float))
            and isinstance(xga, (int, float))
        ):
            key = normalize_team_name(name)
            if key and key not in out:
                out[key] = {
                    "xg_for_pg": float(xg) / float(played),
                    "xg_against_pg": float(xga) / float(played),
                    "played": float(played),
                }

        for val in node.values():
            if isinstance(val, (dict, list)):
                _walk(val)

    _walk(data)
    return out


class FotMobXGClient:
    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        cache_ttl_hours: float = 12.0,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_XG_CACHE_DIR
        self.cache_ttl_sec = max(0.0, float(cache_ttl_hours)) * 3600.0
        self._clock = clock_fn
        self._mem_cache: dict[int, dict[str, dict[str, float]]] = {}

    def _cache_path(self, league_id: int) -> Path:
        return self.cache_dir / f"league_{league_id}_xg.json"

    def fetch_league_xg_table(self, league_name: str) -> dict[str, dict[str, float]]:
        league_id = _resolve_league_id(league_name)
        if league_id is None:
            return {}
        if league_id in self._mem_cache:
            return self._mem_cache[league_id]

        cpath = self._cache_path(league_id)
        if self.cache_ttl_sec > 0 and cpath.exists():
            try:
                payload = json.loads(cpath.read_text(encoding="utf-8"))
                if 0 <= (self._clock() - float(payload["cached_at"])) <= self.cache_ttl_sec:
                    rows = payload.get("rows") or {}
                    self._mem_cache[league_id] = rows
                    return rows
            except Exception:
                pass

        url = f"https://www.fotmob.com/leagues/{league_id}/table/league?filter=xg"
        try:
            res = requests.get(url, impersonate="chrome", timeout=12)
            res.raise_for_status()
            next_data = _extract_next_data(res.text)
            rows = _parse_xg_rows_from_next_data(next_data)
            if rows and self.cache_ttl_sec > 0:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(
                    json.dumps({"cached_at": self._clock(), "rows": rows}, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp, cpath)
            self._mem_cache[league_id] = rows
            return rows
        except Exception:
            return {}

    def get_team_xg(self, league_name: str, team_name: str) -> Optional[dict[str, float]]:
        table = self.fetch_league_xg_table(league_name)
        return table.get(normalize_team_name(team_name))

    def enrich_fixture_xg(self, fixture: Any) -> Any:
        """Attaches cached FotMob per-game xG/xGA rates onto fixture.home and fixture.away."""
        h_xg = self.get_team_xg(fixture.league, fixture.home.name)
        a_xg = self.get_team_xg(fixture.league, fixture.away.name)
        if h_xg:
            fixture.home.xg_for_pg = h_xg["xg_for_pg"]
            fixture.home.xg_against_pg = h_xg["xg_against_pg"]
        if a_xg:
            fixture.away.xg_for_pg = a_xg["xg_for_pg"]
            fixture.away.xg_against_pg = a_xg["xg_against_pg"]
        return fixture