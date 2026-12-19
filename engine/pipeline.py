import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from data.availability_client import FotMobAvailabilityClient
from data.context_client import MatchContextClient
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.fotmob_lineup_client import FotMobLineupClient
from data.fotmob_xg_client import FotMobXGClient
from engine.quant_model import _is_youth_or_reserve_fixture
from models.domain import Fixture
from utils.team_registry import canonical_pair_key, team_similarity

_SKIP_MARKERS = (
    "women", "fem", "frauen", "femenino",
    "u17", "u18", "u19", "u20", "u21", "u23",
    "reserve", "friendly", "friendlies",
)


def to_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def should_skip_fixture(fx: Fixture) -> bool:
    if _is_youth_or_reserve_fixture(fx):
        return True
    blob = f"{fx.league} {fx.home.name} {fx.away.name}".lower()
    return any(tok in blob for tok in _SKIP_MARKERS)


def is_duplicate_fixture(
    home: str,
    away: str,
    seen_pairs: list[tuple[str, str]],
    min_sim: float = 0.72,
    avg_sim_floor: float = 0.78,
) -> bool:
    """Single canonical dedup check used across dropdowns, Tab 1, and Weekend Scanner."""
    pair = canonical_pair_key(home, away)
    h_tok, a_tok = pair

    def _token_contained(short: str, long: str) -> bool:
        if len(short) < 4:
            return False
        return short == long or bool(re.search(rf"\b{re.escape(short)}\b", long))

    for s_home, s_away in seen_pairs:
        s_h_tok, s_a_tok = canonical_pair_key(s_home, s_away)
        if (s_h_tok, s_a_tok) == pair:
            return True

        # Guard against numbered names (e.g. HomeClub1 vs HomeClub10)
        if (h_tok[-1:].isdigit() or s_h_tok[-1:].isdigit()) and h_tok != s_h_tok:
            continue
        if (a_tok[-1:].isdigit() or s_a_tok[-1:].isdigit()) and a_tok != s_a_tok:
            continue

        h_sub = _token_contained(h_tok, s_h_tok) or _token_contained(s_h_tok, h_tok)
        a_sub = _token_contained(a_tok, s_a_tok) or _token_contained(s_a_tok, a_tok)
        if h_sub and a_sub:
            return True

        h_sim = team_similarity(home, s_home)
        a_sim = team_similarity(away, s_away)
        if h_sim >= min_sim and a_sim >= min_sim and (h_sim + a_sim) / 2.0 >= avg_sim_floor:
            return True
    return False


@dataclass
class EnrichmentResult:
    fixture: Fixture
    fotmob_status: str = "Skipped"
    xg_applied: bool = False
    context_error: str = ""
    warnings: list[str] = field(default_factory=list)


def discover_daily_fixtures(
    date_str: str,
    max_fixtures: int = 80,
    now_utc: Optional[datetime] = None,
    skip_non_senior: bool = True,
    fetcher: Optional[Any] = None,
    espn_client: Optional[Any] = None,
    api_football_client: Optional[Any] = None,
) -> tuple[list[Fixture], list[str]]:
    """
    Single discovery + deduplication entry point for football-data.org -> ESPN -> API-Football.
    Returns (fixtures, warnings).
    """
    ref_now = to_utc(now_utc or datetime.now(timezone.utc))
    fixtures: list[Fixture] = []
    seen_pairs: list[tuple[str, str]] = []
    warnings: list[str] = []

    def _try_add(fx: Fixture) -> bool:
        if to_utc(fx.kickoff) <= ref_now:
            return False
        if skip_non_senior and should_skip_fixture(fx):
            return False
        if is_duplicate_fixture(fx.home.name, fx.away.name, seen_pairs):
            return False
        seen_pairs.append((fx.home.name, fx.away.name))
        fixtures.append(fx)
        return True

    # 1. Primary: football-data.org
    if fetcher is not None:
        try:
            for raw in fetcher.fetch_raw_fixtures(date_str):
                if len(fixtures) >= max_fixtures:
                    break
                if raw.get("status") not in ("SCHEDULED", "TIMED"):
                    continue
                utc_raw = raw.get("utcDate")
                if not isinstance(utc_raw, str):
                    continue
                try:
                    if to_utc(datetime.fromisoformat(utc_raw.replace("Z", "+00:00"))) <= ref_now:
                        continue
                except ValueError:
                    continue
                try:
                    fx = fetcher.build_fixture(raw, date_str)
                except Exception as exc:
                    warnings.append(f"v4 build_fixture ({date_str}): {exc}")
                    continue
                if fx is not None:
                    _try_add(fx)
        except Exception as exc:
            warnings.append(f"football-data.org ({date_str}): {exc}")

    # 2. Secondary: ESPN Soccer API
    if espn_client is not None and len(fixtures) < max_fixtures:
        try:
            remaining = max_fixtures - len(fixtures)
            for fx in espn_client.fetch_daily_fixtures(date_str, max_fixtures=remaining):
                if len(fixtures) >= max_fixtures:
                    break
                _try_add(fx)
        except Exception as exc:
            warnings.append(f"ESPN ({date_str}): {exc}")

    # 3. Tertiary (optional): API-Football v3
    if (
        api_football_client is not None
        and getattr(api_football_client, "enabled", False)
        and len(fixtures) < max_fixtures
    ):
        try:
            remaining = max_fixtures - len(fixtures)
            for fx in api_football_client.fetch_daily_fixtures(
                date_str,
                max_fixtures=remaining,
                skip_youth_women_friendlies=skip_non_senior,
            ):
                if len(fixtures) >= max_fixtures:
                    break
                _try_add(fx)
        except Exception as exc:
            warnings.append(f"API-Football ({date_str}): {exc}")

    return fixtures, warnings


def enrich_fixture(
    fixture: Fixture,
    date_str: str,
    *,
    avail_client: Optional[FotMobAvailabilityClient] = None,
    xg_client: Optional[FotMobXGClient] = None,
    context_client: Optional[MatchContextClient] = None,
    fetch_recent_rosters: bool = False,
) -> EnrichmentResult:
    """
    Single enrichment entry point: Availability -> FotMob xG -> Match Context.
    Always runs in the exact same order across Tab 1, Tab 6, and Tab 7.
    """
    res = EnrichmentResult(fixture=fixture)
    label = f"{fixture.home.name} vs {fixture.away.name}"

    if avail_client is not None:
        try:
            res.fixture = avail_client.enrich_fixture_availability(res.fixture, date_str)
            res.fotmob_status = getattr(avail_client, "last_status", "OK") or "OK"
        except Exception as exc:
            res.fotmob_status = f"Error: {exc}"
            res.warnings.append(f"avail {label}: {exc}")

    if xg_client is not None:
        try:
            res.fixture = xg_client.enrich_fixture_xg(res.fixture)
            res.xg_applied = True
        except Exception as exc:
            res.warnings.append(f"xG {label}: {exc}")

    if context_client is not None:
        try:
            res.fixture = context_client.enrich_fixture_context(
                res.fixture, date_str, fetch_recent_rosters=fetch_recent_rosters
            )
            res.context_error = getattr(context_client, "last_error", "") or ""
        except Exception as exc:
            res.context_error = str(exc)
            res.warnings.append(f"context {label}: {exc}")

    return res